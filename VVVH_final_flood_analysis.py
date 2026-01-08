import rasterio
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from rasterio.windows import Window
import matplotlib.pyplot as plt
import scipy.ndimage as ndimage # 引入去噪工具

# ================== 核心配置 ==================
PRE_VV  = "aligned_pre.tif"
PRE_VH  = "aligned_pre_vh.tif" 
POST_VV = "aligned_post.tif"
POST_VH = "aligned_post_vh.tif"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 水体物理阈值 (单位: dB)
# 经验值：Sentinel-1 VH波段水体通常小于 -22dB
WATER_THRESH_VH = -21.0 
# =============================================

def to_db_and_clip(data):
    data = np.nan_to_num(data)
    data[data <= 0] = 1e-7
    db = 10 * np.log10(data)
    return np.clip(db, -40, 5)

class PhysicsGuidedDataset(Dataset):
    def __init__(self, src_vv, src_vh, width, height, tiles=1500):
        self.src_vv = src_vv
        self.src_vh = src_vh
        self.width, self.height = width, height
        self.tiles = tiles
        
    def __len__(self): return self.tiles
    
    def __getitem__(self, idx):
        for _ in range(10): # 尝试10次找到有效区域
            r = np.random.randint(0, self.height - 256)
            c = np.random.randint(0, self.width - 256)
            window = Window(c, r, 256, 256)
            
            vv = self.src_vv.read(1, window=window).astype(np.float32)
            vh = self.src_vh.read(1, window=window).astype(np.float32)
            
            if np.count_nonzero(vv) < (256*256 * 0.6): continue 

            vv_db = to_db_and_clip(vv)
            vh_db = to_db_and_clip(vh)
            
            # 归一化 (Z-score scaling)
            norm_vv = (vv_db + 12) / 4.0
            norm_vh = (vh_db + 19) / 4.0
            norm_ratio = ((vv_db - vh_db) - 6) / 3.0
            
            img_stack = np.stack([norm_vv, norm_vh, norm_ratio], axis=0)
            
            # === 🌟 核心改进：使用物理阈值做标签 ===
            # 如果该区域大部分是陆地，mask就是全0，模型学会"这是陆地"
            # 只有当像素真的小于 -21dB 时才认为是水
            mask = (vh_db < WATER_THRESH_VH).astype(np.float32)
            
            # 为了防止标签太生硬，可以稍微平滑一下(可选)，这里直接用硬标签
            return torch.from_numpy(img_stack).float(), torch.from_numpy(mask).unsqueeze(0).float()

        return torch.zeros((3,256,256)), torch.zeros((1,256,256))

class RobustUNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Encoder
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.enc1 = nn.Sequential(*list(resnet.children())[:3])
        self.maxpool = list(resnet.children())[3]
        self.enc2 = list(resnet.children())[4]
        self.enc3 = list(resnet.children())[5]
        self.enc4 = list(resnet.children())[6]
        
        # Decoder
        self.up4 = self._up_block(256, 128)
        self.up3 = self._up_block(128, 64)
        self.up2 = self._up_block(64, 64)
        self.final_up = nn.Sequential(nn.ConvTranspose2d(64, 32, 2, 2), nn.Conv2d(32, 1, 1))
        self.sigmoid = nn.Sigmoid()

    def _up_block(self, in_c, out_c):
        # 注意：ReLU 默认 inplace=False，这里确保它是安全的
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, 2, stride=2),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=False) 
        )

    def forward(self, x):
        # Encoder
        x1 = self.enc1(x)
        x2 = self.enc2(self.maxpool(x1))
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        
        # Decoder (Fix: Remove inplace operations)
        d4 = self.up4(x4)
        if d4.shape != x3.shape: 
            d4 = torch.nn.functional.interpolate(d4, size=x3.shape[2:])
        d4 = d4 + x3  # ✅ 改为 d4 = d4 + x3，不要用 +=
        
        d3 = self.up3(d4)
        if d3.shape != x2.shape: 
            d3 = torch.nn.functional.interpolate(d3, size=x2.shape[2:])
        d3 = d3 + x2  # ✅ 改为 d3 = d3 + x2
        
        d2 = self.up2(d3)
        if d2.shape != x1.shape: 
            d2 = torch.nn.functional.interpolate(d2, size=x1.shape[2:])
        d2 = d2 + x1  # ✅ 改为 d2 = d2 + x1
        
        out = self.final_up(d2)
        if out.shape != x.shape: 
            out = torch.nn.functional.interpolate(out, size=x.shape[2:])
            
        return self.sigmoid(out)

def main():
    print("🧹 启动 V2 版：物理阈值引导训练 + 智能去噪 ...")
    
    # 1. 训练
    model = RobustUNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=3e-4) # 稍微加大一点学习率
    criterion = nn.BCEWithLogitsLoss()
    
    with rasterio.open(POST_VV) as src_vv, rasterio.open(POST_VH) as src_vh:
        ds = PhysicsGuidedDataset(src_vv, src_vh, src_vv.width, src_vv.height)
        loader = DataLoader(ds, batch_size=8, shuffle=True)
        
        model.train()
        print("🏃‍♂️ 开始训练 (Targeting VH < -21dB water features)...")
        for epoch in range(6): # 多跑一轮
            total_loss = 0
            for imgs, msks in loader:
                imgs, msks = imgs.to(DEVICE), msks.to(DEVICE)
                optimizer.zero_grad()
                out = model(imgs)
                loss = criterion(out, msks)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Epoch {epoch+1}/6 | Loss: {total_loss/len(loader):.4f}")

    # 2. 推理
    model.eval()
    print("🎨 正在绘图与去噪...")
    
    def infer_clean(path_vv, path_vh):
        with rasterio.open(path_vv) as src_vv, rasterio.open(path_vh) as src_vh:
            h, w = src_vv.height, src_vv.width
            result = np.zeros((h, w), dtype=np.uint8)
            preview_rgb = np.zeros((h//20+1, w//20+1, 3), dtype=np.float32)
            
            block = 2048
            for r in range(0, h, block):
                for c in range(0, w, block):
                    ah, aw = min(block, h-r), min(block, w-c)
                    win = Window(c, r, aw, ah)
                    
                    vv = to_db_and_clip(src_vv.read(1, window=win))
                    vh = to_db_and_clip(src_vh.read(1, window=win))
                    
                    # 简单过滤
                    if np.mean(vv) < -38: continue 

                    norm_vv = (vv + 12) / 4.0
                    norm_vh = (vh + 19) / 4.0
                    norm_ratio = ((vv - vh) - 6) / 3.0
                    
                    inp = torch.from_numpy(np.stack([norm_vv, norm_vh, norm_ratio], axis=0)).float().unsqueeze(0).to(DEVICE)
                    
                    # RGB Preview
                    try:
                         pr, pc = r//20, c//20
                         ph, pw = ah//20, aw//20
                         if ph>0:
                             def v(x): return (x-x.min())/(x.max()-x.min()+1e-5)
                             rgb = np.stack([v(vv), v(vh), v(norm_ratio)], axis=-1)
                             preview_rgb[pr:pr+ph, pc:pc+pw] = rgb[::20, ::20][:ph, :pw]
                    except: pass

                    with torch.no_grad():
                        pred = model(inp).squeeze().cpu().numpy()
                        # 阈值判定
                        mask = (pred > 0.6)  # 提高一点置信度阈值
                        result[r:r+ah, c:c+aw] = mask.astype(np.uint8)
            
            # === 🌟 核心改进：形态学去噪 ===
            # 开运算：先腐蚀后膨胀，消除孤立小白点(噪点)
            # 闭运算：先膨胀后腐蚀，填补水体内部空洞
            # 这里我们只做开运算去噪点
            print("   ✨ 应用形态学滤波去除噪点...")
            clean_result = ndimage.binary_opening(result, structure=np.ones((3,3))).astype(np.uint8)
            
            return clean_result, preview_rgb

    mask_post, img_post_rgb = infer_clean(POST_VV, POST_VH)
    mask_pre, img_pre_rgb  = infer_clean(PRE_VV, PRE_VH)
    
    # 3. 计算淹没
    # 只有当 pixel 在 pre 是 0 且在 post 是 1 时才算淹没
    flood = np.logical_and(mask_post == 1, mask_pre == 0).astype(np.uint8)
    # 再对洪水变化图做一次去噪，确保红色区域是成片的
    flood = ndimage.binary_opening(flood, structure=np.ones((3,3))).astype(np.uint8)

    pixel_area_km2 = 100.0 / 1e6
    flood_area = np.sum(flood) * pixel_area_km2
    water_post_area = np.sum(mask_post) * pixel_area_km2
    
    # 4. 出图
    fig, ax = plt.subplots(1, 3, figsize=(21, 7))
    
    def show(ax, bg, mask, color, title):
        ax.imshow(np.clip(bg, 0, 1))
        # 掩膜透明度处理
        overlay = np.zeros((*mask.shape, 4))
        overlay[..., :3] = np.array(color) # RGB
        overlay[..., 3] = mask * 0.6 # Alpha
        
        # 下采样显示以防卡顿
        ax.imshow(overlay[::20, ::20])
        ax.set_title(title, fontsize=15, fontweight='bold')
        ax.axis('off')

    show(ax[0], img_pre_rgb, mask_pre, [0, 0, 1], "Pre-Flood Baseline")
    show(ax[1], img_post_rgb, mask_post, [0, 0, 1], f"Post-Flood Water ({water_post_area:.0f} km2)")
    show(ax[2], img_post_rgb, flood,     [1, 0, 0], f"Inundation Extent (+{flood_area:.0f} km2)") # Red

    plt.tight_layout()
    save_name = "final_clean_result.png"
    plt.savefig(save_name, dpi=200)
    print(f"✅ 完美结果已保存: {save_name}")
    print(f"📊 统计: 灾后水体 {water_post_area:.1f} km2, 洪水增量 {flood_area:.1f} km2")

if __name__ == "__main__":
    main()