import rasterio
import rasterio.mask
import rasterio.warp
from rasterio.transform import from_origin
from rasterio.enums import Resampling
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from rasterio.windows import Window
import matplotlib.pyplot as plt

# ================= 配置与路径 =================
# 仍然沿用之前生成的对齐后的 TIF，没有问题
ALIGNED_PRE   = "aligned_pre.tif"
ALIGNED_POST  = "aligned_post.tif"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# ============================================

# --- 1. 增强版 Dataset (自动转 dB 模式) ---
class SARDataset(Dataset):
    def __init__(self, src, width, height, tiles=2000):
        self.src = src
        self.width = width
        self.height = height
        self.tiles = tiles
        
    def __len__(self): return self.tiles
    
    def __getitem__(self, idx):
        for _ in range(10):
            r = np.random.randint(0, self.height - 256)
            c = np.random.randint(0, self.width - 256)
            window = Window(c, r, 256, 256)
            
            data = self.src.read([1], window=window).astype(np.float32)
            
            # 过滤：如果大部分是0（背景），跳过
            if np.count_nonzero(data) < (256*256 * 0.5): continue 

            # --- 关键一步：转 dB (Log变换) ---
            # 现在的 data 是线性的，必须转成对数才好训练
            data = np.nan_to_num(data)
            data[data <= 0] = 1e-7  # 防止 log(0) 报错
            data_db = 10 * np.log10(data)
            
            # 截断异常值 (-30dB 到 0dB 是常见范围)
            data_db = np.clip(data_db, -40, 10)
            
            valid_pixels = data_db[data_db > -39] # 忽略完全黑的背景
            if len(valid_pixels) == 0: continue
            
            # 归一化
            mean = np.mean(valid_pixels)
            std = np.std(valid_pixels) + 1e-6
            img_norm = (data_db - mean) / std
            
            # 生成标签：在dB图上，水体也是暗的（数值更小，如 -25）
            thresh = np.percentile(valid_pixels, 15) # 假设最暗的15%是水
            mask = (data_db < thresh).astype(np.float32)
            
            return torch.from_numpy(img_norm), torch.from_numpy(mask)

        return torch.zeros((1,256,256)), torch.zeros((256,256))

# --- 2. 模型 (保持不变，已修复 inplace 错误) ---
class RobustUNet(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.enc1 = nn.Sequential(*list(resnet.children())[:3])
        self.maxpool = list(resnet.children())[3]
        self.enc2 = list(resnet.children())[4]
        self.enc3 = list(resnet.children())[5]
        self.enc4 = list(resnet.children())[6]
        self.enc5 = list(resnet.children())[7]
        self.up5 = self._up_block(512, 256)
        self.up4 = self._up_block(256, 128)
        self.up3 = self._up_block(128, 64)
        self.up2 = self._up_block(64, 64)
        self.final_up = nn.Sequential(nn.ConvTranspose2d(64, 32, 2, 2), nn.Conv2d(32, 1, 1))
        self.sigmoid = nn.Sigmoid()

    def _up_block(self, in_c, out_c):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, 2, stride=2),
            nn.BatchNorm2d(out_c),
            # 注意：这里必须是 inplace=False
            nn.ReLU(inplace=False)
        )

    def forward(self, x):
        input_tensor = x.repeat(1, 3, 1, 1)
        x1 = self.enc1(input_tensor)
        x_mp = self.maxpool(x1)
        x2 = self.enc2(x_mp)
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        x5 = self.enc5(x4)
        
        d5 = self.up5(x5)
        if d5.shape!=x4.shape: d5=F.interpolate(d5, size=x4.shape[2:])
        d5 = d5 + x4 # 加法修复
        
        d4 = self.up4(d5)
        if d4.shape!=x3.shape: d4=F.interpolate(d4, size=x3.shape[2:])
        d4 = d4 + x3
        
        d3 = self.up3(d4)
        if d3.shape!=x2.shape: d3=F.interpolate(d3, size=x2.shape[2:])
        d3 = d3 + x2
        
        d2 = self.up2(d3)
        if d2.shape!=x1.shape: d2=F.interpolate(d2, size=x1.shape[2:])
        d2 = d2 + x1
        
        out = self.final_up(d2)
        if out.shape!=x.shape: out=F.interpolate(out, size=x.shape[2:])
        return self.sigmoid(out)

# --- 3. 主流程 ---
def main():
    print("🔍 检查数据状态...")
    with rasterio.open(ALIGNED_POST) as src:
        print(f"图幅尺寸: {src.width} x {src.height}")
        # 快速采样看数据范围
        sample = src.read(1, window=Window(src.width//2, src.height//2, 1000, 1000))
        print(f"中心区域原始值(Linear): Min={sample.min():.6f}, Max={sample.max():.6f}, Mean={sample.mean():.6f}")
        sample_db = 10 * np.log10(sample + 1e-7)
        print(f"转换为dB后: Min={sample_db.min():.2f}, Max={sample_db.max():.2f}, Mean={sample_db.mean():.2f}")
        if sample.max() == 0:
            print("⚠️⚠️⚠️ 警告：中心区域全是0！这可能是地理对齐还是有偏差，或者是黑背景。但我会继续尝试。")

    # 训练
    model = RobustUNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=2e-4) # 稍微调大 LR
    criterion = nn.BCEWithLogitsLoss()
    
    print("🚀 启动 Robust-dB 训练模式...")
    with rasterio.open(ALIGNED_POST) as src:
        ds = SARDataset(src, src.width, src.height)
        loader = DataLoader(ds, batch_size=8, shuffle=True)
        
        model.train()
        for epoch in range(5):
            total_loss = 0
            for imgs, msks in loader:
                imgs, msks = imgs.to(DEVICE), msks.to(DEVICE)
                optimizer.zero_grad()
                out = model(imgs)
                loss = criterion(out, msks)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            print(f"Epoch {epoch+1}/5 | Loss: {total_loss/len(loader):.4f}")

    # 预测
    model.eval()
    print("🔮 开始预测 (这可能需要一点时间)...")
    
    def infer_full_image(path):
        with rasterio.open(path) as src:
            h, w = src.height, src.width
            result = np.zeros((h, w), dtype=np.uint8)
            block = 2048
            
            # 为了画图，我们也保存一份降采样的底图
            preview_img = np.zeros((h//20+1, w//20+1), dtype=np.float32)

            for r in range(0, h, block):
                for c in range(0, w, block):
                    ah, aw = min(block, h-r), min(block, w-c)
                    win = Window(c, r, aw, ah)
                    
                    d = src.read(1, window=win).astype(np.float32)
                    
                    # 更新预览图 (取dB)
                    d_db = 10 * np.log10(np.clip(d, 1e-7, 10))
                    try:
                         # 简单的降采样赋值，可能越界一点点无所谓
                         preview_r = r // 20
                         preview_c = c // 20
                         sub_h = ah // 20
                         sub_w = aw // 20
                         if sub_h > 0 and sub_w > 0:
                            tiny = d_db[::20, ::20][:sub_h, :sub_w]
                            preview_img[preview_r:preview_r+sub_h, preview_c:preview_c+sub_w] = tiny
                    except: pass

                    # 预测
                    if np.count_nonzero(d) < 100: continue
                    
                    # 推理时的处理必须和训练一模一样！
                    d_db_infer = 10 * np.log10(np.clip(d, 1e-7, 10))
                    d_db_infer = np.clip(d_db_infer, -40, 10)
                    mean = d_db_infer[d_db_infer > -39].mean() if (d_db_infer > -39).any() else -15
                    std = d_db_infer[d_db_infer > -39].std() + 1e-6 if (d_db_infer > -39).any() else 5
                    
                    inp = (d_db_infer - mean) / std
                    
                    t = torch.from_numpy(inp).float().unsqueeze(0).unsqueeze(0).to(DEVICE)
                    with torch.no_grad():
                        # 推理
                        pred = model(t).squeeze().cpu().numpy()
                        # 只有当原始数据有值时，才认为是有效的水
                        mask_valid = (pred > 0.5) & (d > 1e-5)
                        result[r:r+ah, c:c+aw] = mask_valid.astype(np.uint8)
                        
            return result, preview_img

    mask_post, img_post_preview = infer_full_image(ALIGNED_POST)
    mask_pre, img_pre_preview  = infer_full_image(ALIGNED_PRE)
    
    # 计算变化
    flood = np.logical_and(mask_post == 1, mask_pre == 0).astype(np.uint8)
    
    # 统计 & 绘图
    px_area = 100.0 / 1e6
    print(f"📊 统计结果: 7月水体 {np.sum(mask_post)*px_area:.1f} km2, 洪水增量 {np.sum(flood)*px_area:.1f} km2")
    
    fig, ax = plt.subplots(1, 3, figsize=(18, 6))
    
    # 图1：灾前 SAR + 水体
    ax[0].imshow(img_pre_preview, cmap='gray', vmin=-25, vmax=0)
    ax[0].imshow(mask_pre[::20, ::20], cmap='Blues', alpha=0.4)
    ax[0].set_title("Pre-Flood (SAR + Water)")
    
    # 图2：灾后 SAR + 水体
    ax[1].imshow(img_post_preview, cmap='gray', vmin=-25, vmax=0)
    ax[1].imshow(mask_post[::20, ::20], cmap='Blues', alpha=0.4)
    ax[1].set_title(f"Post-Flood (Total Water: {np.sum(mask_post)*px_area:.0f} km2)")
    
    # 图3：洪水变化
    ax[2].imshow(img_post_preview, cmap='gray', vmin=-25, vmax=0)
    ax[2].imshow(flood[::20, ::20], cmap='Reds', alpha=0.7)
    ax[2].set_title(f"Inundation Area (Change: {np.sum(flood)*px_area:.0f} km2)")
    
    plt.tight_layout()
    plt.savefig("final_db_analysis.png")
    print("🎉 大功告成！请查看生成的 final_db_analysis.png，这次一定有图！")

if __name__ == "__main__":
    main()