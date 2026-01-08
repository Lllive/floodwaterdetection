import argparse
import rasterio
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from rasterio.windows import Window
import matplotlib.pyplot as plt
import scipy.ndimage as ndimage

# ================= 配置区 =================
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
# 物理阈值：VH 波段小于 -21dB 通常确信是水
VH_WATER_THRESH = -21.0 
# VV 模式下的备用策略：认为最暗的 15% 像素是水
VV_PERCENTILE = 15 
# =========================================

def to_db_and_norm(data, is_vh=False):
    """将线性强度转为 dB 并归一化 (Z-Score 近似)"""
    data = np.nan_to_num(data)
    data[data <= 0] = 1e-7
    db = 10 * np.log10(data)
    db = np.clip(db, -40, 5)
    
    # 经验归一化参数
    if is_vh:
        # VH: mean~-19, std~4
        return (db + 19) / 4.0, db
    else:
        # VV: mean~-12, std~4
        return (db + 12) / 4.0, db

class SelfSupervisedDataset(Dataset):
    """
    自动生成标签的 Dataset
    - VV模式: 使用动态百分位阈值
    - VVVH模式: 使用 VH 物理阈值 (更准)
    """
    def __init__(self, vv_path, vh_path=None, mode='VV', tiles=1000):
        self.vv_data = vv_path # 已经是内存中的大数组了
        self.vh_data = vh_path
        self.mode = mode
        self.h, self.w = self.vv_data.shape
        self.tiles = tiles
        
    def __len__(self): return self.tiles
    
    def __getitem__(self, idx):
        # 随机裁剪 256x256
        for _ in range(10):
            r = np.random.randint(0, self.h - 256)
            c = np.random.randint(0, self.w - 256)
            
            vv_crop = self.vv_data[r:r+256, c:c+256]
            if np.mean(vv_crop) == 0: continue 
            if self.mode == 'VVVH':
                vh_crop = self.vh_data[r:r+256, c:c+256]
                # 归一化
                norm_vv, vv_db = to_db_and_norm(vv_crop, is_vh=False)
                norm_vh, vh_db = to_db_and_norm(vh_crop, is_vh=True)
                
                # 生成输入: VV, VH, Ratio
                norm_ratio = (norm_vv - norm_vh) # 简单比值特征
                img = np.stack([norm_vv, norm_vh, norm_ratio], axis=0)
                
                # 生成粗糙标签 (物理规则)
                # 规则：VH < -21dB 认为是水
                mask = (vh_db < VH_WATER_THRESH).astype(np.float32)
                
            else: # VV Mode
                norm_vv, vv_db = to_db_and_norm(vv_crop, is_vh=False)
                img = np.stack([norm_vv, norm_vv, norm_vv], axis=0)
                
                # 强制使用 -16.0 作为 VV 的水体阈值 (经验值)
                mask = (vv_db < -16.0).astype(np.float32)

            # 忽略纯黑背景
            if np.mean(mask) > 0.9: continue 
            
            return torch.from_numpy(img).float(), torch.from_numpy(mask).unsqueeze(0).float()
            
        return torch.zeros((3,256,256)), torch.zeros((1,256,256))

# 你的 RobustUNet 模型
class RobustUNet(nn.Module):
    def __init__(self):
        super().__init__()
        resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.enc1 = nn.Sequential(*list(resnet.children())[:3])
        self.maxpool = list(resnet.children())[3]
        self.enc2 = list(resnet.children())[4]
        self.enc3 = list(resnet.children())[5]
        self.enc4 = list(resnet.children())[6]
        
        self.up4 = self._up_block(256, 128)
        self.up3 = self._up_block(128, 64)
        self.up2 = self._up_block(64, 64)
        self.final_up = nn.Sequential(nn.ConvTranspose2d(64, 32, 2, 2), nn.Conv2d(32, 1, 1))
        self.sigmoid = nn.Sigmoid()

    def _up_block(self, in_c, out_c):
        return nn.Sequential(
            nn.ConvTranspose2d(in_c, out_c, 2, stride=2),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=False) 
        )

    def forward(self, x):
        x1 = self.enc1(x)
        x2 = self.enc2(self.maxpool(x1))
        x3 = self.enc3(x2)
        x4 = self.enc4(x3)
        
        d4 = self.up4(x4)
        if d4.shape != x3.shape: d4 = torch.nn.functional.interpolate(d4, size=x3.shape[2:])
        d4 = d4 + x3 
        
        d3 = self.up3(d4)
        if d3.shape != x2.shape: d3 = torch.nn.functional.interpolate(d3, size=x2.shape[2:])
        d3 = d3 + x2 
        
        d2 = self.up2(d3)
        if d2.shape != x1.shape: d2 = torch.nn.functional.interpolate(d2, size=x1.shape[2:])
        d2 = d2 + x1 
        
        out = self.final_up(d2)
        if out.shape != x.shape: out = torch.nn.functional.interpolate(out, size=x.shape[2:]) 
        return self.sigmoid(out)

def run_analysis(tiff_path, output_prefix, mode):
    print(f"\n🚀 启动 AI 洪水分析 | 模式: {mode} | 输入: {tiff_path}")
    
    # 1. 读取数据 (一次性读入内存，由于是大图，建议服务器内存 > 16G)
    # 假设 Stack 顺序: Band1=Pre_VV, Band2=Pre_VH, Band3=Post_VV, Band4=Post_VH
    with rasterio.open(tiff_path) as src:
        h, w = src.height, src.width
        print(f"   影像尺寸: {w}x{h}")
        
        print("   📥 读取数据中...")
        pre_vv = src.read(1).astype(np.float32)
        post_vv = src.read(3).astype(np.float32)
        
        if mode == 'VVVH':
            pre_vh = src.read(2).astype(np.float32)
            post_vh = src.read(4).astype(np.float32)
        else:
            pre_vh, post_vh = None, None
            
    # 2. 训练模型 (只在灾后数据上训练，让模型学会什么是"水")
    print("   🧠 开始自监督训练 (Learning Water Features)...")
    dataset = SelfSupervisedDataset(post_vv, post_vh, mode=mode, tiles=6000)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)
    
    model = RobustUNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=5e-4)
    criterion = nn.BCEWithLogitsLoss()
    model.train()
    
    for epoch in range(20): # 快速训练20轮
        total_loss = 0
        for imgs, msks in loader:
            imgs, msks = imgs.to(DEVICE), msks.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, msks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"     Epoch {epoch+1}/20 Loss: {total_loss/len(loader):.4f}")

    # 3. 推理 (Inference)
    print("   🔮 正在进行全图推理...")
    model.eval()
    
    def infer_array(vv_arr, vh_arr, mode):
        # 滑动窗口推理
        result = np.zeros(vv_arr.shape, dtype=np.uint8)
        block = 1024
        for r in range(0, h, block):
            for c in range(0, w, block):
                r_end, c_end = min(r+block, h), min(c+block, w)
                
                vv_block = vv_arr[r:r_end, c:c_end]
                
                if mode == 'VVVH':
                    vh_block = vh_arr[r:r_end, c:c_end]
                    n_vv, _ = to_db_and_norm(vv_block, False)
                    n_vh, _ = to_db_and_norm(vh_block, True)
                    n_ratio = n_vv - n_vh
                    inp = np.stack([n_vv, n_vh, n_ratio], axis=0)
                else:
                    n_vv, _ = to_db_and_norm(vv_block, False)
                    inp = np.stack([n_vv, n_vv, n_vv], axis=0)
                
                t_inp = torch.from_numpy(inp).float().unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    pred = model(t_inp).squeeze().cpu().numpy()
                    result[r:r_end, c:c_end] = (pred > 0.5).astype(np.uint8)
        
        # 形态学去噪 (去除小噪点)
        print("     ✨ 应用形态学滤波...")
        clean = ndimage.binary_opening(result, structure=np.ones((3,3))).astype(np.uint8)
        return clean

    mask_pre = infer_array(pre_vv, pre_vh, mode)
    mask_post = infer_array(post_vv, post_vh, mode)
    
    # 4. 计算洪水变化 (Post有水 且 Pre没水)
    flood_mask = np.logical_and(mask_post == 1, mask_pre == 0).astype(np.uint8)
    flood_mask = ndimage.binary_opening(flood_mask, structure=np.ones((3,3))).astype(np.uint8)
    
    # 计算面积
    pixel_size_km2 = 100.0 / 1e6 # 假设 10m 分辨率
    flood_area = np.sum(flood_mask) * pixel_size_km2
    print(f"   📊 统计: 洪水淹没增加面积: {flood_area:.2f} km2")

    # 5. 生成对比图
        # ================= 替换原来的第 5 步代码 =================
    
    # 5. 保存结果
    print("   💾 正在保存全分辨率 GeoTIFF 结果...")
    # 保存一份完整的 tif 供专业软件查看
    with rasterio.open(tiff_path) as src:
        profile = src.profile
        profile.update(dtype=rasterio.uint8, count=1, nodata=0)
        
        # 保存洪水掩膜
        with rasterio.open(f"{output_prefix}_{mode}_flood_mask.tif", 'w', **profile) as dst:
            dst.write(flood_mask, 1)
            
    print(f"     -> 已保存 Tiff: {output_prefix}_{mode}_flood_mask.tif")

    # 6. 生成可视化预览图 (自动降采样，防止内存爆炸)
    print("   🎨 正在生成预览图 (降采样显示)...")
    
    # 动态计算降采样倍数：确保长边不超过 3000 像素
    downscale = max(h, w) // 3000 + 1
    print(f"     -> 降采样倍数: {downscale}x")
    
    # 准备显示数据 (只取缩略图)
    _, disp_pre = to_db_and_norm(pre_vv[::downscale, ::downscale], False)
    _, disp_post = to_db_and_norm(post_vv[::downscale, ::downscale], False)
    mask_pre_sm = mask_pre[::downscale, ::downscale]
    mask_post_sm = mask_post[::downscale, ::downscale]
    flood_mask_sm = flood_mask[::downscale, ::downscale]
    
    fig, ax = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
    
    def plot_ax(idx, bg, mask, color, title):
        # 背景归一化显示
        bg_norm = (bg - bg.min()) / (bg.max() - bg.min() + 1e-5)
        ax[idx].imshow(bg_norm, cmap='gray')
        
        if mask is not None:
            # 创建彩色遮罩
            overlay = np.zeros((bg.shape[0], bg.shape[1], 4))
            # 仅在 mask=1 的位置上色
            features = (mask == 1)
            overlay[features] = [*color, 0.6] # RGB + Alpha
            ax[idx].imshow(overlay)
            
        ax[idx].set_title(title, fontsize=12)
        ax[idx].axis('off')

    plot_ax(0, disp_pre, mask_pre_sm, [0,0,1], f"Pre-Flood ({mode})")
    plot_ax(1, disp_post, mask_post_sm, [0,0,1], f"Post-Flood ({mode})")
    plot_ax(2, disp_post, flood_mask_sm, [1,0,0], f"Flood Inundation (+{flood_area:.1f} km2)")
    
    save_name = f"{output_prefix}_{mode}_result.png"
    plt.tight_layout()
    plt.savefig(save_name)
    print(f"✅ 这里才是真正的完成！图片已保存至: {save_name}")
    plt.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="poyanghu/full_stack_2band.tif", help="Input Stack TIFF")
    parser.add_argument("--output", default="poyanghu/flood_analysis", help="Output prefix")
    parser.add_argument("--mode", default="VVVH", choices=["VV", "VVVH"], help="Analysis Mode")
    args = parser.parse_args()
    
    run_analysis(args.input, args.output, args.mode)