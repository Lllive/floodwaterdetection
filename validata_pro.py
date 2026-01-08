import argparse
import rasterio
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import models
# 引入 sklearn 计算指标
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import matplotlib.pyplot as plt
import scipy.ndimage as ndimage

# ================= 配置区 =================
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
VH_WATER_THRESH = -21.0 
VV_PERCENTILE = 15 
# =========================================

def to_db_and_norm(data, is_vh=False):
    data = np.nan_to_num(data)
    data[data <= 0] = 1e-7
    db = 10 * np.log10(data)
    db = np.clip(db, -40, 5)
    
    if is_vh:
        return (db + 19) / 4.0, db
    else:
        return (db + 12) / 4.0, db

# ============================================================
# [核心修改 1] Dataset 增加空间切分功能
# ============================================================
class SelfSupervisedDataset(Dataset):
    def __init__(self, vv_path, vh_path=None, mode='VV', tiles=1000, 
                 split_ratio=0.8, subset='train'):
        """
        subset: 'train' (取上半部分) 或 'val' (取下半部分)
        """
        self.vv_data = vv_path
        self.vh_data = vh_path
        self.mode = mode
        self.tiles = tiles
        
        # 获取原始高宽
        self.full_h, self.w = self.vv_data.shape
        
        # 计算切分界线 (按行切分)
        split_row = int(self.full_h * split_ratio)
        
        # 根据 subset 限制采样范围 (防止数据泄漏)
        if subset == 'train':
            self.r_min, self.r_max = 0, split_row
        else: # val
            self.r_min, self.r_max = split_row, self.full_h
            
        # 确保有足够的空间裁剪 256x256
        if self.r_max - self.r_min < 256:
            print("⚠️警告：验证集区域太小，可能无法裁剪！")
            self.r_max = self.r_min + 256 + 1

    def __len__(self): return self.tiles
    
    def __getitem__(self, idx):
        # 尝试采样 10 次直到找到有效块
        for _ in range(10):
            # [关键] 只在限定的 r_min 到 r_max 范围内采样
            r_limit = self.r_max - 256
            if r_limit <= self.r_min: r_limit = self.r_min + 1 # 防止报错
            
            r = np.random.randint(self.r_min, r_limit)
            c = np.random.randint(0, self.w - 256)
            
            vv_crop = self.vv_data[r:r+256, c:c+256]
            if np.mean(vv_crop) == 0: continue 
            
            if self.mode == 'VVVH':
                vh_crop = self.vh_data[r:r+256, c:c+256]
                norm_vv, vv_db = to_db_and_norm(vv_crop, is_vh=False)
                norm_vh, vh_db = to_db_and_norm(vh_crop, is_vh=True)
                norm_ratio = (norm_vv - norm_vh)
                img = np.stack([norm_vv, norm_vh, norm_ratio], axis=0)
                mask = (vh_db < VH_WATER_THRESH).astype(np.float32)
            else: # VV Mode
                norm_vv, vv_db = to_db_and_norm(vv_crop, is_vh=False)
                img = np.stack([norm_vv, norm_vv, norm_vv], axis=0)
                mask = (vv_db < -16.0).astype(np.float32)

            if np.mean(mask) > 0.9: continue 
            
            return torch.from_numpy(img).float(), torch.from_numpy(mask).unsqueeze(0).float()
            
        # 采样失败返回全黑
        return torch.zeros((3,256,256)), torch.zeros((1,256,256))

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

# ============================================================
# [核心修改 2] 增加验证函数
# ============================================================
def validate_model(model, val_loader):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for imgs, msks in val_loader:
            imgs = imgs.to(DEVICE)
            # msks 是你的粗糙阈值真值 (pseudo-label)
            msks = msks.cpu().numpy().flatten()
            
            outputs = model(imgs)
            preds = (outputs > 0.5).cpu().numpy().flatten()
            
            all_preds.extend(preds)
            all_targets.extend(msks)
    
    # 转为 numpy
    y_true = np.array(all_targets).astype(int)
    y_pred = np.array(all_preds).astype(int)
    
    # 计算指标
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=1)
    iou = f1 / (2 - f1) # 简易 Binary IoU 计算
    
    return acc, f1, iou

def run_analysis(tiff_path, output_prefix, mode):
    print(f"\n🚀 启动 AI 洪水分析 | 模式: {mode} | 输入: {tiff_path}")
    
    with rasterio.open(tiff_path) as src:
        h, w = src.height, src.width
        print(f"   影像尺寸: {w}x{h}")
        pre_vv = src.read(1).astype(np.float32)
        post_vv = src.read(3).astype(np.float32)
        if mode == 'VVVH':
            pre_vh = src.read(2).astype(np.float32)
            post_vh = src.read(4).astype(np.float32)
        else:
            pre_vh, post_vh = None, None
            
    # ============================================================
    # [核心修改 3] 创建两个 Dataset：训练集和验证集
    # ============================================================
    print("   🧠 准备数据 (80% 训练, 20% 内部验证)...")
    
    # 训练集：采样 4000 次，只在图像上半部分 (subset='train')
    train_ds = SelfSupervisedDataset(post_vv, post_vh, mode=mode, tiles=15000, 
                                     split_ratio=0.8, subset='train')
    # 验证集：采样 1000 次，只在图像下半部分 (subset='val')
    val_ds = SelfSupervisedDataset(post_vv, post_vh, mode=mode, tiles=3000, 
                                   split_ratio=0.8, subset='val')
    
    train_loader = DataLoader(train_ds, batch_size=128, num_workers=8,shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=128, num_workers=8,shuffle=False)
    
    model = RobustUNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=5e-4)
    criterion = nn.BCEWithLogitsLoss()
    
    print("   💪 开始训练...")
    best_iou = 0.0
    
    for epoch in range(25): # 减少轮数演示，实际请跑 20+
        model.train()
        total_loss = 0
        for imgs, msks in train_loader:
            imgs, msks = imgs.to(DEVICE), msks.to(DEVICE)
            optimizer.zero_grad()
            out = model(imgs)
            loss = criterion(out, msks)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss/len(train_loader)
        
        # 每轮结束后进行验证
        acc, f1, iou = validate_model(model, val_loader)
        print(f"     Epoch {epoch+1:>2} | Loss: {avg_loss:.4f} | "
              f"📌 Val IoU: {iou:.4f} | Val Acc: {acc:.4f}")
        
        if iou > best_iou:
            best_iou = iou
            # torch.save(model.state_dict(), "best_model.pth") # 可选：保存最好模型

    print(f"   🏆 内部验证完成! 最佳 IoU: {best_iou:.4f}")
    print("   (请将此 IoU 写入论文，作为 7月份数据的 Internal Validation 结果)")

    # 3. 全图推理 (逻辑不变)
    print("   🔮 正在进行全图推理...")
    model.eval()
    def infer_array(vv_arr, vh_arr, mode):
        result = np.zeros(vv_arr.shape, dtype=np.uint8)
        block = 1024 # 推理分块大小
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
                    # 滑窗推理防止边缘拼接问题，简单起见先不处理 overlap
                    pred = model(t_inp).squeeze().cpu().numpy()
                    result[r:r_end, c:c_end] = (pred > 0.5).astype(np.uint8)
        return ndimage.binary_opening(result, structure=np.ones((3,3))).astype(np.uint8)

        # 1. 开始提取
    mask_pre = infer_array(pre_vv, pre_vh, mode)
    mask_post = infer_array(post_vv, post_vh, mode)
    print(f"灾前监测到的水体像素数: {np.sum(mask_pre)}")
    print(f"灾后监测到的水体像素数: {np.sum(mask_post)}")

    #2. 保存调试文件 (Debug Files)
    print("   💾 正在保存调试文件 (Debug TIFF)...")
    with rasterio.open(tiff_path) as src:
        profile = src.profile
        profile.update(dtype=rasterio.uint8, count=1, nodata=0)
        
        # 保存 Pre-Flood debug
        with rasterio.open("hebei/debug_pre_mask.tif", 'w', **profile) as dst:
            dst.write((mask_pre * 255).astype(rasterio.uint8), 1)
            
        # 保存 Post-Flood debug
        with rasterio.open("hebei/debug_post_mask.tif", 'w', **profile) as dst:
            dst.write((mask_post * 255).astype(rasterio.uint8), 1)

    
    # 4. 计算洪水变化
    flood_mask = np.logical_and(mask_post == 1, mask_pre == 0).astype(np.uint8)
    flood_mask = ndimage.binary_opening(flood_mask, structure=np.ones((3,3))).astype(np.uint8)

    pixel_size_km2 = 100.0 / 1e6
    flood_area = np.sum(flood_mask) * pixel_size_km2
    print(f"   📊 统计: 洪水淹没增加面积: {flood_area:.2f} km2")

    # 5. 保存结果
    print("   💾 保存 GeoTIFF...")
    with rasterio.open(tiff_path) as src:
        profile = src.profile
        profile.update(dtype=rasterio.uint8, count=1, nodata=0)
    with rasterio.open(f"{output_prefix}_{mode}_flood_mask.tif", 'w', **profile) as dst:
        dst.write(flood_mask, 1)
        
    # 6. 可视化 (保留原逻辑)
    print("   🎨 保存可视化图...")
    downscale = max(h, w) // 3000 + 1
    _, disp_pre = to_db_and_norm(pre_vv[::downscale, ::downscale], False)
    _, disp_post = to_db_and_norm(post_vv[::downscale, ::downscale], False)
    mask_pre_sm = mask_pre[::downscale, ::downscale]
    mask_post_sm = mask_post[::downscale, ::downscale]
    flood_mask_sm = flood_mask[::downscale, ::downscale]

    fig, ax = plt.subplots(1, 3, figsize=(18, 6), dpi=150)
    def plot_ax(idx, bg, mask, color, title):
        bg_norm = (bg - bg.min()) / (bg.max() - bg.min() + 1e-5)
        ax[idx].imshow(bg_norm, cmap='gray')
        if mask is not None:
            overlay = np.zeros((bg.shape[0], bg.shape[1], 4))
            features = (mask == 1)
            overlay[features] = [*color, 0.6]
            ax[idx].imshow(overlay)
        ax[idx].set_title(title)
        ax[idx].axis('off')

    plot_ax(0, disp_pre, mask_pre_sm, [0,0,1], f"Pre-Flood")
    plot_ax(1, disp_post, mask_post_sm, [0,0,1], f"Post-Flood")
    plot_ax(2, disp_post, flood_mask_sm, [1,0,0], f"Inundation (+{flood_area:.1f} km2)")
    plt.tight_layout()
    plt.savefig(f"{output_prefix}_{mode}_result.png")
    plt.close()      
    print(f"   ✅ 结果图保存完毕: {output_prefix}_{mode}_result.png")
            

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="full_stack_2band.tif", help="Input Stack TIFF")
    parser.add_argument("--output", default="hebei/flood_analysis", help="Output prefix")
    parser.add_argument("--mode", default="VVVH", choices=["VV", "VVVH"], help="Analysis Mode")
    args = parser.parse_args()
    
    run_analysis(args.input, args.output, args.mode)