import argparse
import rasterio
import numpy as np
import torch
import cv2
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader
import os
import time
from torch.cuda.amp import autocast, GradScaler 

# === 稳定极速数据集类 ===
class TurboDataset(Dataset):
    def __init__(self, norm_data, coords, chip_size=256, mode='train'):
        self.img_data = norm_data 
        self.coords = coords
        self.chip_size = chip_size
        self.mode = mode

    def __len__(self):
        return len(self.coords)

    def __getitem__(self, idx):
        r, c = self.coords[idx]
        
        # 1. 切片
        chip_norm = np.array(self.img_data[:, r:r+self.chip_size, c:c+self.chip_size], copy=True)
        
        # 2. 修正点：使用 torch.tensor 而不是 from_numpy，更稳定
        img_tensor = torch.tensor(chip_norm, dtype=torch.float32)
        
        # 3. 标签生成
        mask_tensor = torch.zeros((1, self.chip_size, self.chip_size), dtype=torch.float32)
        
        if self.mode == 'train':
            target_band = chip_norm[-1, :, :]
            # 策略：简单物理阈值
            mask_numpy = (target_band < 0.4).astype(np.float32)
            mask_tensor = torch.tensor(mask_numpy, dtype=torch.float32).unsqueeze(0)

        return img_tensor, mask_tensor, (r, c)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="full_stack_2band.tif", help="Input file")
    parser.add_argument("--output", default="flood_mask.tif", help="Output file")
    parser.add_argument("--epochs", type=int, default=5)    
    parser.add_argument("--batch_size", type=int, default=64) 
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: File {args.input} not found.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Processing on: {device} (RTX 4080 Stable Mode)")

    # --- 1. 预处理 ---
    print("⏳ Loading & Pre-processing whole image into RAM...")
    t0 = time.time()
    with rasterio.open(args.input) as src:
        profile = src.profile
        raw_data = src.read().astype(np.float32)
    
    data_db = 10 * np.log10(raw_data + 1e-7)
    data_norm = np.clip(data_db, -30, 0)
    data_norm = (data_norm - (-30)) / 30.0
    
    del raw_data, data_db
    
    sys_mem = data_norm.nbytes / 1024 / 1024 / 1024
    print(f"✅ Image Ready in {time.time()-t0:.1f}s. RAM Usage: {sys_mem:.1f} GB")

    c, h, w = data_norm.shape
    
    # --- 2. 生成坐标 ---
    CHIP_SIZE = 256
    coords = []
    for i in range(0, h - CHIP_SIZE + 1, CHIP_SIZE):
        for j in range(0, w - CHIP_SIZE + 1, CHIP_SIZE):
            coords.append((i, j))
    print(f"📊 Total Patches to train: {len(coords)}")

    # --- 3. 模型 ---
    model = smp.Unet(encoder_name="resnet34", in_channels=c, classes=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = smp.losses.DiceLoss(mode='binary')
    
    # 修正点：兼容新旧 pytorch 版本
    try:
        scaler = torch.cuda.amp.GradScaler()
    except:
        scaler = GradScaler()

    # --- 4. 训练 ---
    print(f"\n🔥 Starting Training (Epochs: {args.epochs}, Batch: {args.batch_size})...")
    
    dataset_train = TurboDataset(data_norm, coords, mode='train')
    
    # 关键修正：num_workers=0
    # 因为数据都在内存里了，单线程切片速度 > GPU计算速度，所以不需要多线程
    loader_train = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True, num_workers=0)

    model.train()
    for ep in range(args.epochs):
        start_time = time.time()
        epoch_loss = 0
        count = 0
        
        for i, (imgs, masks, _) in enumerate(loader_train):
            imgs, masks = imgs.to(device), masks.to(device)
            
            optimizer.zero_grad()
            
            with autocast():
                out = model(imgs)
                loss = loss_fn(out, masks)
            
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            epoch_loss += loss.item()
            count += 1
            
            if i % 10 == 0:
                print(f"\rEpoch {ep+1} | {(i+1)*args.batch_size}/{len(coords)} | Loss: {loss.item():.4f}", end="")
        
        time_ep = time.time() - start_time
        print(f"\rEpoch {ep+1}/{args.epochs} Done | Avg Loss: {epoch_loss/count:.4f} | Time: {time_ep:.1f}s")

    # --- 5. 预测 ---
    print(f"\n🔮 Predicting...")
    model.eval()
    dataset_pred = TurboDataset(data_norm, coords, mode='predict')
    
    # 预测时也设为 0
    loader_pred = DataLoader(dataset_pred, batch_size=args.batch_size*2, shuffle=False, num_workers=0)
    
    result_map = np.zeros((h, w), dtype=np.uint8)

    with torch.no_grad():
        batch_idx = 0
        for imgs, _, locations in loader_pred:
            imgs = imgs.to(device)
            
            with autocast():
                preds = model(imgs).sigmoid()
            
            preds = preds.cpu().numpy()
            
            batch_idx += 1
            if batch_idx % 10 == 0:
                print(f"\rBatch {batch_idx}/{len(loader_pred)}...", end="")

            for k in range(len(locations[0])):
                r_start = locations[0][k].item()
                c_start = locations[1][k].item()
                patch_pred = (preds[k, 0, :, :] > 0.5).astype(np.uint8)
                result_map[r_start:r_start+CHIP_SIZE, c_start:c_start+CHIP_SIZE] = patch_pred

    # --- 6. 保存 ---
    print(f"\n💾 Saving to {args.output}...")
    profile.update(count=1, dtype=rasterio.uint8, nodata=0, compress='lzw')
    with rasterio.open(args.output, 'w', **profile) as dst:
        dst.write(result_map, 1)
        
    print("🎉 All Done!")

if __name__ == '__main__':
    main()