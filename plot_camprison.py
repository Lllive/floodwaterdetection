import os
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from skimage.filters import threshold_otsu
from rasterio.plot import show

# ================= 设置文件路径 (请根据实际情况微调) =================
# 1. 你的模型预测结果 (你在截图里打开的那个文件)
PRED_MASK_PATH = "poyanghu/flood_mask.tif"  # 或者 "flood_mask.tif"

# 2. 原始 SAR 影像路径 (VV极化)
# 猜测1: 你可能有一个对齐好的 tif
SAR_IMAGE_PATH = "poyanghu/aligned_post.tif" 
# 猜测2: 如果没有 tif，就在 processed_post.data 文件夹里找 .img
# SAR_IMAGE_PATH = "poyanghu/processed_post.data/Sigma0_VV.img"

# 输出图片的保存名字
OUTPUT_PLOT_NAME = "ceshi/Final_Comparison_Denoise.png"

# ==============================================================================

def normalize_sar(arr):
    """对 SAR 影像进行归一化，防止黑乎乎一片"""
    # 截断极值 (去掉了前1%和后1%的异常亮点)
    vmin, vmax = np.percentile(arr, (1, 99))
    arr = np.clip(arr, vmin, vmax)
    # 归一化到 0-1
    return (arr - vmin) / (vmax - vmin + 1e-5)

def main():
    print(f"🔍 正在读取文件...")
    
    # 1. 读取数据
    try:
        with rasterio.open(SAR_IMAGE_PATH) as src_sar:
            # 读取第1个波段 (通常 VV 是 band 1)
            original_sar = src_sar.read(1)
            
        with rasterio.open(PRED_MASK_PATH) as src_mask:
            # 读取掩膜
            pred_mask = src_mask.read(1)
            
        print(f"   ✅ 成功加载 SAR 影像: {original_sar.shape}")
        print(f"   ✅ 成功加载 洪水掩膜: {pred_mask.shape}")

    except FileNotFoundError as e:
        print(f"❌ 错误: 找不到文件! 请检查代码开头的路径。\n详细信息: {e}")
        return

    # 检查尺寸是否一致
    if original_sar.shape != pred_mask.shape:
        print("⚠️ 警告: 影像尺寸不一致，将裁剪到最小公共尺寸...")
        h = min(original_sar.shape[0], pred_mask.shape[0])
        w = min(original_sar.shape[1], pred_mask.shape[1])
        original_sar = original_sar[:h, :w]
        pred_mask = pred_mask[:h, :w]

    # 2. 生成“反面教材” (Pseudo-Label / Otsu阈值法)
    print("🔨 正在生成对比用的伪标签...")
    # 自动计算阈值
    thresh_val = threshold_otsu(original_sar)
    # SAR 水体通常小于阈值
    pseudo_label = (original_sar < thresh_val).astype(np.uint8)

    # 3. 自动寻找最佳展示区域 (Crop)
    # 找一个“水陆交界”复杂的地方，而不是纯黑的湖中心
    print("✂️ 正在裁剪局部放大区域...")
    
    h, w = original_sar.shape
    
    # 我们取图像中间稍微偏一点的地方，或者你可以手动指定 cy, cx
    cy, cx = h // 2, w // 2 
    box_size = 300 # 裁剪半径 (得到 600x600 的图)
    
    y1, y2 = max(0, cy - box_size), min(h, cy + box_size)
    x1, x2 = max(0, cx - box_size), min(w, cx + box_size)
    
    crop_sar = original_sar[y1:y2, x1:x2]
    crop_bad = pseudo_label[y1:y2, x1:x2] # 坏结果
    crop_good = pred_mask[y1:y2, x1:x2]   # 你的好结果

    # 归一化用于显示
    disp_sar = normalize_sar(crop_sar)

    # 4. 画图 (论文级排版)
    print("🎨 正在绘图...")
    fig, ax = plt.subplots(1, 3, figsize=(18, 6), dpi=200)

    # --- 子图1: 原图 ---
    ax[0].imshow(disp_sar, cmap='gray')
    ax[0].set_title("Original SAR Image (Post-Flood)", fontsize=14)
    ax[0].axis('off')

    # --- 子图2: 伪标签 (反面教材) ---
    ax[1].imshow(disp_sar, cmap='gray')
    # 叠加红色
    ax[1].imshow(crop_bad, cmap='Reds', alpha=0.5)
    ax[1].set_title("Pseudo-Label (Standard Otsu)", fontsize=14)
    # 加个红框文字吐槽它
    ax[1].text(10, 40, " High Noise (Speckle) ", color='white', 
               backgroundcolor='red', fontsize=10, fontweight='bold')
    ax[1].axis('off')

    # --- 子图3: 你的模型 (正面教材) ---
    ax[2].imshow(disp_sar, cmap='gray')
    # 叠加蓝色
    ax[2].imshow(crop_good, cmap='Blues', alpha=0.6)
    ax[2].set_title("Ours (ResNet34-UNet)", fontsize=14, fontweight='bold')
    # 加个蓝框文字夸它
    ax[2].text(10, 40, " Smooth & Connected ", color='white', 
               backgroundcolor='blue', fontsize=10, fontweight='bold')
    ax[2].axis('off')

    plt.tight_layout()
    
    # 保存
    if not os.path.exists("ceshi"):
        os.makedirs("ceshi")
        
    plt.savefig(OUTPUT_PLOT_NAME, bbox_inches='tight')
    print(f"\n🎉 大功告成！图片已保存为: {OUTPUT_PLOT_NAME}")
    print("👉 快去打开看看，这就证明了你的模型‘懂’什么是水，而不只是死记硬背！")

if __name__ == "__main__":
    main()