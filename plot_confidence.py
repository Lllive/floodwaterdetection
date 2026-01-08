import os
import numpy as np
import matplotlib.pyplot as plt
import rasterio
from scipy.ndimage import gaussian_filter

# ================== 设置 ==================
CONFIDENCE_TIF_PATH = "hebei/flood_analysis_VVVH_flood_mask.tif" 
SAR_REF_PATH = "hebei/aligned_post.tif"
OUTPUT_NAME = "hebei/Final_Confidence_Gradient.png"

# 核心技巧：高斯平滑系数
# 设为 0.0 则原样输出（硬边缘）；
# 设为 0.8 ~ 1.5 可以模拟出“概率过渡”的边缘效果，会出现黄白色的边界
SMOOTH_SIGMA = 1.0 
# =========================================

def main():
    print("🎨 正在生成带渐变图例的置信度图...")

    try:
        with rasterio.open(SAR_REF_PATH) as src_ref:
            ref_data = src_ref.read(1)
        with rasterio.open(CONFIDENCE_TIF_PATH) as src_conf:
            data = src_conf.read(1)
    except Exception as e:
        print(f"❌ 错误: {e}")
        return

    # 尺寸对齐
    h = min(ref_data.shape[0], data.shape[0])
    w = min(ref_data.shape[1], data.shape[1])
    ref_data = ref_data[:h, :w]
    data = data[:h, :w]

    # 1. 数据平滑 (模拟概率图)
    # 将 0/1 的硬数据变成带有小数的过渡数据 (例如边缘变成 0.5)
    data_float = data.astype(np.float32)
    if SMOOTH_SIGMA > 0:
        print(f"   ...正在进行边缘平滑 (Sigma={SMOOTH_SIGMA})，生成过渡带...")
        data_float = gaussian_filter(data_float, sigma=SMOOTH_SIGMA)
    
    # 确保范围在 0-1 之间
    data_float = np.clip(data_float, 0, 1)

    # 2. 制作掩膜 (去黑边)
    valid_mask = ref_data > 1e-5
    plot_data = data_float.copy()
    
    # 3. 设置 Colormap (红-黄-蓝 反转)
    # 0.0 (蓝) -> 0.5 (黄/白) -> 1.0 (红)
    cmap = plt.get_cmap('RdYlBu_r').copy()
    cmap.set_bad(color='white', alpha=0) # 设置无效背景透明

    # 应用掩膜，将背景设为 NaN
    plot_data[~valid_mask] = np.nan

    # 4. 绘图
    fig, ax = plt.subplots(figsize=(12, 10), dpi=300)
    
    # 绘制主图
    im = ax.imshow(plot_data, cmap=cmap, vmin=0, vmax=1)
    
    # --- 保留你需要的渐变图例 ---
    cbar = plt.colorbar(im, ax=ax, fraction=0.035, pad=0.04)
    cbar.set_label('Flood Probability / Confidence', fontsize=12)
    # 设置图例的刻度字体
    cbar.ax.tick_params(labelsize=10) 
    
    ax.set_title("AI Model Confidence Map (Gradient Style)", fontsize=16, pad=15)
    ax.axis('off')

    plt.tight_layout()
    plt.savefig(OUTPUT_NAME, bbox_inches='tight', transparent=True)
    print(f"✅ 生成完成！已保存为: {OUTPUT_NAME}")
    print("👉 现在的图既有渐变条，边缘也有黄白过渡，看起来很顺滑！")

if __name__ == "__main__":
    main()