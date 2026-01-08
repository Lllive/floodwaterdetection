import rasterio
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
import os

# ================= 配置 =================
# 我们使用单极化结果（因为更干净），也可以用 dualy

VV_FILE   = "aligned_post.tif" 
MASK_FILE = "flood_mask.tif"  # 之前脚本生成的 mask，如果没有，下面会自动重新根据阈值生成
# 如果没有现成的 mask 文件，我们会现场算一个简单的
# =======================================

def load_data():
    print("📦 读取数据中...")
    with rasterio.open(VV_FILE) as src:
        data = src.read(1)
        # 简单的预处理转dB
        data = np.nan_to_num(data)
        data[data <= 0] = 1e-7
        db_data = 10 * np.log10(data)
        db_data = np.clip(db_data, -35, 5) # 截断一下方便画图
        
        # 现场生成一个 mask (假设 -16dB 阈值)
        mask = (db_data < -16).astype(int)
        # 过滤掉背景0值区域
        valid_pixels = db_data > -34 
    return db_data, mask, valid_pixels

def plot_pie_chart(mask, valid_pixels):
    print("📊 1. 生成面积占比饼图...")
    total_valid = np.sum(valid_pixels)
    water_count = np.sum(mask[valid_pixels])
    land_count = total_valid - water_count
    
    labels = ['Non-Water (Land)', 'Detected Water']
    sizes = [land_count, water_count]
    colors = ['#d3d3d3', '#3498db']
    explode = (0, 0.1) 

    plt.figure(figsize=(7, 7))
    plt.pie(sizes, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=140, textprops={'fontsize': 14})
    plt.title("Area Composition Analysis", fontsize=16, fontweight='bold')
    plt.savefig("ppt_1_area_pie_chart.png", dpi=150)
    print("✅ Saved: ppt_1_area_pie_chart.png")

def plot_violin(db_data, mask, valid_pixels):
    print("🎻 2. 生成分布小提琴图 (Violin Plot)...")
    # 为了画图快，随机采样 10000 个点
    rng = np.random.RandomState(42)
    
    # 只有有效区域
    valid_db = db_data[valid_pixels]
    valid_mask = mask[valid_pixels]
    
    sample_indices = rng.choice(len(valid_db), 10000, replace=False)
    sample_val = valid_db[sample_indices]
    sample_cls = valid_mask[sample_indices]
    
    plt.figure(figsize=(8, 6))
    sns.set_style("whitegrid")
    
    # 构造 Seaborn 需要的数据格式
    import pandas as pd
    df = pd.DataFrame({
        'Backscatter (dB)': sample_val,
        'Class': ['Water' if c==1 else 'Land' for c in sample_cls]
    })
    
    # 画小提琴图
    ax = sns.violinplot(x="Class", y="Backscatter (dB)", data=df, palette=['#d3d3d3', '#3498db'], split=False)
    
    # 标出阈值线
    plt.axhline(y=-16, color='r', linestyle='--', linewidth=2, label='Separation Threshold (-16dB)')
    plt.legend()
    plt.title("Statistical Distribution of Water vs Land", fontsize=14)
    plt.savefig("ppt_2_violin_distribution.png", dpi=150)
    print("✅ Saved: ppt_2_violin_distribution.png")

def plot_fancy_heatmap(db_data):
    print("🔥 3. 生成伪彩热力图 (Cover Art)...")
    plt.figure(figsize=(10, 8))
    # 使用 'magma' 或 'inferno' 这种很炫的色带
    plt.imshow(db_data, cmap='magma', vmin=-25, vmax=-5)
    plt.colorbar(label="Radar Intensity (dB)")
    plt.title("SAR Intensity Heatmap (False Color)", fontsize=16)
    plt.axis('off')
    plt.savefig("ppt_3_fancy_heatmap.png", dpi=200)
    print("✅ Saved: ppt_3_fancy_heatmap.png")

def plot_zoomed_boundary(db_data, mask):
    print("🔍 4. 生成边缘细节放大图...")
    h, w = db_data.shape
    # 找一个边缘丰富的地方 (比如图像中心偏左)
    cy, cx = h//2, w//2
    s = 200 # 窗口大小
    
    zoom_data = db_data[cy-s:cy+s, cx-s:cx+s]
    zoom_mask = mask[cy-s:cy+s, cx-s:cx+s]
    
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    
    ax[0].imshow(zoom_data, cmap='gray')
    ax[0].set_title("Raw SAR Signal")
    ax[0].axis('off')
    
    # 边缘叠加
    edges = np.zeros_like(zoom_mask)
    # 简单的梯度算边缘
    from scipy.ndimage import sobel
    edges = np.hypot(sobel(zoom_mask, 0), sobel(zoom_mask, 1))
    
    ax[1].imshow(zoom_data, cmap='gray')
    ax[1].imshow(edges, cmap='jet', alpha=0.6) # 叠加边缘
    ax[1].set_title("AI Detected Boundary")
    ax[1].axis('off')
    
    plt.savefig("ppt_4_edge_detail.png", dpi=150)
    print("✅ Saved: ppt_4_edge_detail.png")

if __name__ == "__main__":
    db, mask, valid = load_data()
    plot_pie_chart(mask, valid)
    plot_violin(db, mask, valid)
    plot_fancy_heatmap(db)
    plot_zoomed_boundary(db, mask)
    print("🎉 所有 PPT 增强素材生成完毕！")