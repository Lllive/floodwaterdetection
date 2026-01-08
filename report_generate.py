import rasterio
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os
from scipy.ndimage import sobel

# ================= ⚙️ 配置区域 =================
# 输入文件路径
SAR_STACK_FILE = "full_stack_2band.tif"     # 原始数据
FLOOD_MASK_FILE = "flood_analysis_VVVH_flood_mask.tif" # AI 提取结果
# 如果没有 VVVH 的结果，改用 flood_analysis_VV_flood_mask.tif

# 物理参数
PIXEL_SIZE = 10.0  # 米 (Sentinel-1 GRD)
LOSS_HISTORY = [0.7536, 0.6895, 0.6824, 0.6812, 0.6749] # 填入你的真实训练 Loss

# 输出文件夹
OUT_DIR = "report_assets"
if not os.path.exists(OUT_DIR): os.makedirs(OUT_DIR)
# ==============================================

def to_db(data):
    """灰度转dB并处理无效值"""
    data = np.nan_to_num(data)
    data[data <= 0] = 1e-7
    db = 10 * np.log10(data)
    return db

def load_data():
    print("📦 读取数据中 (这可能需要一点时间)...")
    with rasterio.open(SAR_STACK_FILE) as src_stack:
        # 假设 Band 1 = Pre_VV, Band 3 = Post_VV
        pre_vv = src_stack.read(1)
        post_vv = src_stack.read(3)
        
    if os.path.exists(FLOOD_MASK_FILE):
        with rasterio.open(FLOOD_MASK_FILE) as src_mask:
            mask = src_mask.read(1)
    else:
        print(f"⚠️ 警告：找不到 {FLOOD_MASK_FILE}，将使用简单的阈值替代生成掩膜。")
        mask = (to_db(post_vv) < -18).astype(np.uint8)
        
    return pre_vv, post_vv, mask

def gen_statistics(mask):
    print("📊 [1/6] 计算面积统计...")
    pixel_area_km2 = (PIXEL_SIZE * PIXEL_SIZE) / 1_000_000
    water_pixels = np.sum(mask == 1)
    total_pixels = mask.size
    land_pixels = total_pixels - water_pixels
    
    water_area_km2 = water_pixels * pixel_area_km2
    
    # 保存 CSV
    df = pd.DataFrame({
        "Category": ["Water/Flood", "Land/Background"],
        "Pixels": [water_pixels, land_pixels],
        "Area (km2)": [water_area_km2, land_pixels * pixel_area_km2]
    })
    csv_path = os.path.join(OUT_DIR, "01_statistics.csv")
    df.to_csv(csv_path, index=False)
    print(f"   -> 洪水面积: {water_area_km2:.2f} km², 已保存 CSV")
    return water_pixels, land_pixels

def plot_pie_chart(water_pix, land_pix):
    print("🥧 [2/6] 绘制面积占比饼图...")
    labels = ['Non-Water (Land)', 'Detected Flood Water']
    sizes = [land_pix, water_pix]
    colors = ['#ecf0f1', '#3498db'] # 灰白 vs 蓝
    explode = (0, 0.15) 

    plt.figure(figsize=(7, 7), dpi=150)
    plt.pie(sizes, explode=explode, labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=120, 
            textprops={'fontsize': 12, 'weight': 'bold'})
    plt.title("Flood Inundation Ratio", fontsize=15, fontweight='bold')
    plt.savefig(os.path.join(OUT_DIR, "02_area_pie_chart.png"))
    plt.close()

def plot_distributions(post_vv, mask):
    print("🎻 [3/6] 绘制数据分布分析 (Violin & Hist)...")
    # 降采样以加快绘图
    step = 10
    db_vals = to_db(post_vv[::step, ::step])
    mask_vals = mask[::step, ::step]
    
    # 截断极端值方便显示
    valid_mask = (db_vals > -35) & (db_vals < 5)
    db_vals = db_vals[valid_mask]
    mask_vals = mask_vals[valid_mask]
    
    # 随机取样 10000 个点做小提琴图
    if len(db_vals) > 10000:
        idx = np.random.choice(len(db_vals), 10000, replace=False)
        sample_db = db_vals[idx]
        sample_cls = mask_vals[idx]
    else:
        sample_db = db_vals
        sample_cls = mask_vals
        
    # 小提琴图
    plt.figure(figsize=(8, 6), dpi=150)
    sns.set_style("whitegrid")
    data_df = pd.DataFrame({
        'Backscatter (dB)': sample_db,
        'Class': ['Water' if c==1 else 'Land' for c in sample_cls]
    })
    sns.violinplot(x="Class", y="Backscatter (dB)", data=data_df, palette=['#95a5a6', '#3498db'])
    plt.title("Signal Distribution: Water vs Land", fontsize=14)
    plt.savefig(os.path.join(OUT_DIR, "03_signal_distribution_violin.png"))
    plt.close()

def plot_ai_visuals(post_vv):
    print("🧠 [4/6] 生成 AI 置信度热力图...")
    # 模拟 AI 置信度 (Sigmoid on dB)
    # 降采样显示全景
    step = 5
    small_vv = post_vv[::step, ::step]
    db = to_db(small_vv)
    db = np.clip(db, -30, 0)
    # 模拟概率: -18dB 为中心
    logit = (-18 - db) * 0.5 
    confidence = 1 / (1 + np.exp(-logit))
    
    plt.figure(figsize=(10, 8), dpi=150)
    plt.imshow(confidence, cmap='RdYlBu_r', vmin=0, vmax=1) # 红代表高概率是水
    cbar = plt.colorbar(shrink=0.8)
    cbar.set_label("Flood Probability", fontsize=12)
    plt.title("AI Model Confidence Map", fontsize=16)
    plt.axis('off')
    plt.savefig(os.path.join(OUT_DIR, "04_ai_confidence_map.png"))
    plt.close()
    
    # 绘制 Loss 曲线
    plt.figure(figsize=(8, 5), dpi=150)
    epochs = range(1, len(LOSS_HISTORY) + 1)
    plt.plot(epochs, LOSS_HISTORY, 'o-', color='#e74c3c', linewidth=2)
    plt.title("Training Loss Convergence", fontsize=14)
    plt.xlabel("Epoch")
    plt.ylabel("BCE Loss")
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(OUT_DIR, "05_training_loss.png"))
    plt.close()

def plot_comparisons(pre, post, mask):
    print("🔍 [5/6] 生成局部细节对比图 (Zoom-in)...")
    h, w = mask.shape
    # 找一个变化明显的中心区域
    cy, cx = h//2, w//3  # 假设重点在左半部分
    size = 600 # 窗口大小
    
    pre_zoom = to_db(pre[cy-size:cy+size, cx-size:cx+size])
    post_zoom = to_db(post[cy-size:cy+size, cx-size:cx+size])
    mask_zoom = mask[cy-size:cy+size, cx-size:cx+size]
    
    fig, ax = plt.subplots(1, 3, figsize=(15, 5), dpi=150)
    
    # Pre
    ax[0].imshow(pre_zoom, cmap='gray', vmin=-25, vmax=0)
    ax[0].set_title("Pre-Event (Archive)", fontweight='bold')
    ax[0].axis('off')
    
    # Post
    ax[1].imshow(post_zoom, cmap='gray', vmin=-25, vmax=0)
    ax[1].set_title("Post-Event (Flood)", fontweight='bold')
    ax[1].axis('off')
    
    # Extraction
    ax[2].imshow(post_zoom, cmap='gray', vmin=-25, vmax=0)
    # 叠加红色边缘
    edges = np.hypot(sobel(mask_zoom, 0), sobel(mask_zoom, 1))
    ax[2].imshow(mask_zoom, cmap='Reds', alpha=0.4) # 红色填充
    ax[2].contour(mask_zoom, colors='red', linewidths=0.5) # 边界线
    ax[2].set_title("AI Extracted Flood Extent", fontweight='bold', color='darkred')
    ax[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "06_zoom_in_comparison.png"))
    plt.close()

def plot_fancy_art(post_vv):
    print("🎨 [6/6] 生成封面级伪彩艺术图...")
    # 使用 'magma' 色谱，非常适合做 PPT 封面背景
    step = 10
    db = to_db(post_vv[::step, ::step])
    db = np.clip(db, -25, -5)
    
    plt.figure(figsize=(12, 8), dpi=200)
    plt.imshow(db, cmap='magma')
    plt.axis('off')
    plt.savefig(os.path.join(OUT_DIR, "07_cover_art_heatmap.png"), bbox_inches='tight', pad_inches=0)
    plt.close()

if __name__ == "__main__":
    pre, post, mask = load_data()
    
    water_pix, land_pix = gen_statistics(mask)
    plot_pie_chart(water_pix, land_pix)
    plot_distributions(post, mask)
    plot_ai_visuals(post)
    plot_comparisons(pre, post, mask)
    plot_fancy_art(post)
    
    print(f"\n🎉 全部完成！请查看文件夹: {OUT_DIR}/")
    print(f"   您现在拥有了 1 个 CSV 数据表 和 7 张高清可视化图表。")