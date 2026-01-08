import rasterio
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ================= 配置 =================
ALIGNED_PRE  = "aligned_pre.tif"
ALIGNED_POST = "aligned_post.tif"
# 这里填入你刚才运行日志里记录的 loss 值
LOSS_HISTORY = [0.6793, 0.6333, 0.6297, 0.6314, 0.6302, 0.6222] 
# =======================================

def plot_histogram():
    print("📊 正在绘制数据分布直方图...")
    with rasterio.open(ALIGNED_POST) as src:
        # 读取中心部分数据，避免读取全图太慢
        w, h = src.width, src.height
        data = src.read(1, window=rasterio.windows.Window(w//4, h//4, w//2, h//2)).flatten()
        
        # 1. 线性数据 (过滤掉0和极大值)
        linear_data = data[(data > 0) & (data < 1.0)]
        
        # 2. dB 数据
        db_data = 10 * np.log10(data[data > 0])
        db_data = db_data[(db_data > -35) & (db_data < 5)] # 截取有效范围

    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    # 线性直方图
    ax[0].hist(linear_data, bins=100, color='gray', alpha=0.7)
    ax[0].set_title("Raw Linear Data Distribution\n(Hard for AI to learn)")
    ax[0].set_xlabel("Backscatter Intensity (Linear)")
    ax[0].set_ylabel("Pixel Count")
    ax[0].text(0.5, 0.5, "Mostly Zeros!", transform=ax[0].transAxes, ha='center', color='red', fontsize=12)
    
    # dB 直方图
    ax[1].hist(db_data, bins=100, color='steelblue', alpha=0.8)
    ax[1].set_title("Log-Transformed (dB) Distribution\n(Clear Land vs Water separation)")
    ax[1].set_xlabel("Backscatter Intensity (dB)")
    ax[1].axvline(x=-16, color='red', linestyle='--', label='Water Threshold (~ -16dB)')
    ax[1].legend()
    ax[1].text(-25, ax[1].get_ylim()[1]*0.5, "Water", ha='center', fontsize=12, color='blue')
    ax[1].text(-10, ax[1].get_ylim()[1]*0.5, "Land", ha='center', fontsize=12, color='green')

    plt.tight_layout()
    plt.savefig("extra_histogram.png")
    print("✅ 直方图已保存: extra_histogram.png")

def plot_loss():
    print("📉 正在绘制 Loss 曲线...")
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(LOSS_HISTORY)+1), LOSS_HISTORY, marker='o', linestyle='-', color='darkorange', linewidth=2)
    plt.title("Model Training Loss Curve")
    plt.xlabel("Epochs")
    plt.ylabel("BCE Loss")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.xticks(range(1, len(LOSS_HISTORY)+1))
    plt.savefig("extra_loss_curve.png")
    print("✅ Loss曲线已保存: extra_loss_curve.png")

def plot_zoom_ins():
    print("🔍 正在绘制局部细节图...")
    # 我们找一个变化明显的区域 (坐标也是大致估算的，基于你的大图)
    # 假设我们取图像左上部的一个支流区域
    
    with rasterio.open(ALIGNED_PRE) as pre_src, rasterio.open(ALIGNED_POST) as post_src:
        w, h = pre_src.width, pre_src.height
        
        # 定义感兴趣区域 (ROI) - 这里取左上角稍微往中间一点
        # 你可以根据需要调整 x_off, y_off
        crop_size = 800
        x_off = w // 3
        y_off = h // 4
        
        win = rasterio.windows.Window(x_off, y_off, crop_size, crop_size)
        
        pre_data = pre_src.read(1, window=win)
        post_data = post_src.read(1, window=win)
        
        # 转 dB
        def to_vis(d):
            d = 10 * np.log10(np.clip(np.nan_to_num(d), 1e-7, 10))
            return d

        pre_vis = to_vis(pre_data)
        post_vis = to_vis(post_data)
        
        # 简单的变化检测
        diff = (post_vis < -16) & (pre_vis > -16)

        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        
        ax[0].imshow(pre_vis, cmap='gray', vmin=-25, vmax=0)
        ax[0].set_title("Zoom-in: Pre-Flood")
        ax[0].axis('off')
        
        ax[1].imshow(post_vis, cmap='gray', vmin=-25, vmax=0)
        ax[1].set_title("Zoom-in: Post-Flood")
        ax[1].axis('off')
        
        # 融合显示
        ax[2].imshow(post_vis, cmap='gray', vmin=-25, vmax=0)
        ax[2].imshow(diff, cmap='Reds', alpha=0.6)
        ax[2].set_title("Zoom-in: Inundated Areas")
        ax[2].axis('off')
        
        plt.tight_layout()
        plt.savefig("extra_zoom_in.png")
        print("✅ 细节图已保存: extra_zoom_in.png")

if __name__ == "__main__":
    plot_histogram()
    plot_loss()
    plot_zoom_ins()
    print("🎉 所有额外图表生成完毕！")