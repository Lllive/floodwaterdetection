import rasterio
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

def analyze_results(mask_path="flood_mask.tif", output_png="final_vis.png"):
    print("正在生成可视化报告...")
    
    # 1. 读取生成的洪水掩膜
    with rasterio.open(mask_path) as src:
        mask = src.read(1) # 读取第一波段（0是背景，1是水）
        
        # ==========================================
        # 🚨 关键修正点: 强制指定物理分辨率
        # ==========================================
        # 原因：原始文件是WGS84坐标系，src.res 读取的是经纬度(度)，不是米。
        # 如果不手动指定，面积算出来会是0.000003。
        # 我们假设这是 Sentinel-1 GRD 数据，标准像素间距约为 10米。
        pixel_size_x = 10.0  # 米
        pixel_size_y = 10.0  # 米
        pixel_area_m2 = pixel_size_x * pixel_size_y # 单个像素 100 平方米
        # ==========================================

    # 2. 统计面积
    print("正在计算像素点 (可能需要几秒钟)...")
    water_pixels = np.sum(mask == 1)
    total_pixels = mask.size
    land_pixels = total_pixels - water_pixels
    
    # 换算公式: (像素数 * 100) / 1,000,000 = 平方公里
    flooded_area_km2 = (water_pixels * pixel_area_m2) / 1_000_000
    land_area_km2 = (land_pixels * pixel_area_m2) / 1_000_000
    
    print(f"---------------------------")
    print(f"📊 统计结果 (基于 10m 分辨率假设):")
    print(f"   - 水体像素数 (Water Pixels): {water_pixels:,}")
    print(f"   - 估算水体面积 (Water Area) : {flooded_area_km2:,.2f} km²")
    print(f"   - 估算陆地面积 (Land Area)  : {land_area_km2:,.2f} km²")
    print(f"---------------------------")

    # 3. 保存统计到 CSV
    df = pd.DataFrame({
        "Category": ["Water/Flood", "Land/Background"],
        "Pixels": [water_pixels, land_pixels],
        "Area_km2": [flooded_area_km2, land_area_km2]
    })
    df.to_csv("flood_statistics.csv", index=False)
    print("✅ 面积统计已保存至: flood_statistics.csv")

    # 4. 生成缩略图 (因为原图太大，我们降采样显示)
    print("正在生成全景预览图...")
    # 降采样比例 (每 20 个像素取 1 个，28000 -> 1400，既清晰又不卡)
    scale = 20 
    small_mask = mask[::scale, ::scale]

    plt.figure(figsize=(12, 10), dpi=150)
    # 使用自定义配色: 0(陆地)=透明/白色, 1(水)=深蓝色
    # 创建一个 Masked Array，把 0 (陆地) 隐藏掉，只显示水
    masked_data = np.ma.masked_where(small_mask == 0, small_mask)
    
    # 设置背景为白色 (陆地)，水体为深蓝色
    plt.imshow(np.ones_like(small_mask), cmap='Greys', vmin=0, vmax=1) # 白色底
    plt.imshow(masked_data, cmap='Blues', interpolation='nearest', vmin=0, vmax=1.5) # 蓝色水体
    
    plt.title(f"Large-Scale Flood Extraction Result\nTotal Water Area: {flooded_area_km2:,.0f} $km^2$", fontsize=14, fontweight='bold')
    plt.axis('off') # 关掉坐标轴让图更干净
    
    plt.tight_layout()
    plt.savefig(output_png, bbox_inches='tight')
    print(f"✅ 可视化大图已保存至: {output_png}")

if __name__ == "__main__":
    try:
        analyze_results()
    except Exception as e:
        print(f"❌ 出错了: {e}")
        print("提示: 请确保当前目录下有 'flood_mask.tif'")