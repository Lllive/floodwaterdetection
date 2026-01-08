import rasterio
import numpy as np
import matplotlib.pyplot as plt
from rasterio.warp import reproject, Resampling
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

# ================= 配置区 =================
# 1. 你的 AI 预测结果 (作为基准参考)
S1_PRED_PATH = "poyanghu/flood_analysis_VVVH_flood_mask.tif"

# 2. Landsat-8 的波段文件
# 解压下载的 Landsat 压缩包，找到 B3 和 B6 文件
# Landsat 分辨率是 30m，我的代码会自动把它重采样到 10m 来匹配 S1，不用担心

L8_GREEN_PATH = "LC08_L2SP_..._SR_B3.TIF"  # 绿波段
L8_SWIR_PATH  = "LC08_L2SP_..._SR_B6.TIF"  # SWIR1 波段


# 3. MNDWI 阈值
# Landsat 的数值特性可能稍微不同，建议阈值设为 0 (0以上就是水) 
# 或者保守一点设 0.1，先跑一次看生成的图准不准
MNDWI_THRESH = 0.1
# =========================================

def align_raster(src_path, ref_profile, ref_shape):
    """
    核心函数：将 S2 影像(src) 强制重投影并对齐到 S1(ref) 的网格上
    """
    with rasterio.open(src_path) as src:
        # 创建一个和 S1 一样大的空数组
        dst_arr = np.zeros(ref_shape, dtype=np.float32)
        
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_arr,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=ref_profile['transform'],
            dst_crs=ref_profile['crs'],
            resampling=Resampling.bilinear # 双线性插值，平滑
        )
    return dst_arr

def main():
    print("🚀 开始交叉验证 (S1 AI Result vs S2 MNDWI)...")
    
    # 1. 读取 S1 预测结果 (基准)
    with rasterio.open(S1_PRED_PATH) as s1:
        s1_mask = s1.read(1)
        profile = s1.profile
        h, w = s1_mask.shape
        print(f"   📌 S1 基准尺寸: {w}x{h}, CRS: {s1.crs}")

    # 2. 读取并对齐 S2 波段
    print("   🔄 正在对齐 Sentinel-2 波段 (这可能需要一点时间)...")
    s2_green = align_raster(S2_GREEN_PATH, profile, (h, w))
    s2_swir = align_raster(S2_SWIR_PATH, profile, (h, w))
    
    # 3. 计算 MNDWI
    # 公式: (Green - SWIR) / (Green + SWIR)
    print("   🧮 计算 MNDWI 指数...")
    # 防止除以0
    denominator = s2_green + s2_swir
    denominator[denominator == 0] = 1e-5
    
    mndwi = (s2_green - s2_swir) / denominator
    
    # 4. 生成真值掩膜 (Ground Truth)
    # 0=非水, 1=水
    s2_water_mask = (mndwi > MNDWI_THRESH).astype(np.uint8)
    
    # 5. 处理无效区域 (可选)
    # 如果 S2 并没有完全覆盖 S1 的范围，没覆盖的地方全是0，会影响评价。
    # 简单做法：只评价 S2 有值的地方 (即 denominator > 0 的地方)
    valid_region = (denominator > 1e-4)
    
    # 提取有效像素进行对比
    y_true = s2_water_mask[valid_region].flatten()
    y_pred = s1_mask[valid_region].flatten()
    
    if len(y_true) == 0:
        print("❌ 错误：S1 和 S2 似乎没有重叠区域！请检查地理坐标系。")
        return

    # 6. 计算精度指标
    print("   📊 正在计算精度指标...")
    # 混淆矩阵
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # IoU (交并比) = TP / (TP + FP + FN)
    iou = tp / (tp + fp + fn)
    
    # F1-Score
    precision = tp / (tp + fp + 1e-5)
    recall = tp / (tp + fn + 1e-5)
    f1 = 2 * (precision * recall) / (precision + recall + 1e-5)
    
    print("\n" + "="*30)
    print(f"   ✅ 验证结果报告")
    print(f"   ---------------------------")
    print(f"   IoU (交并比):      {iou:.4f}  (>0.7合格, >0.85优秀)")
    print(f"   F1-Score:         {f1:.4f}")
    print(f"   Precision (查准):  {precision:.4f}  (是否误报?)")
    print(f"   Recall (查全):     {recall:.4f}     (是否漏报?)")
    print(f"   ---------------------------")
    print(f"   MNDWI 阈值: {MNDWI_THRESH}")
    print("="*30 + "\n")

    # 7. 可视化对比图 (保存)
    print("   🎨 生成对比图: validation_result.png")
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    
    # 显示时简单降采样防止卡顿
    ds = 10 
    
    ax[0].imshow(s1_mask[::ds, ::ds], cmap='gray')
    ax[0].set_title("Sentinel-1 AI Prediction")
    
    ax[1].imshow(s2_water_mask[::ds, ::ds], cmap='Blues')
    ax[1].set_title(f"Sentinel-2 Ground Truth (MNDWI > {MNDWI_THRESH})")
    
    # 差异图: 
    # 绿色=正确(TP), 红色=误报(FP), 黄色=漏报(FN), 黑色=背景
    diff_map = np.zeros_like(s1_mask[::ds,::ds], dtype=np.float32)
    p = s1_mask[::ds, ::ds]
    t = s2_water_mask[::ds, ::ds]
    
    # 构造RGB差异
    rgb = np.zeros((p.shape[0], p.shape[1], 3))
    rgb[(p==1) & (t==1)] = [0, 1, 0] # Green: Match
    rgb[(p==1) & (t==0)] = [1, 0, 0] # Red: S1说有水，S2说没水 (误报)
    rgb[(p==0) & (t==1)] = [1, 1, 0] # Yellow: S1说没水，S2说有水 (漏报)
    
    ax[2].imshow(rgb)
    ax[2].set_title("Difference (Green=Match, Red=FP, Yellow=FN)")
    
    plt.tight_layout()
    plt.savefig("validation_result.png")
    plt.close()
    print("✨ 完成！")

if __name__ == "__main__":
    main()