import rasterio
import os
import numpy as np

# ================== 设置路径 ==================
# 源文件：SNAP 处理生成的 .img 文件
SOURCE_IMG = "processed_post.data/Sigma0_VV.img"

# 目标文件：你需要生成的 .tif 文件
TARGET_TIF = "hebei/aligned_post.tif"

# 你的掩膜文件 (为了确保尺寸一致，我们要参考它的元数据)
# 你的截图里显示这个文件叫 flood_analysis_VV_flood_mask.tif
REF_MASK = "hebei/flood_analysis_VVVH_flood_mask.tif"
# =============================================

def main():
    print(f"🚀 正在将 .img 转换为 .tif ...")
    
    # 1. 读取原始 .img 数据
    try:
        with rasterio.open(SOURCE_IMG) as src:
            # 读取第一波段
            data = src.read(1)
            profile = src.profile
            print(f"   ✅ 读取源文件成功: {data.shape}")
    except Exception as e:
        print(f"❌ 找不到源文件 {SOURCE_IMG}，请检查路径！\n详细错误: {e}")
        return

    # 2. 检查掩膜尺寸 (这是为了防止底图和掩膜差几个像素对不上)
    try:
        with rasterio.open(REF_MASK) as mask_src:
            mask_shape = mask_src.shape
            print(f"   ℹ️ 参考掩膜尺寸: {mask_shape}")
            
            # 如果尺寸不一致，进行裁剪
            if data.shape != mask_shape:
                print("   ⚠️ 警告: 尺寸不匹配，正在裁剪底图以匹配掩膜...")
                h = min(data.shape[0], mask_shape[0])
                w = min(data.shape[1], mask_shape[1])
                data = data[:h, :w]
                # 更新 profile 的宽高
                profile.update(width=w, height=h)
            else:
                print("   ✅ 尺寸匹配，无需裁剪。")
                
    except FileNotFoundError:
        print("   ⚠️ 没找到掩膜文件做参考，将直接转换原图（画图时如果尺寸报错请自行裁剪）。")

    # 3. 保存为 TIF
    # 更新驱动为 GTiff
    profile.update(driver='GTiff')
    
    with rasterio.open(TARGET_TIF, 'w', **profile) as dst:
        dst.write(data, 1)
        
    print(f"🎉 转换完成！文件已保存为: {TARGET_TIF}")
    print("👉 现在你可以重新运行画图代码了。")

if __name__ == "__main__":
    main()