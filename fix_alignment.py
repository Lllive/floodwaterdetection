import rasterio
import rasterio.warp
from rasterio.enums import Resampling
import numpy as np
import os

# ================== 配置 ==================
ALIGNED_PRE_VV   = "aligned_pre.tif"
ALIGNED_POST_VV  = "aligned_post.tif"
PRE_DATA_DIR     = "processed_pre.data"
POST_DATA_DIR    = "processed_post.data"

OUTPUT_PRE_VH    = "aligned_pre_vh.tif"
OUTPUT_POST_VH   = "aligned_post_vh.tif"
# ==========================================

def reproject_vh_to_match_vv(vv_tif_path, raw_data_dir, output_vh_path):
    print(f"🔧 正在处理: {vv_tif_path} 对应的 VH 波段...")
    
    # 1. 找到源文件 (Raw VH)
    vh_img_path = os.path.join(raw_data_dir, "Sigma0_VH.img")
    if not os.path.exists(vh_img_path):
        print(f"❌ 错误：找不到 {vh_img_path}")
        return None

    # 2. 读取目标 (VV) 的地理信息作为模板
    with rasterio.open(vv_tif_path) as dst_template:
        dst_crs = dst_template.crs
        dst_transform = dst_template.transform
        dst_width = dst_template.width
        dst_height = dst_template.height
        dst_profile = dst_template.profile.copy()

    # 3. 读取源 (VH) 并进行重投影
    # rasterio 可以直接读取 .img 这里需要一点技巧确保它读到正确的 CRS
    # 通常 Sigma0_VV.img 同目录下的 .hdr 文件会被自动读取
    
    with rasterio.open(vh_img_path) as src:
        # 准备输出数组
        destination = np.zeros((dst_height, dst_width), dtype=np.float32)
        
        print(f"   🚀 正在重投影 (Warping)... \n   源: {src.crs} \n   目标: {dst_crs}")
        
        rasterio.warp.reproject(
            source=rasterio.band(src, 1),
            destination=destination,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.bilinear
        )
        
        # 4. 保存为 TIF
        dst_profile.update({
            'count': 1,
            'dtype': rasterio.float32,
            'nodata': 0
        })
        
        with rasterio.open(output_vh_path, 'w', **dst_profile) as dst:
            dst.write(destination, 1)
            
    print(f"✅ 已生成对齐后的 VH 文件: {output_vh_path}")
    return output_vh_path

if __name__ == "__main__":
    # 执行对齐
    if os.path.exists(ALIGNED_PRE_VV) and os.path.exists(PRE_DATA_DIR):
        reproject_vh_to_match_vv(ALIGNED_PRE_VV, PRE_DATA_DIR, OUTPUT_PRE_VH)
        
    if os.path.exists(ALIGNED_POST_VV) and os.path.exists(POST_DATA_DIR):
        reproject_vh_to_match_vv(ALIGNED_POST_VV, POST_DATA_DIR, OUTPUT_POST_VH)
        
    print("🎉 对齐修复完成！现在请重新运行分析脚本。")