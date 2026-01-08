import rasterio

# 换成你生成的那个 tif 文件名
tiff_path = "full_stack_2band.tif" 

with rasterio.open(tiff_path) as src:
    print("波段总数:", src.count)
    print("波段名称列表 (Descriptions):")
    for i, name in enumerate(src.descriptions, start=1):
        print(f"  Band {i}: {name}")