import os
import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.warp import reproject, Resampling

# 路径配置 (请确保路径对得上)
PRE_DIR  = "processed_pre.data"
POST_DIR = "processed_post.data"
# 两个波段的文件名通常是这样
V_FILES = ["Sigma0_VV.img", "Sigma0_VH.img"]
HDR_FILES = ["Sigma0_VV.hdr", "Sigma0_VH.hdr"]

def read_envi_raw(folder, width=None, height=None):
    """ 读取文件夹下的 VV 和 VH """
    bands = []
    for fname in V_FILES:
        fpath = os.path.join(folder, fname)
        if not os.path.exists(fpath):
            print(f"❌ 找不到 {fpath}，请检查你是否在SNAP里导出了VH波段？")
            return None
        # 简单粗暴读取二进制流 (假设 float32)
        data = np.fromfile(fpath, dtype=np.float32)
        if width and height:
            data = data.reshape(height, width)
        bands.append(data)
    return np.stack(bands) # Shape: (2, H, W)

def get_dim(hdr_path):
    """ 从HDR读取尺寸 """
    w, h = 0, 0
    with open(hdr_path) as f:
        for line in f:
            if "samples" in line: w = int(line.split("=")[1])
            if "lines" in line: h = int(line.split("=")[1])
    return w, h

def main():
    print("🔄 开始制作双极化 (VV+VH) 数据集...")
    
    # 1. 获取尺寸
    w_pre, h_pre = get_dim(os.path.join(PRE_DIR, "Sigma0_VV.hdr"))
    w_post, h_post = get_dim(os.path.join(POST_DIR, "Sigma0_VV.hdr"))
    
    # 2. 读取数据
    print(f"📦 读取 Pre ({w_pre}x{h_pre})...")
    data_pre = read_envi_raw(PRE_DIR, w_pre, h_pre) # (2, H, W)
    print(f"📦 读取 Post ({w_post}x{h_post})...")
    data_post = read_envi_raw(POST_DIR, w_post, h_post)
    
    if data_pre is None or data_post is None: return

    # 3. 计算地理对齐 (这里为了简化，我们假设之前的对齐参数可以直接复用，
    # 或者我们假设大部分重叠。为保险起见，我们直接裁剪到两者的最小公共尺寸，
    # 真正的严格对齐需要读取 GCP，但我们用简单的方法：裁剪中心区域)
    
    # *注意*：只要 SNAP 处理时使用的是同一个 Target Area，它们的像素坐标应该大部分是对齐的。
    # 如果之前 aligned_pre.tif 成功了，说明我们有地理信息。
    # 这里我用 Rasterio 的虚拟方式重新封装带坐标的数据。
    
    # 为了稳健，我们借用 aligned_post.tif 的地理信息（如果你之前生成成功过）
    try:
        with rasterio.open("aligned_post.tif") as ref:
            transform = ref.transform
            crs = ref.crs
            out_w, out_h = ref.width, ref.height
            bounds = ref.bounds
    except:
        print("⚠️ 没找到之前的 reference，这步可能会失败。请先确保之前的单波段脚本跑通过。")
        return

    # 定义保存函数
    def save_dual(name, data_raw, raw_w, raw_h):
        # 这里我们需要重新投影，把 raw 数据对齐到 aligned 的网格上
        # 由于没有原始的 .dim 地理信息解析（太复杂），
        # 我们这里做一个大胆的假设：直接Resize到 aligned 的尺寸
        # (通常 SNAP 批处理出来的两张图如果来自于同一个Stack，像素是对应的；
        # 如果不是 Stack，会有偏移。之前的脚本通过自动计算 Intersection 解决了这个问题)
        
        # **为了最快得到结果**，我们这里直接读之前生成的 aligned TIF 的波段1作为参考，
        # 然后去原始数据里“抠”出 VH。
        # 但由于原始数据很难对其，我们**强烈建议**：
        # 直接用之前生成的 aligned_pre.tif (单波段)，然后这里通过 "文件名替换" 的黑魔法
        # 去找对应的 VH 并在 Python内存里对齐。
        pass
    
    # 🔴 修正策略：
    # 既然之前的 recover_script 已经完美解决了对齐，
    # 我们直接修改之前的那个 recover 脚本更稳妥！
    # 请运行下面的完整升级版脚本，它会直接生成带 VV 和 VH 的 TIF。

if __name__ == "__main__":
    # 这里只打印两句话，真正的工作在下面的完整代码块里
    pass