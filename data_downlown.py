import asf_search as asf
import time

# ============== 配置区域 ==============
username = 'miyeon222'  # 记得加引号
password = 'Liujingwei2#'  # 记得加引号

# 鄱阳湖 20200620 和 20200714 的【升轨】数据
product_list = [
    'S1A_IW_SLC__1SDV_20230712T101407_20230712T101434_049389_05F067_4D27-SLC',
    'S1A_IW_SLC__1SDV_20230805T101409_20230805T101436_049739_05FB20_5CDC-SLC'
]
# =====================================

print("正在登录 Earthdata...")
try:
    # 修改点：不需要传用户名密码了，它会自动去读取 ~/.netrc 文件
    session = asf.ASFSession()
    # 如果 session 本身不能自动触发登录，requests 库会在下载时自动读取 .netrc
    # 我们发一个轻量请求测试一下有没有通
    r = session.get('https://urs.earthdata.nasa.gov/profile')
    if r.status_code == 200:
        print("登录成功！(通过 .netrc)")
    else:
        print(f"登录状态检查返回: {r.status_code}，但尝试继续...")

except Exception as e:
    print(f"登录初始化警告: {e}")
    # 不要在这里 exit，让后面的下载步骤去尝试

print(f"正在搜索 {len(product_list)} 个文件信息...")
try:
    results = asf.product_search(product_list=product_list)
except Exception as e:
    print(f"搜索失败: {e}")
    exit()

if len(results) == 0:
    print("未找到文件，请检查数据名是否正确。")
    exit()

print(f"搜索完成，准备开始下载 {len(results)} 个文件...")
print("-" * 50)

# 2. 使用循环逐个下载（这样进度最清晰）
for index, product in enumerate(results):
    file_name = product.properties['sceneName']
    print(f"\n[{index + 1} / {len(results)}] 正在下载: {file_name}")
    print(f"文件大小: {product.properties['bytes'] / 1024 / 1024 / 1024:.2f} GB")
    
    start_time = time.time()
    try:
        # 下载单个文件，使用同一个 session
        product.download(path='.', session=session)
        
        duration = time.time() - start_time
        print(f"✅ 下载完成！耗时: {duration/60:.1f} 分钟")
        
    except Exception as e:
        print(f"❌ 下载出错: {e}")

print("-" * 50)
print("所有任务处理完毕。")