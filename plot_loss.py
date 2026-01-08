import matplotlib.pyplot as plt
import numpy as np

# ==========================================
# 👇 1. 请把你黑色窗口里的 5 个 Loss 数字填在这里
# ==========================================
losses = [0.1343, 0.0565, 0.0412, 0.0350, 0.0321]  # 这里填你的真实数据
epochs = [1, 2, 3, 4, 5]

# ==========================================
# 🎨 2. 开始画图 (科研风格)
# ==========================================

# 设置风格：让图表看起来像发表在论文上的样子
plt.style.use('seaborn-v0_8-whitegrid') 
plt.figure(figsize=(8, 5), dpi=300) # 300 dpi 保证 PPT 里放大也不糊

# 画线：红色实线，带圆点标记
plt.plot(epochs, losses, marker='o', linestyle='-', color='#d62728', linewidth=2.5, markersize=8, label='Dice Loss')

# 填充颜色：让下降趋势更明显
plt.fill_between(epochs, losses, color='#d62728', alpha=0.1)

# 坐标轴标签
plt.title('Rapid Convergence during Fine-Tuning', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('Training Epochs', fontsize=12)
plt.ylabel('Dice Loss (Lower is Better)', fontsize=12)

# 设置坐标轴刻度
plt.xticks(epochs) # 强制显示 1, 2, 3, 4, 5
plt.ylim(0, max(losses) + 0.05) # 让 Y 轴从 0 开始，更有对比感

# 添加每个点的数值标签 (直接标在点上面，不用看坐标轴)
for x, y in zip(epochs, losses):
    plt.text(x, y + 0.005, f'{y:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 添加网格线
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(frameon=True)

# 保存图片
plt.tight_layout()
plt.savefig('training_curve.png')
print("✅ Chart saved as 'training_curve.png'. Use this in your PPT!")