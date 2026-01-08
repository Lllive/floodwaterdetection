import matplotlib.pyplot as plt
import matplotlib.patches as patches

def draw_neural_network_diagram():
    fig, ax = plt.subplots(figsize=(14, 6), dpi=150)
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis('off') # 关掉坐标轴
    
    # 定义绘图辅助函数
    def draw_box(x, y, width, height, color, text, subtext=""):
        rect = patches.FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.1", 
                                      linewidth=2, edgecolor=color, facecolor='white')
        ax.add_patch(rect)
        ax.text(x + width/2, y + height/2 + 0.3, text, ha='center', va='center', fontsize=12, fontweight='bold', color='#333')
        ax.text(x + width/2, y + height/2 - 0.3, subtext, ha='center', va='center', fontsize=9, color='#666')
        return rect

    def draw_arrow(x1, y1, x2, y2, color='#555'):
        ax.arrow(x1, y1, x2-x1-0.2, y2-y1, head_width=0.15, head_length=0.2, fc=color, ec=color, linewidth=1.5)

    # --- 1. 输入层 ---
    draw_box(0.5, 2.0, 2.0, 2.0, '#2980b9', "Input SAR", "(VV / VH Bands)")
    
    # --- 2. 物理引导层 (Teacher) ---
    draw_box(3.5, 3.5, 2.5, 1.5, '#e67e22', "Physics Guidance", "Adaptive Thresholding\n(Otsu Method)")
    draw_arrow(2.6, 3.0, 3.5, 4.25) # Input -> Physics
    
    # --- 3. 伪标签 (Weak Label) ---
    draw_box(6.5, 3.5, 2.0, 1.5, '#95a5a6', "Weak Label", "Coarse Mask\n(Noisy)")
    draw_arrow(6.0, 4.25, 6.5, 4.25) # Physics -> Label
    
    # --- 4. AI 模型层 (Student: U-Net) ---
    # 画一个漏斗形状代表 U-Net
    unet_x = 4.5
    unet_y = 1.0
    # Encoder (下采样)
    polygon = patches.Polygon([[3.5, 2.5], [4.5, 1.0], [5.5, 2.5]], closed=True, fill=True, color='#27ae60', alpha=0.2)
    # ax.add_patch(polygon) # 简化，画个漂亮的盒子代替
    draw_box(3.5, 0.5, 4.0, 2.0, '#27ae60', "Deep U-Net Model", "Encoder-Decoder\nLearn Context & Denoise")
    
    draw_arrow(2.6, 2.5, 3.5, 1.5) # Input -> U-Net
    
    # --- 5. Loss 计算 (Supervision) ---
    ax.text(7.5, 2.5, "Loss Calculation", ha='center', fontsize=10, color='#c0392b', fontweight='bold')
    ax.plot([7.5, 7.5], [3.5, 1.5], '--', color='#c0392b', linewidth=1.5) # 连接 Label 和 U-Net 输出
    # 这里的箭头意思是用 Weak Label 来监督 U-Net
    
    # --- 6. 最终输出 ---
    draw_box(9.0, 1.0, 2.0, 1.5, '#8e44ad', "Final Output", "Clean Probability Map\n(Refined Boundary)")
    draw_arrow(7.5, 1.5, 9.0, 1.75) # U-Net -> Output

    # --- 标题 ---
    ax.text(7, 5.5, "Workflow: Physics-Guided Weakly Supervised Learning", ha='center', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig("ppt_model_architecture.png")
    print("✅ 模型架构图已生成: ppt_model_architecture.png")

if __name__ == "__main__":
    draw_neural_network_diagram()