import os
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Circle, Ellipse

# ================= 配置绘图字体以支持中文 =================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False

# 创建保存结果的文件夹
SAVE_DIR = "draw_results"
os.makedirs(SAVE_DIR, exist_ok=True)

# ================= 1. 数据硬编码区 =================
# 【基础态势数据 (倍率 1.00)】 用于绘制第一张圆图
# 单机制导
single_mean_az, single_mean_el = -0.163, 0.053
single_std_az, single_std_el = 0.586, 0.593

# 协同制导
coop_mean_az, coop_mean_el = -0.272, 0.049
coop_std_az, coop_std_el = 1.109, 1.115

# 理论截获视场
fov_radius = 3.0

# 【灵敏度实验 1：初始对准位置标准差 σ(m)】
exp1_x = np.array([20.0, 24.0, 28.0, 32.0, 36.0, 40.0, 44.0, 48.0, 52.0, 56.0, 60.0])
# 协同
exp1_coop_prob = np.array([96.94, 96.82, 96.78, 96.64, 95.86, 95.26, 94.94, 94.32, 92.70, 92.02, 91.74])
exp1_coop_az_std = np.array([1.133, 1.152, 1.150, 1.172, 1.211, 1.234, 1.262, 1.257, 1.305, 1.341, 1.358])
exp1_coop_el_std = np.array([1.137, 1.129, 1.159, 1.187, 1.211, 1.218, 1.255, 1.273, 1.339, 1.347, 1.366])
exp1_coop_var = np.sqrt((exp1_coop_az_std ** 2 + exp1_coop_el_std ** 2) / 2.0)
# 单机
exp1_single_prob = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0])
exp1_single_az_std = np.array([0.584, 0.579, 0.585, 0.590, 0.599, 0.583, 0.595, 0.588, 0.594, 0.604, 0.598])
exp1_single_el_std = np.array([0.593, 0.587, 0.593, 0.587, 0.588, 0.594, 0.594, 0.587, 0.597, 0.595, 0.592])
exp1_single_var = np.sqrt((exp1_single_az_std ** 2 + exp1_single_el_std ** 2) / 2.0)

# 【灵敏度实验 2：制导机雷达测角误差 σ_az(°)】
exp2_x = np.array([0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22, 0.24, 0.26, 0.28, 0.30])
# 协同
exp2_coop_prob = np.array([97.94, 97.08, 96.46, 95.78, 95.02, 94.44, 93.24, 92.58, 90.82, 89.48, 88.00])
exp2_coop_az_std = np.array([1.100, 1.144, 1.182, 1.187, 1.220, 1.251, 1.280, 1.314, 1.350, 1.390, 1.441])
exp2_coop_el_std = np.array([1.098, 1.148, 1.169, 1.227, 1.259, 1.290, 1.320, 1.376, 1.431, 1.458, 1.485])
exp2_coop_var = np.sqrt((exp2_coop_az_std ** 2 + exp2_coop_el_std ** 2) / 2.0)
# 单机
exp2_single_prob = np.array([100.0, 100.0, 100.0, 99.88, 99.72, 99.36, 98.66, 97.76, 96.02, 94.26, 91.80])
exp2_single_az_std = np.array([0.581, 0.653, 0.725, 0.810, 0.875, 0.957, 1.040, 1.125, 1.207, 1.285, 1.377])
exp2_single_el_std = np.array([0.592, 0.642, 0.733, 0.812, 0.886, 0.951, 1.045, 1.129, 1.217, 1.282, 1.359])
exp2_single_var = np.sqrt((exp2_single_az_std ** 2 + exp2_single_el_std ** 2) / 2.0)


# ================= 2. 绘制导引头指向角度偏差图 =================
def plot_deviation_circles():
    fig, ax = plt.subplots(figsize=(7, 7), dpi=1200)

    # 理论截获圆（视场边界）保持不变
    circle_fov = Circle((0, 0), fov_radius, color='green', fill=False, linestyle='-', linewidth=2.0,
                        label="导引头理论截获范围", zorder=2)
    ax.add_artist(circle_fov)
    ax.scatter([0], [0], color='green', s=80, marker='*', label="理论截获中心", zorder=5)

    # ----- 单机制导误差椭圆 -----
    # 半轴长度 = 3 * std_az , 3 * std_el
    single_width  = 2 * 3 * single_std_az   # 方位角误差方向宽度
    single_height = 2 * 3 * single_std_el   # 俯仰角误差方向高度
    ellipse_single = Ellipse((single_mean_az, single_mean_el),
                             width=single_width, height=single_height,
                             angle=0,               # 旋转角
                             color='blue', fill=False, linestyle='--',
                             linewidth=2.0, label="单机制导 3σ 范围", zorder=3)
    ax.add_artist(ellipse_single)
    ax.scatter([single_mean_az], [single_mean_el], color='blue', marker='^', s=50,
               label="单机制导模式误差中心", zorder=5)

    # ----- 协同制导误差椭圆 -----
    coop_width  = 2 * 3 * coop_std_az
    coop_height = 2 * 3 * coop_std_el
    ellipse_coop = Ellipse((coop_mean_az, coop_mean_el),
                           width=coop_width, height=coop_height,
                           angle=0,
                           color='orange', fill=False, linestyle='-.',
                           linewidth=2.0, label="协同制导 3σ 范围", zorder=4)
    ax.add_artist(ellipse_coop)
    ax.scatter([coop_mean_az], [coop_mean_el], color='orange', marker='o', s=50,
               label="协同制导模式误差中心", zorder=5)

    # 坐标轴范围自适应
    limit = max(fov_radius,
                abs(coop_mean_az) + 3*coop_std_az,
                abs(coop_mean_el) + 3*coop_std_el,
                abs(single_mean_az) + 3*single_std_az,
                abs(single_mean_el) + 3*single_std_el) * 1.1
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel("视线方位角误差 ΔAz(°)")
    ax.set_ylabel("视线俯仰角误差 ΔEl(°)")
    ax.set_title("导引头指向角度偏差范围图")
    ax.grid(True, linestyle=':', alpha=0.7)
    ax.legend(loc='upper right', framealpha=0.9, fontsize='small', markerscale=0.8)

    plt.savefig(os.path.join(SAVE_DIR, '导引头指向角度偏差椭圆图.png'), bbox_inches='tight')
    plt.close()


# ================= 3. 整理并导出 Excel 数据表 =================
def export_to_excel():
    # 构造实验1数据框
    df_exp1 = pd.DataFrame({
        '初始对准位置标准差 σ(m)': exp1_x,
        '协同_截获概率(%)': exp1_coop_prob,
        '协同_合成角度方差(deg²)': exp1_coop_var,
        '单机_截获概率(%)': exp1_single_prob,
        '单机_合成角度方差(deg²)': exp1_single_var
    })

    # 构造实验2数据框
    df_exp2 = pd.DataFrame({
        '制导机雷达测角误差 σ_az(°)': exp2_x,
        '协同_截获概率(%)': exp2_coop_prob,
        '协同_合成角度方差(deg²)': exp2_coop_var,
        '单机_截获概率(%)': exp2_single_prob,
        '单机_合成角度方差(deg²)': exp2_single_var
    })

    excel_path = os.path.join(SAVE_DIR, 'sensitivity_results.xlsx')
    with pd.ExcelWriter(excel_path) as writer:
        df_exp1.to_excel(writer, sheet_name='实验1_初始惯导位置误差', index=False)
        df_exp2.to_excel(writer, sheet_name='实验2_雷达测角误差', index=False)
    print(f"数据表已成功保存至：{excel_path}")


# ================= 4. 辅助函数：绘制拟合曲线 =================
def plot_fitted_curve(ax, x, y, color, label, marker, linestyle='-', is_prob=False):
    """进行二阶多项式拟合绘制平滑曲线，并绘制原数据散点，支持自定义线型"""
    # 绘制离散数据点
    ax.scatter(x, y, color=color, marker=marker, s=50, zorder=3)

    # 多项式平滑拟合
    poly_coefs = np.polyfit(x, y, 3)
    poly_func = np.poly1d(poly_coefs)

    x_smooth = np.linspace(x.min(), x.max(), 100)
    y_smooth = poly_func(x_smooth)

    # 若为概率图，进行防溢出裁剪
    if is_prob:
        y_smooth = np.clip(y_smooth, a_min=0, a_max=100)

    # 绘制平滑拟合线 (应用指定的linestyle)
    ax.plot(x_smooth, y_smooth, color=color, linestyle=linestyle, linewidth=1.5, label=label, zorder=2)


# ================= 5. 绘制灵敏度分析趋势图 =================
def plot_sensitivity_trends():
    # ---- 实验1: 方差变化趋势图 ----
    fig1, ax1 = plt.subplots(figsize=(8, 3), dpi=1200)
    # 协同使用实线，单机使用虚线
    plot_fitted_curve(ax1, exp1_x, exp1_coop_var, '#D35400', '协同制导', 'o', linestyle='-')
    plot_fitted_curve(ax1, exp1_x, exp1_single_var, '#2980B9', '单机制导', '^', linestyle='--')
    ax1.set_xlabel("机载惯导初始对准位置标准差(m)")
    ax1.set_ylabel("合成角度标准差 (°)")
    ax1.set_title("合成角度标准差随机载惯导初始对准位置误差变化趋势")
    ax1.grid(True, linestyle=':', alpha=0.4)
    ax1.legend()
    fig1.savefig(os.path.join(SAVE_DIR, '实验1_方差变化趋势.png'), bbox_inches='tight')
    plt.close(fig1)

    # ---- 实验1: 截获概率趋势图 ----
    fig2, ax2 = plt.subplots(figsize=(8, 3), dpi=1200)
    plot_fitted_curve(ax2, exp1_x, exp1_coop_prob, '#27AE60', '协同制导', 'o', linestyle='-', is_prob=True)
    plot_fitted_curve(ax2, exp1_x, exp1_single_prob, '#8E44AD', '单机制导', '^', linestyle='--', is_prob=True)
    ax2.set_xlabel("机载惯导初始对准位置标准差(m)")
    ax2.set_ylabel("截获概率 (%)")
    ax2.set_title("截获概率随机载惯导初始对准位置误差变化趋势")
    ax2.grid(True, linestyle=':', alpha=0.4)
    ax2.legend()
    fig2.savefig(os.path.join(SAVE_DIR, '实验1_截获概率趋势.png'), bbox_inches='tight')
    plt.close(fig2)

    # ---- 实验2: 方差变化趋势图 ----
    fig3, ax3 = plt.subplots(figsize=(8, 3), dpi=1200)
    plot_fitted_curve(ax3, exp2_x, exp2_coop_var, '#D35400', '协同制导', 'o', linestyle='-')
    plot_fitted_curve(ax3, exp2_x, exp2_single_var, '#2980B9', '单机制导', '^', linestyle='--')
    ax3.set_xlabel("雷达测角误差 σ_az (°)")
    ax3.set_ylabel("合成角度标准差 (°)")
    ax3.set_title("合成角度标准差随雷达测角误差变化趋势")
    ax3.grid(True, linestyle=':', alpha=0.4)
    ax3.legend()
    fig3.savefig(os.path.join(SAVE_DIR, '实验2_方差变化趋势.png'), bbox_inches='tight')
    plt.close(fig3)

    # ---- 实验2: 截获概率趋势图 ----
    fig4, ax4 = plt.subplots(figsize=(8, 3), dpi=1200)
    plot_fitted_curve(ax4, exp2_x, exp2_coop_prob, '#27AE60', '协同制导', 'o', linestyle='-', is_prob=True)
    plot_fitted_curve(ax4, exp2_x, exp2_single_prob, '#8E44AD', '单机制导', '^', linestyle='--', is_prob=True)
    ax4.set_xlabel("雷达测角误差 σ_az (°)")
    ax4.set_ylabel("截获概率 (%)")
    ax4.set_title("截获概率随雷达测角误差变化趋势")
    ax4.grid(True, linestyle=':', alpha=0.4)
    ax4.legend()
    fig4.savefig(os.path.join(SAVE_DIR, '实验2_截获概率趋势.png'), bbox_inches='tight')
    plt.close(fig4)


# ================= 执行绘图与导出 =================
if __name__ == "__main__":
    print("开始生成图表及数据表...")
    plot_deviation_circles()
    # export_to_excel()
    plot_sensitivity_trends()
    print("所有生成操作已完成，请检查 /draw_results 文件夹。")