import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import threading
import time
import multiprocessing as mp
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from datetime import datetime
import os
from utils import ObjectState, Maneuver, DynamicManeuver
from plane import Plane
from missile import Missile
from sensors import INSErrorModel, RadarErrorModel
from scipy.stats import norm

# 设置绘图字体，防止中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def calc_total_angle_variance(plane_ins_params: dict,
                              missile_ins_params: dict,
                              D_guider_to_target: float,
                              sigma_radar_r: float,
                              sigma_radar_angle: float,
                              sigma_target_vel: float = 5.0,
                              dt_delay: float = 1.0,
                              t_plane_flight: float = 50.0,
                              t_missile_flight: float = 25.0,
                              sigma_align: float = 0.0,
                              v_target: float = 250.0,
                              target_acc_max: float = 6 * 9.81,
                              K_midcourse_pos: float = 0.05,
                              actual_v_m_avg: float = None,
                              actual_n_m_avg: float = 20.0,
                              seeker_activation_distance: float = Missile.seeker_activation_distance):
    """
    计算导弹导引头截获目标的视线总指向误差方差，并返回各项误差分量的细节。
    适用于编队协同制导体制下的中末交接班精度评估（考虑空间分布、制导站转移、数据链时延）。

    :param plane_ins_params: 载机(制导机/发射机)惯导误差参数字典，必须包含以下键：
        - init_pos_err: 初始对准位置标准差 (m)
        - init_vel_err: 初始对准速度标准差 (m/s)
        - init_angle_err_deg: 初始对准姿态标准差 (度)
        - bias_acc: 加速度计常值零偏 (m/s²)
        - noise_acc: 加速度计噪声 (m/s²)      # 本函数暂未使用
        - scale_acc: 加速度计标度因数误差 (无量纲，已从 ppm 转换)
        - bias_gyro_deg: 陀螺仪常值漂移 (度/s)
        - noise_gyro_deg: 陀螺仪噪声 (度/s)   # 本函数暂未使用
        - scale_gyro: 陀螺仪标度因数误差 (无量纲，已从 ppm 转换)
    :param missile_ins_params: 导弹惯导误差参数字典，键名与载机字典相同。
    :param D_guider_to_target: 制导机与目标交接班时刻的探测距离 (m)
    :param sigma_radar_r: 制导机雷达测距标准差 (m)
    :param sigma_radar_angle: 制导机雷达测角标准差 (rad)
    :param sigma_target_vel: 制导机雷达测速标准差 (m/s)
    :param dt_delay: 数据链通信及信息处理总时延 (s)
    :param t_plane_flight: 载机平台的总飞行时间 (s)
    :param t_missile_flight: 导弹中制导段飞行时间 (s)
    :param sigma_align: 导弹与发射机初始传递对准失准角 (rad)
    :param v_target: 目标预估速度 (m/s)
    :param target_acc_max: 目标最大法向机动加速度 (m/s²)
    :param K_midcourse_pos: 中制导数据链修正位置误差压制系数
    :param actual_n_m_avg: 导弹平均法向过载 (G)
    :param actual_v_m_avg: 导弹平均速度 (m/s)
    :param seeker_activation_distance: 导引头开机交接距离 (m)
    :return: 综合截获指向角度总方差 (rad²)
    """
    # 从字典中提取所需参数
    sigma_plane_pos_init = plane_ins_params['init_pos_err']
    sigma_plane_vel_init = plane_ins_params['init_vel_err']
    sigma_plane_att_init = np.deg2rad(plane_ins_params['init_angle_err_deg'])
    sigma_plane_acc_bias = plane_ins_params['bias_acc']

    sigma_msl_pos_init = missile_ins_params['init_pos_err']        # 导弹位置对准标准差 (m)
    sigma_msl_vel_init = missile_ins_params['init_vel_err']        # 导弹速度对准标准差 (m/s)
    sigma_msl_att_init = np.deg2rad(missile_ins_params['init_angle_err_deg'])  # 导弹姿态对准标准差 (rad)
    sigma_msl_acc_bias = missile_ins_params['bias_acc']                      # 加速度计零偏 (m/s²)
    sigma_msl_gyro_bias = np.deg2rad(missile_ins_params['bias_gyro_deg'])    # 陀螺漂移 (rad/s)
    sigma_msl_scale_acc = missile_ins_params['scale_acc']                    # 加速度计标度因数 (无量纲)
    sigma_msl_scale_gyro = missile_ins_params['scale_gyro']                  # 陀螺标度因数 (无量纲)

    g = 9.81

    # ====================================================================
    # 1. 目标位置指示误差 (Variance,方差)
    # ====================================================================
    # (1) 制导机雷达测量误差引起的目标空间散布
    # 公式来源：[复合制导导引头开机截获概率估算] 式(22)
    # 考虑雷达测角与雷达测距
    var_radar = ((D_guider_to_target * sigma_radar_angle) ** 2 + sigma_radar_r ** 2) * 0.5 / (seeker_activation_distance ** 2)

    # (2) 目标机动产生的误差
    # 理论来源: [双机协作发射与制导中程空空导弹技术研究] 式(10)
    # 说明: 考虑过载为n的圆周机动，数据链延时 Δt 内，目标以最大法向过载 target_acc_max 机动造成的实际位置与线性外推位置的偏差。
    maneuver_displacement = ((v_target ** 2 / target_acc_max) * (1 - np.cos(target_acc_max * dt_delay / v_target)))
    var_target_maneuver = maneuver_displacement ** 2 / (seeker_activation_distance ** 2)

    # (3) 协同制导平台定位误差引起的空间散布
    # 理论来源: [付昭旺等, 2012] 式(11) X'de = f(λz+δλz, ...)，SF(接班载机)的定位误差直接平移至目标空间坐标；
    # TODO：sigma_platform_pos的误差应该是制导机INS的误差，目前计算项不全
    # 包含：初始位置误差 + 初始速度发散 + 加计偏置二次积分 + 初始失准角投影产生的位移
    sigma_platform_pos = np.sqrt(
        sigma_plane_pos_init ** 2 +
        (sigma_plane_vel_init * t_plane_flight) ** 2 +
        (0.5 * sigma_plane_acc_bias * t_plane_flight ** 2) ** 2 +
        (0.5 * g * sigma_plane_att_init * t_plane_flight ** 2) ** 2  # 载机姿态不准导致的导航坐标系漂移
    )
    var_guider = sigma_platform_pos ** 2 / (seeker_activation_distance ** 2)

    # 空间误差除以弹目距离 R 即为角度误差，假设各项独立，方差相加
    var_target_angle = var_radar + var_guider + var_target_maneuver

    # ====================================================================
    # 2. 导弹姿态测量误差造成的指向误差方差 σ_a^2 (Missile Attitude)
    # 理论来源: 姿态误差直接导致导引头机械基准面与真实导航系的夹角误差。
    # ====================================================================
    # (1) 传递对准失准角误差
    # 理论来源: [李峰等, 2010] 式(10) Φ_b = Cb_n * Φ_n0，纯失准角直接代入；
    #          [付昭旺等, 2012] 式(15) 传递对准失准角 δω。
    var_align_att = sigma_align ** 2

    # (2) 陀螺常值漂移随时间累积误差
    # 理论来源: [李峰等, 2010] 式(27) Φ_b = ε_G * t_f；
    #          [杨擎宇等, 2025] 式(9) θ_top = w_top * t。
    var_gyro_bias_att = (sigma_msl_gyro_bias * t_missile_flight) ** 2

    # (3) 陀螺标度因数(一次项)误差
    # 理论来源: [张大元等, 2014] 式(20) σ_m32 = σ_kd * 180° + ... (与全弹道转弯角度积分有关)
    L_m = Plane.DEFAULT_LAUNCH_RANGE - seeker_activation_distance  # 预设中制导航程
    avg_speed = actual_v_m_avg if actual_v_m_avg is not None else L_m / t_missile_flight
    avg_nz = actual_n_m_avg if actual_n_m_avg is not None else 20.0
    # 公式: theta = (n * g / v) * t
    theta_sum = (avg_nz * g / avg_speed) * t_missile_flight if avg_speed > 0 else 0.0
    var_gyro_scale_att = (sigma_msl_scale_gyro * theta_sum) ** 2

    # 导弹总姿态角度误差方差 (假设各项独立，方差相加)
    var_missile_att_angle = var_align_att + var_gyro_bias_att + var_gyro_scale_att + sigma_msl_att_init ** 2

    # ====================================================================
    # 3. 导弹位置测量误差造成的指向误差方差 σ_m^2 (Missile Position)
    # 理论来源: 惯导器件误差经过二次积分导致导弹偏离预定走廊，再除以弹目距离转化为视线角误差。
    # ====================================================================
    # (1) 惯导位置与速度初始误差的外推
    var_pos_init = sigma_msl_pos_init ** 2 + (sigma_msl_vel_init * t_missile_flight) ** 2

    # (2) 初始失准角投影到射程方向引起的位置漂移
    # 理论来源: [李峰等, 2010] 式(15) δM_b = Φ_n × R_amn (失准角叉乘飞行距离)
    var_pos_align = (sigma_align * L_m) ** 2

    # (3) 加速度计常值偏置二次积分引起的位置漂移
    # 理论来源: [李峰等, 2010] 式(22) δM_a = 0.5 * ∇_a * t_f^2
    var_pos_acc_bias = (0.5 * sigma_msl_acc_bias * (t_missile_flight ** 2)) ** 2

    # (4) 陀螺常值漂移引起的位置漂移 (角速度一次积分变角度，二次积分变位置)
    # 理论来源: [李峰等, 2010] 式(30) δM_n = (1/3) * ε_G * R_mn * t_f (文献证明在直线弹道下等效为1/3定律)
    var_pos_gyro_bias = ((1.0 / 3.0) * sigma_msl_gyro_bias * L_m * t_missile_flight) ** 2

    # (5) 加速度计标度因数误差引起的位置漂移
    # 理论来源: [张大元等, 2014] 式(18) σ_ak * a * t_f^2 / R_m。分解为沿重力方向和沿推力方向。
    var_pos_acc_scale_dist = (sigma_msl_scale_acc * L_m) ** 2  # 沿程纵向误差
    var_pos_acc_scale_g = (0.5 * (sigma_msl_scale_acc * g) * (t_missile_flight ** 2)) ** 2  # 重力补偿误差

    # (6) 无线电指令制导修正的闭环衰减
    # 理论来源: [谢希权等, 2001] 中制导机制指出“指令校正的作用是消除制导误差”；
    #          在实际工程中，纯惯导散布极大会被制导律抑制，引入残余系数 K_midcourse_pos (通常在 5%~10% 左右)。
    raw_missile_spatial_std = np.sqrt(
        var_pos_init + var_pos_align + var_pos_acc_bias + var_pos_gyro_bias +
        var_pos_acc_scale_dist + var_pos_acc_scale_g
    )
    attenuated_spatial_std = raw_missile_spatial_std * K_midcourse_pos

    total_missile_spatial_var = attenuated_spatial_std ** 2

    # 转化为相对于目标的视线角度方差
    var_missile_pos_angle = total_missile_spatial_var / (seeker_activation_distance ** 2)

    # ====================================================================
    # 4. 误差总成与蒙特卡洛/方差分析法对应
    # 理论来源: [李峰等, 2010] 式(32)-(34) 方差分析法合成：σ_total^2 = σ_T^2 + σ_a^2 + σ_m^2
    #          [杨擎宇等, 2025] 式(17)-(18) 误差合成与概率模型
    # ====================================================================
    total_angle_var = var_target_angle + var_missile_att_angle + var_missile_pos_angle
    total_sigma_deg = np.rad2deg(np.sqrt(total_angle_var))

    # ====================================================================
    # 5. 打印评估报告 (贴合任务书的精度评估输出格式)
    # ====================================================================
    print("\n" + "=" * 65)
    print("      [编队协同空战杀伤链 - 中末交班精度分配详情 (1-Sigma)]      ")
    print("=" * 65)
    print(f"【1. 目标信息折算与协同平台误差 (Target-related)】")
    print(f"  - 协同雷达测角空间散布:     {np.sqrt(var_radar * (seeker_activation_distance ** 2)):8.2f} 米")
    print(f"  - 协同平台定位基准误差:     {sigma_platform_pos:8.2f} 米")
    print(f"  - 数据链时延目标机动逃逸:   {maneuver_displacement:8.2f} 米 (目标最大过载: {target_acc_max / g:.1f}g)")
    print(f"  >> 目标综合致偏角度误差:    {np.rad2deg(np.sqrt(var_target_angle)):8.3f} 度")

    print(f"\n【2. 导弹姿态测量及对准误差 (Missile Attitude)】")
    print(f"  - 传递对准失准角误差:       {np.rad2deg(sigma_align):8.3f} 度")
    print(f"  - 导弹惯导初始姿态精度:     {np.rad2deg(sigma_msl_att_init):8.3f} 度")
    print(f"  - 陀螺常值漂移累积误差:     {np.rad2deg(np.sqrt(var_gyro_bias_att)):8.3f} 度")
    print(f"  - 陀螺一次项(标度)误差:     {np.rad2deg(np.sqrt(var_gyro_scale_att)):8.3f} 度")
    print(f"  >> 姿态综合致偏角度误差:    {np.rad2deg(np.sqrt(var_missile_att_angle)):8.3f} 度")

    print(f"\n【3. 导弹位移累积与指令修正残差 (Missile Position)】")
    print(f"  - 预估中段平均速度:         {avg_speed:8.2f} m/s")
    print(f"  - 预估中段平均侧向过载:     {avg_nz:8.2f} G")
    print(f"  - 惯导位置/速度初始发散:    {np.sqrt(var_pos_init):8.2f} 米")
    print(f"  - 失准角投影位置漂移:       {np.sqrt(var_pos_align):8.2f} 米")
    print(f"  - 陀螺漂移交叉耦合位移:     {np.sqrt(var_pos_gyro_bias):8.2f} 米")
    print(f"  - 加计常值偏置位置位移:     {np.sqrt(var_pos_acc_bias):8.2f} 米")
    print(f"  - 加计一次项综合位移:       {np.sqrt(var_pos_acc_scale_dist + var_pos_acc_scale_g):8.2f} 米")
    print(f"  - 纯惯导(开环)空间总散布:   {raw_missile_spatial_std:8.2f} 米")
    print(f"  - 数据链指令修正后残余量:   {attenuated_spatial_std:8.2f} 米 (抑制系数 K={K_midcourse_pos})")
    print(f"  >> 位置综合致偏角度误差:    {np.rad2deg(np.sqrt(var_missile_pos_angle)):8.3f} 度")

    print("\n" + "-" * 65)
    print(f"【最终闭合精度评估结果】")
    print(f"  >>> 导引头开机视线总误差(1-Sigma): {total_sigma_deg:6.3f} 度")
    print("=" * 65 + "\n")

    return total_angle_var


def calc_acquisition_probability(total_angle_var:float, fov_angle:float = Missile.fov_max_deg):
    """
    使用瑞利分布计算角度截获概率
    :param total_angle_var: 步骤1中独立合成的总角度方差 (rad^2)
    :param fov_angle: 导引头半视场角/半波束宽度 FOV (rad)
    :return: 角度截获概率 P_acq (0.0 ~ 1.0)
    """
    if total_angle_var <= 1e-6:    # 如果方差为0，视为无误差，必定截获
        return 1.0

    # 根据瑞利分布公式计算角度截获概率: P = 1 - exp(- FOV^2 / (2 * sigma_total^2))
    p_acq = 1.0 - np.exp(- (fov_angle ** 2) / (2.0 * total_angle_var))
    return float(p_acq)


def calc_sigma(p_acq_target: float, fov_deg: float):
    """
    根据目标截获概率计算最大视线角误差标准差
    :param p_acq_target: 目标截获概率 (0.0 ~ 1.0)
    :param fov_deg: 导引头半视场角 (度)
    :return: 最大角度误差标准差 sigma_theta (度)
    """
    if p_acq_target >= 1.0 or p_acq_target <= 0:
        return 0.0
    fov_rad = np.deg2rad(fov_deg)
    # 瑞利分布反函数
    sigma_rad = np.sqrt((fov_rad ** 2) / (-2 * np.log(1 - p_acq_target)))
    return np.rad2deg(sigma_rad)

# 单次蒙特卡洛仿真
def run_single_simulation(args:tuple):
    """
    运行单次蒙特卡洛仿真任务。

    :param args: 包含参数和随机种子的元组。
    :return: 包含截获标志、位移误差(X,Y,Z)和有效飞行时间的元组。
    :rtype: tuple
    """
    p, seed = args
    if seed is not None:
        np.random.seed(int(seed))

    dt = p["【仿真控制参数】_步长 dt(s)"] # 仿真参数设置的积分步长
    current_dt = 1.0    # 杀伤链"FIND"阶段初始仿真步长

    # 传感器参数配置
    plane_ins_params = {
        "init_pos_err": p["【误差源C】载机惯导精度_初始对准位置标准差 σ(m)"],
        "init_vel_err": p["【误差源C】载机惯导精度_初始对准速度标准差 σ(m/s)"],
        "init_angle_err_deg": p["【误差源C】载机惯导精度_初始对准姿态标准差 σ(°)"],
        "bias_acc": p["【误差源C】载机惯导精度_加速度计零偏(m/s²)"],
        "noise_acc": p["【误差源C】载机惯导精度_加速度计噪声(m/s²)"],
        "scale_acc": p["【误差源C】载机惯导精度_加速度计标度因数误差(ppm)"] * 1e-6,
        "bias_gyro_deg": p["【误差源C】载机惯导精度_陀螺仪常值漂移(°/s)"],
        "noise_gyro_deg": p["【误差源C】载机惯导精度_陀螺仪噪声(°/s)"],
        "scale_gyro": p["【误差源C】载机惯导精度_陀螺仪标度因数误差(ppm)"] * 1e-6
    }
    missile_ins_params = {
        "init_pos_err": p["【误差源D】导弹惯导精度_初始对准位置标准差 σ(m)"],
        "init_vel_err": p["【误差源D】导弹惯导精度_初始对准速度标准差 σ(m/s)"],
        "init_angle_err_deg": p["【误差源D】导弹惯导精度_初始对准姿态标准差 σ(°)"],
        "bias_acc": p["【误差源D】导弹惯导精度_加速度计零偏(m/s²)"],
        "noise_acc": p["【误差源D】导弹惯导精度_加速度计噪声(m/s²)"],
        "scale_acc": p["【误差源D】导弹惯导精度_加速度计标度因数误差(ppm)"] * 1e-6,
        "bias_gyro_deg": p["【误差源D】导弹惯导精度_陀螺仪常值漂移(°/s)"],
        "noise_gyro_deg": p["【误差源D】导弹惯导精度_陀螺仪噪声(°/s)"],
        "scale_gyro": p["【误差源D】导弹惯导精度_陀螺仪标度因数误差(ppm)"] * 1e-6
    }
    radar_params = {
        "sigma_r": p["【误差源A/B】制导机雷达精度_测距误差 σ_r(m)"],
        "sigma_az_deg": p["【误差源A/B】制导机雷达精度_测角误差 σ_az(°)"],
        "sigma_el_deg": p["【误差源A/B】制导机雷达精度_测角误差 σ_az(°)"],
        "sigma_v_track": 5.0
    }
    coarse_radar_params = {"sigma_r": 200.0, "sigma_az_deg": 1.5, "sigma_el_deg": 1.5}

    # 仿真单位初始参数设置
    target = Plane(ObjectState(p["【初始态势参数】敌机(目标)_X(m)"], p["【初始态势参数】敌机(目标)_Y(m)"],
                               p["【初始态势参数】敌机(目标)_Z(m)"], p["【初始态势参数】敌机(目标)_V(m/s)"],
                               np.deg2rad(p["【初始态势参数】敌机(目标)_Theta(°)"]),
                               np.deg2rad(p["【初始态势参数】敌机(目标)_Phi(°)"])),
                   time_step=current_dt, role="TARGET")
    detector = Plane(ObjectState(p["【初始态势参数】预警机(探测)_X(m)"], p["【初始态势参数】预警机(探测)_Y(m)"],
                                 p["【初始态势参数】预警机(探测)_Z(m)"], p["【初始态势参数】预警机(探测)_V(m/s)"], 0,
                                 0),
                     time_step=current_dt, role="DETECTOR", datalink_delay=1.0, datalink_update=5.0)
    guider = Plane(ObjectState(p["【初始态势参数】无人机(制导)_X(m)"], p["【初始态势参数】无人机(制导)_Y(m)"],
                               p["【初始态势参数】无人机(制导)_Z(m)"], p["【初始态势参数】无人机(制导)_V(m/s)"], 0, 0),
                   time_step=current_dt, role="GUIDER", datalink_delay=p["【误差源F】数据链性能_通信时延 Delay(s)"])

    launcher = Plane(ObjectState(p["【初始态势参数】载机(发射)_X(m)"], p["【初始态势参数】载机(发射)_Y(m)"],
                                 p["【初始态势参数】载机(发射)_Z(m)"], p["【初始态势参数】载机(发射)_V(m/s)"], 0, 0),
                     time_step=current_dt, role="LAUNCHER")

    detector.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params),
                         radar_model=RadarErrorModel(**coarse_radar_params))
    guider.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params),
                       radar_model=RadarErrorModel(**radar_params))
    launcher.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params))

    missile = None
    t = 0.0 # 当前仿真时间
    t_engage = 0.0 # 交战时间
    MAX_GLOBAL_TIME = 150.0 # 最大仿真时间
    kill_chain_state = "FIND"   # 杀伤链初始状态
    t_flight = np.nan
    phase_offset = np.random.uniform(0, 10.0)

    acq_flag = False # 导弹对目标中末交接时刻截获标志
    dx, dy, dz = np.nan, np.nan, np.nan
    dist_guider_target = np.nan

    missile_v_list = []
    missile_n_list = []
    last_theta = None
    last_phi = None

    while t < MAX_GLOBAL_TIME:
        if kill_chain_state == "FIND":  # FIND阶段，所有单位执行预设机动，等待探测器发现目标并更新数据链信息
            detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            guider.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            launcher.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

            if detector.is_target_detected(target): # 判定探测机是否探测到目标
                detector.update_datalink(t, target) # 探测机更新数据链信息（包含探测到的目标状态和当前时间戳）
                kill_chain_state = "FIX"

        elif kill_chain_state == "FIX": # FIX阶段
            detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            launcher.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

            rough_pkg = detector.datalink.get_latest_delayed_info(t)
            if rough_pkg is not None:
                tgt_state = ObjectState(x=rough_pkg.target_state[0], y=rough_pkg.target_state[1], z=rough_pkg.target_state[2],
                                        v=0, theta=0,phi=0)
                guider.dynamic(DynamicManeuver.pure_pursuit(guider, tgt_state)) # 无人机对探测到的目标所在地执行纯追踪以完成定位

                if guider.try_capture_target(target, rough_pkg.target_state):
                    kill_chain_state = "TRACK"
                    guider.update_datalink(t, target) # 成功定位到目标，无人机更新数据链信息（包含捕获到的目标状态和当前时间戳）

                    # 更新仿真步长
                    current_dt = dt
                    target.time_step = current_dt
                    detector.time_step = current_dt
                    guider.time_step = current_dt
                    launcher.time_step = current_dt
                    if guider.ins_model: guider.ins_model.dt = current_dt
                    if launcher.ins_model: launcher.ins_model.dt = current_dt
                    if detector.ins_model: detector.ins_model.dt = current_dt
                else:
                    detector.update_datalink(t, target) # 没有定位到目标，预警机更新数据链信息（包含捕获到的目标状态和当前时间戳）
            else:
                guider.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

        elif kill_chain_state in ["TRACK", "TARGET"]:
            launcher.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            guider.dynamic(DynamicManeuver.pure_pursuit(guider, target))
            guider.update_datalink(t, target)

            # 判定是否发射导弹
            if launcher.is_missile_launch(current_time=t,
                                          datalink_package=guider.datalink.get_latest_delayed_info(t)):
                missile = Missile(
                    ObjectState(launcher.x, launcher.y, launcher.z, launcher.v, launcher.theta, launcher.phi),
                    time_step=current_dt)
                missile.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **missile_ins_params))
                missile.ins_model.apply_transfer_alignment(launcher.ins_model,
                                                           sigma_omega_deg=p["【误差源G】武器传递对准_失准角 σ_align(角分)"] / 60.0)
                kill_chain_state = "ENGAGE"
                t_engage = t
                current_target_phi = target.phi

        elif kill_chain_state in ["ENGAGE", "ASSESS"]:
            # launcher.dynamic(DynamicManeuver.turn_to_heading(launcher.phi, -np.pi))
            target.dynamic(Maneuver.UNIFORM_LEFT.value)
            # target.dynamic(DynamicManeuver.snake(t - t_engage + phase_offset, period=10.0))
            # target.dynamic(DynamicManeuver.turn_to_heading(target.phi, target.phi + np.pi / 2, 6))
            guider.dynamic(DynamicManeuver.pure_pursuit(guider, target))  # 制导机仍然执行纯追踪以保持对目标的跟踪
            guider.update_datalink(t, target)

            missile.update_guidance_info(true_target_obj=target, current_time=t,
                                         datalink_package=guider.datalink.get_latest_delayed_info(t))
            missile.dynamic()

            if missile.guidance_phase != "TERMINAL":
                missile_v_list.append(missile.v)
                if last_theta is not None and last_phi is not None:
                    d_theta = (missile.theta - last_theta) / current_dt
                    d_phi = (missile.phi - last_phi) / current_dt

                    if d_phi > np.pi: d_phi -= 2 * np.pi
                    if d_phi < -np.pi: d_phi += 2 * np.pi

                    omega = np.sqrt(d_theta**2 + (d_phi * np.cos(missile.theta))**2)
                    n_val = missile.v * omega / 9.81
                    missile_n_list.append(n_val)
                last_theta = missile.theta
                last_phi = missile.phi

            # 判定导弹是否成功截获目标
            if missile.guidance_phase == "TERMINAL" or missile.status in ["HIT", "MISS_FOV", "MISS_ENERGY",
                                                                          "CRASH"]:
                if missile.guidance_phase == "TERMINAL" or missile.status == "MISS_FOV":
                    if missile.last_capture_measured_target and missile.last_capture_true_target:
                        t_flight = missile.t_work_sum
                        dist_guider_target = np.linalg.norm(np.array([guider.x, guider.y, guider.z]) - np.array([target.x, target.y, target.z]))
                        m_pos = np.array([missile.x, missile.y, missile.z])
                        t_pos = np.array([target.x, target.y, target.z])
                        m_hat = np.array([missile.hat_state[0], missile.hat_state[1], missile.hat_state[2]])
                        t_est = np.array(missile.last_capture_measured_target[:3])

                        R_true = np.linalg.norm(t_pos - m_pos) # 弹目真实距离
                        vec_ant = t_est - m_hat # 视线向量，从导弹惯导位置指向测量目标位置
                        norm_ant = np.linalg.norm(vec_ant)
                        u_ant = vec_ant / norm_ant if norm_ant > 1e-6 else np.array([1, 0, 0])
                        look_pt = m_pos + u_ant * R_true # 从导弹真实位置出发，沿测量视线走真实斜距，得到预测目标点
                        err_ned = look_pt - t_pos  # 计算 NED 系下的总误差

                        # 计算视线坐标系 (LOS) 并进行投影
                        v_los = t_pos - m_pos
                        u_los = v_los / np.linalg.norm(v_los)
                        u_y = np.cross(u_los, np.array([0, 0, 1]))
                        if np.linalg.norm(u_y) < 1e-6:
                            u_y = np.array([0, 1, 0])
                        else:
                            u_y = u_y / np.linalg.norm(u_y)
                        u_z = np.cross(u_los, u_y)

                        # 误差投影
                        dx = np.dot(err_ned, u_los)  # 距离向误差
                        dy = np.dot(err_ned, u_y)    # 侧向误差 (LOS Y)
                        dz = np.dot(err_ned, u_z)    # 俯仰向误差 (LOS Z)

                    if missile.guidance_phase == "TERMINAL":
                        acq_flag = True
                break
        t += current_dt

    avg_v = np.mean(missile_v_list) if missile_v_list else 0.0
    avg_n = np.mean(missile_n_list) if missile_n_list else 0.0

    return acq_flag, dx, dy, dz, t_flight, avg_v, avg_n, dist_guider_target


# 2. GUI 主应用类
class PrecisionEvalApp:
    def __init__(self, root):
        """
        初始化应用程序GUI实例。

        :param root: Tkinter 根窗口对象。
        :type root: tkinter.Tk
        """
        self.root = root
        self.root.title("编队协同空战目标信息精度评估与验证系统")
        self.root.geometry("1000x800")
        self.is_running = False # 仿真运行状态标志
        self.is_paused = False  # 仿真暂停状态标志
        self.sim_thread = None  #  仿真线程对象
        self.mc_results = [] #  蒙特卡洛仿真结果列表，每个元素为 (acq_flag, dx, dy, dz, t_flight) 的元组
        self._build_ui() #  构建用户界面
        self._init_default_values() # 初始化默认仿真参数值
        self.start_time_mc = 0 #  蒙特卡洛仿真开始时间戳

    def _build_ui(self):
        """
        构建用户界面组件。
        """
        self.paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # ---- 左侧面板（参数输入区） ----
        left_outer_frame = ttk.Frame(self.paned)
        self.paned.add(left_outer_frame, weight=1)

        canvas = tk.Canvas(left_outer_frame)  # 创建滚动画布，解决输入参数过多时无法全部显示的问题
        scrollbar = ttk.Scrollbar(left_outer_frame, orient="vertical", command=canvas.yview)
        self.left_frame = ttk.Frame(canvas)

        self.left_frame.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.left_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self.entries = {}
        row = 0
        ui_groups = {
            "【初始态势参数】预警机(探测)": ["X(m)", "Y(m)", "Z(m)", "V(m/s)"],
            "【初始态势参数】无人机(制导)": ["X(m)", "Y(m)", "Z(m)", "V(m/s)"],
            "【初始态势参数】载机(发射)": ["X(m)", "Y(m)", "Z(m)", "V(m/s)"],
            "【初始态势参数】敌机(目标)": ["X(m)", "Y(m)", "Z(m)", "V(m/s)", "Theta(°)", "Phi(°)"],
            "【误差源A/B】制导机雷达精度": ["测距误差 σ_r(m)", "测角误差 σ_az(°)"],
            "【误差源C】载机惯导精度": ["初始对准位置标准差 σ(m)", "初始对准速度标准差 σ(m/s)", "初始对准姿态标准差 σ(°)", "加速度计零偏(m/s²)", "加速度计噪声(m/s²)",
                                      "加速度计标度因数误差(ppm)", "陀螺仪常值漂移(°/s)", "陀螺仪噪声(°/s)", "陀螺仪标度因数误差(ppm)"],
            "【误差源D】导弹惯导精度": ["初始对准位置标准差 σ(m)", "初始对准速度标准差 σ(m/s)", "初始对准姿态标准差 σ(°)", "加速度计零偏(m/s²)", "加速度计噪声(m/s²)",
                                      "加速度计标度因数误差(ppm)", "陀螺仪常值漂移(°/s)", "陀螺仪噪声(°/s)", "陀螺仪标度因数误差(ppm)"],
            "【误差源F】数据链性能": ["通信时延 Delay(s)"],
            "【误差源G】武器传递对准": ["失准角 σ_align(角分)"],
            "【仿真控制参数】": ["步长 dt(s)", "初始试射次数 N0", "最大仿真上限 N_max", "置信水平(%)", "容许相对误差"]
        }

        # 遍历分组，动态生成标签和输入框
        for group, fields in ui_groups.items():
            # 分组标题，蓝色加粗
            ttk.Label(self.left_frame, text=group, font=("微软雅黑", 10, "bold"), foreground="blue").grid(
                row=row, column=0, columnspan=2, sticky="w", padx=5, pady=(6, 1)
            )
            row += 1
            for field in fields:
                ttk.Label(self.left_frame, text=field).grid(row=row, column=0, sticky="w", padx=(15, 5), pady=1) # 字段名称标签，左对齐，左边留 15 像素缩进
                ent = ttk.Entry(self.left_frame, width=10)  # 对应的输入框，宽度 10 字符
                ent.grid(row=row, column=1, sticky="w", padx=2, pady=1)
                self.entries[f"{group}_{field}"] = ent # 保存输入框引用，键名由组名和字段名拼接
                row += 1

        # 控制按钮栏（开始、暂停、停止）
        control_frame = ttk.Frame(self.left_frame)
        control_frame.grid(row=row, column=0, columnspan=2, pady=15)
        self.btn_start = ttk.Button(control_frame, text="开始仿真", command=self.on_start)
        self.btn_start.pack(side=tk.LEFT, padx=5)
        self.btn_pause = ttk.Button(control_frame, text="暂停", command=self.on_pause, state=tk.DISABLED)
        self.btn_pause.pack(side=tk.LEFT, padx=5)
        self.btn_stop = ttk.Button(control_frame, text="停止", command=self.on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5)

        # 进度条及进度文本
        row += 1
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.left_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.grid(row=row, column=0, columnspan=2, sticky="ew", padx=10, pady=5)
        self.lbl_progress = ttk.Label(self.left_frame, text="准备就绪")
        self.lbl_progress.grid(row=row + 1, column=0, columnspan=2)

        # ---- 右侧面板（结果展示区） ----
        right_frame = ttk.Frame(self.paned)
        self.paned.add(right_frame, weight=4)

        # 右上：理论计算结果展示
        frame_theo = ttk.LabelFrame(right_frame, text="数学协方差解析结果 (理论界限)")
        frame_theo.pack(fill=tk.X, padx=5, pady=5)
        self.txt_theo = tk.Text(frame_theo, height=8, font=("Consolas", 10))
        self.txt_theo.pack(fill=tk.BOTH, padx=5, pady=5)

        # 右下：MC结果与3D图
        frame_mc = ttk.LabelFrame(right_frame, text="蒙特卡洛动态仿真结果")
        frame_mc.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        # 数值结果显示文本框
        self.txt_mc = tk.Text(frame_mc, height=8, font=("Consolas", 10))
        self.txt_mc.pack(fill=tk.X, padx=5, pady=5) # 横向填充，固定高度

        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=frame_mc)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.btn_save_plot = ttk.Button(frame_mc, text="保存二维散点图", command=self.on_save_plot, state=tk.DISABLED)
        self.btn_save_plot.pack(pady=5)

    def _init_default_values(self):
        """
        为所有 UI 输入框初始化默认仿真参数值。
        """
        defaults = {
            "【初始态势参数】预警机(探测)_X(m)": "-100000", "【初始态势参数】预警机(探测)_Y(m)": "0",
            "【初始态势参数】预警机(探测)_Z(m)": "-10000", "【初始态势参数】预警机(探测)_V(m/s)": "200",
            "【初始态势参数】无人机(制导)_X(m)": "10000", "【初始态势参数】无人机(制导)_Y(m)": "10000",
            "【初始态势参数】无人机(制导)_Z(m)": "-10000", "【初始态势参数】无人机(制导)_V(m/s)": "200",
            "【初始态势参数】载机(发射)_X(m)": "0", "【初始态势参数】载机(发射)_Y(m)": "0",
            "【初始态势参数】载机(发射)_Z(m)": "-10000", "【初始态势参数】载机(发射)_V(m/s)": "300",
            "【初始态势参数】敌机(目标)_X(m)": "30000", "【初始态势参数】敌机(目标)_Y(m)": "20000",
            "【初始态势参数】敌机(目标)_Z(m)": "-10000", "【初始态势参数】敌机(目标)_V(m/s)": "250",
            "【初始态势参数】敌机(目标)_Theta(°)": "0", "【初始态势参数】敌机(目标)_Phi(°)": "-30",
            "【误差源A/B】制导机雷达精度_测距误差 σ_r(m)": "150", "【误差源A/B】制导机雷达精度_测角误差 σ_az(°)": "0.3",
            "【误差源C】载机惯导精度_初始对准位置标准差 σ(m)": "20", "【误差源C】载机惯导精度_初始对准速度标准差 σ(m/s)": "0.5",
            "【误差源C】载机惯导精度_初始对准姿态标准差 σ(°)": "0.1",
            "【误差源C】载机惯导精度_加速度计零偏(m/s²)": "0.002", "【误差源C】载机惯导精度_加速度计噪声(m/s²)": "0.003",
            "【误差源C】载机惯导精度_加速度计标度因数误差(ppm)": "100",
            "【误差源C】载机惯导精度_陀螺仪常值漂移(°/s)": "0.0005", "【误差源C】载机惯导精度_陀螺仪噪声(°/s)": "0.001",
            "【误差源C】载机惯导精度_陀螺仪标度因数误差(ppm)": "100",
            "【误差源D】导弹惯导精度_初始对准位置标准差 σ(m)": "50", "【误差源D】导弹惯导精度_初始对准速度标准差 σ(m/s)": "2.0",
            "【误差源D】导弹惯导精度_初始对准姿态标准差 σ(°)": "0.5",
            "【误差源D】导弹惯导精度_加速度计零偏(m/s²)": "0.01", "【误差源D】导弹惯导精度_加速度计噪声(m/s²)": "0.01",
            "【误差源D】导弹惯导精度_加速度计标度因数误差(ppm)": "1000",
            "【误差源D】导弹惯导精度_陀螺仪常值漂移(°/s)": "0.005", "【误差源D】导弹惯导精度_陀螺仪噪声(°/s)": "0.005",
            "【误差源D】导弹惯导精度_陀螺仪标度因数误差(ppm)": "1000",
            "【误差源F】数据链性能_通信时延 Delay(s)": "1.0",
            "【误差源G】武器传递对准_失准角 σ_align(角分)": "15",
            "【仿真控制参数】_步长 dt(s)": "0.1", "【仿真控制参数】_初始试射次数 N0": "300",
            "【仿真控制参数】_最大仿真上限 N_max": "10000", "【仿真控制参数】_置信水平(%)": "95",
            "【仿真控制参数】_容许相对误差": "0.03"
        }
        for k, v in defaults.items():
            self.entries[k].insert(0, v)

    def _get_params(self):
        """
        从 UI 输入框获取并解析所有仿真参数。

        :return: 包含参数名及浮点数值的字典，若存在格式错误则返回 None。
        :rtype: dict or None
        """
        p = {}
        for k, ent in self.entries.items():
            try:
                p[k] = float(ent.get())
            except ValueError:
                messagebox.showerror("输入错误", f"参数 {k} 必须为数字！")
                return None
        return p

    def on_start(self):
        """
        启动后台线程执行仿真循环逻辑。
        """
        p = self._get_params()
        if p is None: return

        self.btn_start.config(state=tk.DISABLED)
        self.btn_pause.config(state=tk.NORMAL, text="暂停")
        self.btn_stop.config(state=tk.NORMAL)
        self.btn_save_plot.config(state=tk.DISABLED)

        self.is_running = True
        self.is_paused = False
        self.mc_results = []
        self.start_time_mc = time.time()

        self.run_theoretical_calc(p)
        self.sim_thread = threading.Thread(target=self.run_monte_carlo_loop, args=(p,))
        self.sim_thread.daemon = True
        self.sim_thread.start()

    def on_pause(self):
        """
        切换仿真循环的暂停与恢复状态。
        """
        self.is_paused = not self.is_paused
        self.btn_pause.config(text="继续" if self.is_paused else "暂停")

    def on_stop(self):
        """
        完全停止当前正在运行的仿真循环任务。
        """
        self.is_running = False
        self.is_paused = False
        self._reset_buttons()

    def _reset_buttons(self):
        """
        重置界面中的控制按钮状态。
        """
        self.btn_start.config(state=tk.NORMAL)
        self.btn_pause.config(state=tk.DISABLED, text="暂停")
        self.btn_stop.config(state=tk.DISABLED)

    def run_theoretical_calc(self,
                             p:dict,
                             t_missile_flight: float = None,
                             override_v: float=None,
                             override_n: float=None,
                             override_dist_guider_target:float=None,
                             is_final:bool=False):
        """
        输出理论数学解析结果
        :param p: 从 GUI 输入框解析得到的仿真参数字典
        :param t_missile_flight: 如果提供，将覆盖默认的预估飞行时间，用于仿真后利用实测平均飞行时间进行理论修正。
        :param override_v: 仿真得到的导弹实际平均速度（m/s），传入理论模型以替代基于航程的估计。
        :param override_n: 仿真得到的导弹实际平均法向过载（G），传入理论模型以替代默认值。
        :param override_dist_guider_target: 仿真得到的制导机与目标在交接班时刻的平均实际距离（m），用于替代初始几何距离。
        :param is_final: 是否为仿真结束后的最终修正计算。
        """
        # 计算制导机到目标的初始探测距离 (用于将雷达角度误差转换为目标空间位置误差)
        if override_dist_guider_target is not None:
            D_guider_target = override_dist_guider_target
        else:
            det_x, det_y, det_z = p["【初始态势参数】无人机(制导)_X(m)"], p["【初始态势参数】无人机(制导)_Y(m)"], p[
                "【初始态势参数】无人机(制导)_Z(m)"]
            tgt_x, tgt_y, tgt_z = p["【初始态势参数】敌机(目标)_X(m)"], p["【初始态势参数】敌机(目标)_Y(m)"], p[
                "【初始态势参数】敌机(目标)_Z(m)"]
            D_guider_target = np.sqrt((tgt_x - det_x) ** 2 + (tgt_y - det_y) ** 2 + (tgt_z - det_z) ** 2)

        if t_missile_flight is not None:
            title_str = f"\n=== 仿真后修正理论计算 (采用真实平均飞行时间: {t_missile_flight:.1f}s) ===\n"
        else:
            t_missile_flight = 25.0  # 默认预估时间
            title_str = f"=== 仿真前初始理论计算 (采用几何预估飞行时间: {t_missile_flight:.1f}s) ===\n"

        # ---- 构建载机 INS 参数字典 ----
        plane_ins_params = {
            "init_pos_err": p["【误差源C】载机惯导精度_初始对准位置标准差 σ(m)"],
            "init_vel_err": p["【误差源C】载机惯导精度_初始对准速度标准差 σ(m/s)"],
            "init_angle_err_deg": p["【误差源C】载机惯导精度_初始对准姿态标准差 σ(°)"],
            "bias_acc": p["【误差源C】载机惯导精度_加速度计零偏(m/s²)"],
            "noise_acc": p["【误差源C】载机惯导精度_加速度计噪声(m/s²)"],
            "scale_acc": p["【误差源C】载机惯导精度_加速度计标度因数误差(ppm)"] * 1e-6,
            "bias_gyro_deg": p["【误差源C】载机惯导精度_陀螺仪常值漂移(°/s)"],
            "noise_gyro_deg": p["【误差源C】载机惯导精度_陀螺仪噪声(°/s)"],
            "scale_gyro": p["【误差源C】载机惯导精度_陀螺仪标度因数误差(ppm)"] * 1e-6,
        }

        # ---- 构建导弹 INS 参数字典 ----
        missile_ins_params = {
            "init_pos_err": p["【误差源D】导弹惯导精度_初始对准位置标准差 σ(m)"],
            "init_vel_err": p["【误差源D】导弹惯导精度_初始对准速度标准差 σ(m/s)"],
            "init_angle_err_deg": p["【误差源D】导弹惯导精度_初始对准姿态标准差 σ(°)"],
            "bias_acc": p["【误差源D】导弹惯导精度_加速度计零偏(m/s²)"],
            "noise_acc": p["【误差源D】导弹惯导精度_加速度计噪声(m/s²)"],
            "scale_acc": p["【误差源D】导弹惯导精度_加速度计标度因数误差(ppm)"] * 1e-6,
            "bias_gyro_deg": p["【误差源D】导弹惯导精度_陀螺仪常值漂移(°/s)"],
            "noise_gyro_deg": p["【误差源D】导弹惯导精度_陀螺仪噪声(°/s)"],
            "scale_gyro": p["【误差源D】导弹惯导精度_陀螺仪标度因数误差(ppm)"] * 1e-6,
        }

        # ---- 其他参数提取 ----
        sig_az = np.deg2rad(p["【误差源A/B】制导机雷达精度_测角误差 σ_az(°)"])
        sig_r = p["【误差源A/B】制导机雷达精度_测距误差 σ_r(m)"]
        dt_delay = p["【误差源F】数据链性能_通信时延 Delay(s)"]
        sig_align = np.deg2rad(p["【误差源G】武器传递对准_失准角 σ_align(角分)"] / 60.0)
        v_target = p["【初始态势参数】敌机(目标)_V(m/s)"]

        # ---- 调用修改后的函数 ----
        total_angle_var = calc_total_angle_variance(
            plane_ins_params=plane_ins_params,
            missile_ins_params=missile_ins_params,
            D_guider_to_target=D_guider_target,
            sigma_radar_r=sig_r,
            sigma_radar_angle=sig_az,
            dt_delay=dt_delay,
            t_missile_flight=t_missile_flight,
            sigma_align=sig_align,
            v_target=v_target,
            actual_v_m_avg=override_v,
            actual_n_m_avg=override_n
        )

        # 3. 等效物理指标换算
        sigma_eff_angle = np.sqrt(total_angle_var)
        sigma_eff_spatial = sigma_eff_angle * Missile.seeker_activation_distance  # 折算到交接面的等效空间散布

        # 4. 调用瑞利分布计算概率
        fov_rad = np.deg2rad(Missile.fov_max_deg)
        P_acq = calc_acquisition_probability(total_angle_var, fov_rad)  # 截获概率计算

        res_text = title_str
        res_text += f"> 合成视线角度标准差: {np.rad2deg(sigma_eff_angle):.3f} 度\n"
        res_text += f"> 末段交接空间等效散布(σ_eff): {sigma_eff_spatial:.2f} 米\n"
        res_text += f"> 导引头理论截获半径: {Missile.seeker_activation_distance * np.tan(fov_rad):.2f} 米\n"
        res_text += f"> 【理论瑞利分布期望】导弹最终截获概率: {P_acq * 100:.2f} %\n\n"

        if not is_final:
            self.txt_theo.delete(1.0, tk.END)
            self.txt_theo.insert(tk.END, res_text)
        else:
            self.txt_theo.insert(tk.END, res_text)
            self.txt_theo.see(tk.END)
            self.root.update_idletasks()


    # ==========================================
    # 多进程调度与 UI 更新
    # ==========================================
    def run_monte_carlo_loop(self, p:dict):
        """
        运行蒙特卡洛动态迭代循环，利用多进程加速，并根据方差动态调整需仿真的样本总数。

        :param p: 仿真参数字典。
        """
        N0 = int(p["【仿真控制参数】_初始试射次数 N0"])
        N_max = int(p["【仿真控制参数】_最大仿真上限 N_max"])
        conf_level = p["【仿真控制参数】_置信水平(%)"] / 100.0
        rel_err = p["【仿真控制参数】_容许相对误差"]

        z_val = norm.ppf((1 + conf_level) / 2)
        current_target_N = N0
        completed_N = 0

        max_workers = min(32, (os.cpu_count() or 1) * 2)
        pool = mp.Pool(processes=max_workers)
        
        async_results = []
        # 提交初始批次任务
        for i in range(current_target_N):
            seed = int(time.time() * 1000) % 1000000 + i
            async_results.append(pool.apply_async(run_single_simulation, args=((p, seed),)))

        while completed_N < current_target_N and completed_N < N_max:
            while self.is_paused:
                time.sleep(0.1)
                if not self.is_running:
                    pool.terminate()
                    pool.join()
                    return
            if not self.is_running:
                pool.terminate()
                pool.join()
                return

            # 轮询获取完成的结果，保证主线程UI响应
            completed_this_iter = False
            i = 0
            while i < len(async_results):
                res = async_results[i]
                if res.ready():
                    try:
                        acq, dx, dy, dz, t_flight, avg_v, avg_n, dist_guider_target = res.get()
                        if not np.isnan(dx):
                            self.mc_results.append((acq, dx, dy, dz, t_flight, avg_v, avg_n, dist_guider_target))
                    except Exception as e:
                        print(f"Simulation error in multiprocessing: {e}")
                    
                    async_results.pop(i)
                    completed_N += 1
                    completed_this_iter = True
                    
                    # 动态追加样本检测
                    if completed_N == current_target_N:
                        valid_results = len(self.mc_results)
                        if valid_results > 0:
                            hits = sum(1 for r in self.mc_results if r[0])
                            p_est = hits / valid_results
                            if 0 < p_est < 1:
                                required_N = int(np.ceil((z_val ** 2 * (1 - p_est)) / ((rel_err ** 2) * p_est)))
                                if required_N > current_target_N:
                                    old_target = current_target_N
                                    current_target_N = min(required_N, N_max)
                                    for j in range(old_target, current_target_N):
                                        seed = int(time.time() * 1000) % 1000000 + j
                                        async_results.append(pool.apply_async(run_single_simulation, args=((p, seed),)))
                else:
                    i += 1

            if completed_this_iter:
                prog = completed_N / current_target_N * 100
                self.root.after(0, self._update_progress, prog, completed_N, current_target_N)
            else:
                time.sleep(0.05)  # 防止空转占用过高CPU

        pool.close()
        pool.join()
        self.root.after(0, self._finalize_simulation)

    def _update_progress(self, val:float, current:int, total:int):
        """
        更新界面上的进度条以及预估剩余时间显示的标签。

        :param val: 进度条设定的百分比数值。
        :param current: 当前已完成仿真的次数。
        :param total: 本次仿真既定的总次数。
        """
        elapsed = time.time() - self.start_time_mc
        speed = current / elapsed if elapsed > 0 else 0
        eta = (total - current) / speed if speed > 0 else 0
        self.progress_var.set(val)
        self.lbl_progress.config(text=f"正在仿真... {current}/{total} 次 | 预计剩余时间: {eta:.1f} 秒")

    def _finalize_simulation(self):
        """
        完成整个仿真作业并在 GUI 界面和日志文件中记录并呈现分析结果，最后触发 3D 散点图绘制。
        """
        self.is_running = False
        self._reset_buttons()
        self.lbl_progress.config(text="仿真完成！")

        if not self.mc_results:
            self.txt_mc.delete(1.0, tk.END)
            self.txt_mc.insert(tk.END, "所有仿真均未能到达末端交接阶段，请检查参数设置。")
            return

        total_valid = len(self.mc_results)
        acq_count = sum(1 for r in self.mc_results if r[0])

        acq_flags = np.array([r[0] for r in self.mc_results])  # 提取截获标志
        dx_arr = np.array([r[1] for r in self.mc_results])
        dy_arr = np.array([r[2] for r in self.mc_results])
        dz_arr = np.array([r[3] for r in self.mc_results])

        # 提取真实平均飞行时间，并触发二次理论计算修正
        t_flight_arr = np.array([r[4] for r in self.mc_results])
        avg_t_flight = float(np.mean(t_flight_arr))

        avg_v_arr = np.array([r[5] for r in self.mc_results if r[5] > 0])
        avg_n_arr = np.array([r[6] for r in self.mc_results if r[6] > 0])
        actual_avg_v = np.mean(avg_v_arr) if len(avg_v_arr) > 0 else None
        actual_avg_n = np.mean(avg_n_arr) if len(avg_n_arr) > 0 else None

        dist_arr = np.array([r[7] for r in self.mc_results if not np.isnan(r[7])])
        avg_dist = np.mean(dist_arr) if len(dist_arr) > 0 else np.nan

        self.run_theoretical_calc(self._get_params(), t_missile_flight=avg_t_flight, override_v=actual_avg_v, override_n=actual_avg_n, override_dist_guider_target=avg_dist, is_final=True)

        mse_y = np.mean(dy_arr ** 2)
        mse_z = np.mean(dz_arr ** 2)
        mc_rms = np.sqrt(mse_y + mse_z)  # 物理均方根
        mc_sigma_eff = np.sqrt((mse_y + mse_z) / 2.0)  # 统计等效圆标准差
        mean_dy = np.mean(dy_arr)
        mean_dz = np.mean(dz_arr)

        res_text = f"> 有效末端交班次数: {total_valid} 次\n"
        res_text += f"> 交接班时刻制导机与目标平均实际距离: {avg_dist:.2f} 米\n"
        res_text += f"> 视线系误差均值 - Y向侧向: {mean_dy:.2f} 米 | Z向俯仰: {mean_dz:.2f} 米\n"
        res_text += f"> 蒙特卡洛实测 物理均方根(RMS): {mc_rms:.2f} 米 | 等效标准差(σ_eff): {mc_sigma_eff:.2f} 米\n"
        res_text += f"> 【动力学实测】截获成功次数: {acq_count} 次\n"
        res_text += f"> 【动力学实测】导弹最终截获概率: {acq_count / total_valid * 100:.2f} %\n"
        res_text += f"> 该截获概率对应视线角标准差: {calc_sigma(p_acq_target=acq_count / total_valid,fov_deg=Missile.fov_max_deg):.3f} 度"

        self.txt_mc.delete(1.0, tk.END)
        self.txt_mc.insert(tk.END, res_text)

        theo_text = self.txt_theo.get("1.0", tk.END).strip()

        os.makedirs("experiment_results", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"experiment_results/MC_result_{timestamp}.log"
        params = self._get_params()

        try:
            with open(log_file, "w", encoding="utf-8") as f:
                if params:
                    f.write("==== 输入误差参数 ====\n")
                    for k, v in params.items():
                        f.write(f"{k}: {v}\n")
                    f.write("\n")
                f.write("==== 理论解析计算结果 ====\n")
                f.write(theo_text + "\n\n")
                f.write("==== 蒙特卡洛仿真输出结果 ====\n")
                f.write(res_text + "\n")
        except Exception as e:
            pass

        self._plot_2d_scatter(dy_arr, dz_arr, acq_flags)

        self.btn_save_plot.config(state=tk.NORMAL)

    def _plot_2d_scatter(self, dy, dz, acq_flags):
        """
        根据蒙特卡洛仿真输出的位移误差数据渲染绘制导引头视线系 2D 分布散点图。

        :param dy: 视线系侧向(Y)位移误差数组。
        :param dz: 视线系俯仰向(Z)位移误差数组。
        """
        self.ax.clear()

        # 真实目标原点
        self.ax.scatter([0], [0], color='red', s=100, marker='*', label="真实目标位置")

        # 计算理论截获半径 (米)
        fov_rad = np.deg2rad(Missile.fov_max_deg)
        capture_radius = Missile.seeker_activation_distance * np.tan(fov_rad)
        # 绘制理论截获圆 (FOV 边界)
        circle = plt.Circle((0, 0), capture_radius, color='green', fill=False,
                            linestyle='--', label=f"导引头理论截获范围")
        self.ax.add_artist(circle)

        # 分类绘制散点
        # 截获成功的点 (绿色)
        hit_idx = (acq_flags == True)
        self.ax.scatter(dy[hit_idx], dz[hit_idx], color='lime', alpha=0.6, s=10,
                        edgecolors='none', label=f"截获成功点")

        # 截获失败的点 (红色)
        miss_idx = (acq_flags == False)
        if np.any(miss_idx):
            self.ax.scatter(dy[miss_idx], dz[miss_idx], color='red', alpha=0.6, s=10,
                            marker='x', label=f"截获失败点")

        self.ax.set_xlabel("视线侧向误差 Y_los (m)")
        self.ax.set_ylabel("视线俯仰误差 Z_los (m)")
        self.ax.set_title("导引头视线中末交接目标位置散步图")

        # 设置坐标轴范围，确保圆能看全，并保持 1:1 比例
        limit = max(capture_radius * 1.2, np.max(np.abs(dy)) if len(dy) > 0 else 100)
        self.ax.set_xlim(-limit, limit)
        self.ax.set_ylim(-limit, limit)
        self.ax.axis('equal')
        self.ax.grid(True, linestyle=':', alpha=0.6)
        self.ax.legend(loc='upper right', fontsize='small')

        self.canvas.draw()

    def on_save_plot(self):
        """
        保存当前的二维散点图到文件。
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_name = f"scatter_plot_{timestamp}.png"
        initial_dir = os.path.join(os.getcwd(), "experiment_results")
        os.makedirs(initial_dir, exist_ok=True)

        filepath = filedialog.asksaveasfilename(
            initialdir=initial_dir,
            initialfile=default_name,
            defaultextension=".png",
            filetypes=[("PNG 图片", "*.png"), ("所有文件", "*.*")],
            title="保存二维散点图"
        )
        if filepath:
            try:
                self.fig.savefig(filepath, dpi=300, bbox_inches='tight')
                messagebox.showinfo("保存成功", f"散点图已成功保存至：\n{filepath}")
            except Exception as e:
                messagebox.showerror("保存失败", f"保存散点图时发生错误：\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = PrecisionEvalApp(root)
    root.mainloop()
