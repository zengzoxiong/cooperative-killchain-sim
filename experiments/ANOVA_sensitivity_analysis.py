import numpy as np
import os
import sys
import time
import csv
import multiprocessing as mp
import matplotlib.pyplot as plt
from datetime import datetime
from tqdm import tqdm

# 将项目根目录加入 Python 搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plane import Plane
from src.missile import Missile
from src.sensors import INSErrorModel, RadarErrorModel
from src.utils import ObjectState, Maneuver, DynamicManeuver, ERROR_LEVELS

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


# L32 (4^7) 标准正交表矩阵
L32_4_7_MATRIX = [
    [1, 1, 1, 1, 1, 1, 1], [1, 2, 2, 2, 2, 2, 2], [1, 3, 3, 3, 3, 3, 3], [1, 4, 4, 4, 4, 4, 4],
    [2, 1, 2, 1, 2, 3, 3], [2, 2, 1, 2, 1, 4, 4], [2, 3, 4, 3, 4, 1, 1], [2, 4, 3, 4, 3, 2, 2],
    [3, 1, 3, 2, 4, 1, 2], [3, 2, 4, 1, 3, 2, 1], [3, 3, 1, 4, 2, 3, 4], [3, 4, 2, 3, 1, 4, 3],
    [4, 1, 4, 2, 3, 3, 4], [4, 2, 3, 1, 4, 4, 3], [4, 3, 2, 4, 1, 1, 2], [4, 4, 1, 3, 2, 2, 1],
    [1, 1, 1, 4, 4, 2, 3], [1, 2, 2, 3, 3, 1, 4], [1, 3, 3, 2, 2, 4, 1], [1, 4, 4, 1, 1, 3, 2],
    [2, 1, 2, 4, 3, 4, 1], [2, 2, 1, 3, 4, 3, 2], [2, 3, 4, 2, 1, 2, 3], [2, 4, 3, 1, 2, 1, 4],
    [3, 1, 3, 3, 1, 2, 4], [3, 2, 4, 4, 2, 1, 3], [3, 3, 1, 1, 3, 4, 2], [3, 4, 2, 2, 4, 3, 1],
    [4, 1, 4, 3, 2, 4, 2], [4, 2, 3, 4, 1, 3, 1], [4, 3, 2, 1, 4, 2, 4], [4, 4, 1, 2, 3, 1, 3]
]

# L32 (4^8) 标准正交表矩阵
L32_4_8_MATRIX = [
    [1,1,1,1,1,1,1,1], [1,1,2,2,1,2,2,2], [1,2,1,2,2,3,3,3], [1,2,2,1,2,4,4,4],
    [1,3,3,3,3,1,2,3], [1,3,4,4,3,2,1,4], [1,4,3,4,4,3,4,1], [1,4,4,3,4,4,3,2],
    [2,1,1,3,4,2,3,4], [2,1,2,4,4,1,4,3], [2,2,1,4,3,4,1,2], [2,2,2,3,3,3,2,1],
    [2,3,3,1,2,2,4,2], [2,3,4,2,2,1,3,1], [2,4,3,2,1,4,2,4], [2,4,4,1,1,3,1,3],
    [3,1,3,1,3,3,3,2], [3,1,4,2,3,4,4,1], [3,2,3,2,4,1,1,4], [3,2,4,1,4,2,2,3],
    [3,3,1,3,1,3,4,4], [3,3,2,4,1,4,3,3], [3,4,1,4,2,1,2,2], [3,4,2,3,2,2,1,1],
    [4,1,3,3,2,4,1,3], [4,1,4,4,2,3,2,4], [4,2,3,4,1,2,3,1], [4,2,4,3,1,1,4,2],
    [4,3,1,1,4,4,2,1], [4,3,2,2,4,3,1,2], [4,4,1,2,3,2,4,3], [4,4,2,1,3,1,3,4]
]

def generate_ideal_zero_params(base_params):
    """
    将给定的参数字典全置为 0，用于试射 (理想情况)
    :param base_params: 原始参数字典，结构为 {param_name: value, ...}
    """
    ideal = {}
    for k, v in base_params.items():
        ideal[k] = 0.0 if isinstance(v, float) else 0
    return ideal


def run_single_simulation(params_tuple, dt = 0.02, is_test = False, seed=None, record_traj=False):
    """
    单次仿真执行器
    :param params_tuple: (radar_params, guider_ins, launcher_ins, missile_ins, geometry_params, delay_time, align_err)
    :param dt: 仿真积分步长 (s)
    :param is_test: 若为 True，则关闭所有误差源，并返回轨迹点数据用于绘图
    :param seed: 随机种子
    :param record_traj: 是否记录轨迹数据
    """
    if seed is not None:
        np.random.seed(int(seed))

    t = 0.0  # 当前仿真时间
    t_engage = 0.0  # 交战时间
    phase_offset = np.random.uniform(0, 10.0)
    MAX_GLOBAL_TIME = 150.0  # 最大仿真时间
    acquired = False
    current_dt = 1.0  # 未定位前步长
    update_period = 0.5 # 数据链更新周期为默认值

    radar_dist, radar_angle, plane_ins, missile_ins, geometry_params, delay_time, align_err = params_tuple
    radar_params = {**radar_dist, **radar_angle}    # 组合雷达参数
    coarse_radar_params = {"sigma_r": 200.0, "sigma_az_deg": 1.5, "sigma_el_deg": 1.5} # 预警机雷达误差参数，始终保持较大误差模拟粗略探测

    # 试射模式,将所有误差源置为0，模拟理想条件下的弹道以验证仿真框架正确性
    if is_test:
        radar_params = generate_ideal_zero_params(radar_params)
        plane_ins = generate_ideal_zero_params(plane_ins)
        missile_ins = generate_ideal_zero_params(missile_ins)
        coarse_radar_params = generate_ideal_zero_params(coarse_radar_params)
        update_period = dt
        delay_time = 0.0
        align_err = 0.0

    # 初始化对象状态
    # 目标
    target = Plane(ObjectState(x=30000, y=20000, z=-10000, v=250, theta=0, phi=-np.pi/6), time_step=current_dt, role="TARGET")
    # 预警机 (位于大后方)
    detector = Plane(ObjectState(x=-100000, y=0, z=-10000, v=200, theta=0, phi=0),
                     time_step=current_dt, role="DETECTOR",datalink_delay=1.0, datalink_update=5.0)
    # 发射机
    launcher = Plane(ObjectState(x=0, y=0, z=-10000, v=300, theta=0, phi=0), time_step=current_dt, role="LAUNCHER")
    # 前置制导无人机 (隐身前出)
    guider = Plane(
        ObjectState(x=geometry_params["det_x"], y=geometry_params["det_y"], z=-10000, v=200, theta=0, phi=0),
        time_step=current_dt, role="GUIDER", datalink_delay=delay_time, datalink_update=update_period)
    # 导弹等待发射后再行配置
    missile = None
    # 探测机、制导机、发射机传感器配置
    detector.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins),
                         radar_model=RadarErrorModel(**coarse_radar_params))
    guider.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins),
                         radar_model=RadarErrorModel(**radar_params))
    launcher.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins))

    # 轨迹记录
    traj_data = {"time": [], "target_x": [], "target_y": [], "target_z": [],
                 "missile_x": [], "missile_y": [], "missile_z": [],
                 "guider_x": [], "guider_y": [], "guider_z": [],
                 "launcher_x": [], "launcher_y": [], "launcher_z": [],
                 "detector_x": [], "detector_y": [], "detector_z": []}

    # 初始化杀伤链状态 FIND - FIX - TRACK - TARGET - ENGAGE - ACCESS
    kill_chain_state = "FIND"

    while t < MAX_GLOBAL_TIME:
        if kill_chain_state == "FIND":
            detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            guider.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            launcher.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

            if detector.is_target_detected(target):
                detector.update_datalink(t, target)               
                # 杀伤链状态切换为 FIX               
                kill_chain_state = "FIX"

        elif kill_chain_state == "FIX":
            detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            launcher.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

            # 从预警机数据链获取最新推送的粗略坐标
            assert detector.datalink is not None
            rough_pkg = detector.datalink.get_latest_delayed_info(t)
            if rough_pkg is not None:
                tgt_x = rough_pkg.target_state[0]
                tgt_y = rough_pkg.target_state[1]
                # 纯跟踪机动
                tgt_state = ObjectState(x=tgt_x, y=tgt_y, z=0, v=0, theta=0, phi=0)
                track_control = DynamicManeuver.pure_pursuit(guider, tgt_state)
                guider.dynamic(track_control)
                # 尝试捕获
                if guider.try_capture_target(target, rough_pkg.target_state):
                    # 捕获成功，进入 TRACK
                    kill_chain_state = "TRACK"
                    # 此刻可以发布第一手高精度数据
                    guider.update_datalink(t, target)

                    # 切换仿真步长
                    current_dt = dt
                    target.time_step = current_dt
                    detector.time_step = current_dt
                    guider.time_step = current_dt
                    launcher.time_step = current_dt
                    if guider.ins_model: guider.ins_model.dt = current_dt
                    if launcher.ins_model: launcher.ins_model.dt = current_dt
                    if detector.ins_model: detector.ins_model.dt = current_dt
                else:
                    # 交接失败，预警机继续更新粗糙坐标
                    detector.update_datalink(t, target)
            else:
                guider.dynamic(Maneuver.UNIFORM_STRAIGHT.value)


        elif kill_chain_state in ["TRACK", "TARGET"]:
            if is_test: detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            launcher.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

            # TRACK阶段进行纯跟踪机动
            track_control = DynamicManeuver.pure_pursuit(guider, target)
            guider.dynamic(track_control)
            guider.update_datalink(t, target)

            # T - Target: 判定是否满足发射条件
            assert guider.datalink is not None
            datalink_pkg_launch = guider.datalink.get_latest_delayed_info(t)
            if datalink_pkg_launch is None:
                t += current_dt
                continue
            if launcher.is_missile_launch(current_time=t, datalink_package=datalink_pkg_launch):
                missile = Missile(
                    ObjectState(launcher.x, launcher.y, launcher.z, launcher.v, launcher.theta, launcher.phi),
                    time_step=current_dt)
                missile.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **missile_ins))
                assert missile.ins_model is not None
                missile.ins_model.apply_transfer_alignment(launcher.ins_model, sigma_omega_deg=align_err)
                kill_chain_state = "ENGAGE"
                t_engage = t

        elif kill_chain_state in ["ENGAGE", "ASSESS"]:
            if is_test: detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            # 发射机掉头撤退至南方
            launcher.dynamic(DynamicManeuver.turn_to_heading(launcher.phi, -np.pi))
            target.dynamic(Maneuver.UNIFORM_LEFT.value)
            
            # 继续纯跟踪机动保持对目标跟踪
            track_control = DynamicManeuver.pure_pursuit(guider, target)
            guider.dynamic(track_control)
            guider.update_datalink(t, target)

            assert missile is not None
            assert guider.datalink is not None
            datalink_pkg = guider.datalink.get_latest_delayed_info(t)
            missile.update_guidance_info(true_target_obj=target, current_time=t,
                                         datalink_package=datalink_pkg)
            missile.dynamic()

            if missile.guidance_phase == "TERMINAL":
                acquired = True
                break
            if missile.status in ["HIT", "MISS_FOV", "MISS_ENERGY", "CRASH"]:
                break

        t += current_dt

        # 记录轨迹（所有对象）
        if is_test or record_traj:
            traj_data["time"].append(t)
            traj_data["target_x"].append(target.x)
            traj_data["target_y"].append(target.y)
            traj_data["target_z"].append(-target.z)
            traj_data["missile_x"].append(missile.x if missile else np.nan)
            traj_data["missile_y"].append(missile.y if missile else np.nan)
            traj_data["missile_z"].append(-missile.z if missile else np.nan)
            traj_data["guider_x"].append(guider.x)
            traj_data["guider_y"].append(guider.y)
            traj_data["guider_z"].append(-guider.z)
            traj_data["launcher_x"].append(launcher.x)
            traj_data["launcher_y"].append(launcher.y)
            traj_data["launcher_z"].append(-launcher.z)
            traj_data["detector_x"].append(detector.x)
            traj_data["detector_y"].append(detector.y)
            traj_data["detector_z"].append(-detector.z)

        # A - Assess: 中末交班判定
        if launcher.missile_launched and missile:
            if missile.guidance_phase == "TERMINAL":
                acquired = True
                break
            if missile.status in ["HIT", "MISS_FOV", "MISS_ENERGY", "CRASH"]:
                break

    if is_test or record_traj:
        return acquired, traj_data, t, missile
    return 1 if acquired else 0


def run_test_shot():
    """执行无误差理想试射，若截获则绘图并返回 True"""
    print("\n--- 正在执行试射 ---")

    # 取任意一组参数骨架传给测试器，其内部会置0
    params_skeleton = (
        ERROR_LEVELS["A_GuiderRadarDist"][1], ERROR_LEVELS["B_GuiderRadarAngle"][1],
        ERROR_LEVELS["C_PlaneINS"][1], ERROR_LEVELS["D_MissileINS"][1],
        ERROR_LEVELS["E_FormationGeometry"][1], ERROR_LEVELS["F_DatalinkDelay"][1],
        ERROR_LEVELS["G_TransferAlignErr"][1]
    )

    acquired, traj_data, t_sum, final_missile = run_single_simulation(params_skeleton, dt=0.02, is_test=True)

    if not acquired:
        print(">> 试射失败！导弹在理想条件下仍未能进入末制导截获！已终止后续正交实验。")
        return False

    print(f">> 试射成功！耗时{t_sum:.2f}s。正在生成轨迹图...")

    # 1. 绘制三维轨迹图
    fig1 = plt.figure(figsize=(10, 8))
    ax1 = fig1.add_subplot(111, projection='3d')

    # 轨迹线
    ax1.plot(traj_data["target_x"], traj_data["target_y"], traj_data["target_z"], label="目标飞行轨迹", color="red")
    ax1.plot(traj_data["missile_x"], traj_data["missile_y"], traj_data["missile_z"], label="导弹飞行轨迹", color="blue")
    ax1.plot(traj_data["guider_x"], traj_data["guider_y"], traj_data["guider_z"], label="前置无人机(制导)轨迹", color="purple")
    ax1.plot(traj_data["launcher_x"], traj_data["launcher_y"], traj_data["launcher_z"], label="发射机轨迹", color="orange")
    ax1.plot(traj_data["detector_x"], traj_data["detector_y"], traj_data["detector_z"], label="预警机轨迹", color="green", linestyle="--")

    # 用于记录是否已添加过起点/终点图例
    start_label_added_1 = False
    end_label_added_1 = False

    for name, color, label in [
        ("target", "red", "目标"),
        ("missile", "blue", "导弹"),
        ("guider", "purple", "前置无人机(制导)"),
        ("launcher", "orange", "发射机"),
        ("detector", "green", "预警机(探测)")
    ]:
        x = traj_data[f"{name}_x"]
        y = traj_data[f"{name}_y"]
        z = traj_data[f"{name}_z"]
        if len(x) > 0:
            # 绘制起点：仅第一个物体设置图例标签
            start_label = "起点" if not start_label_added_1 else ""
            ax1.scatter([x[0]], [y[0]], [z[0]], color="black", marker="o", s=60, label=start_label)  # type: ignore
            start_label_added_1 = True

            # 绘制终点：仅第一个物体设置图例标签
            end_label = "终点" if not end_label_added_1 else ""
            ax1.scatter([x[-1]], [y[-1]], [z[-1]], color="green", marker="o", s=60, label=end_label)  # type: ignore
            end_label_added_1 = True

    # 导弹末端视场锥体
    if len(traj_data["missile_x"]) > 0:
        mx_end, my_end, mz_end = traj_data["missile_x"][-1], traj_data["missile_y"][-1], traj_data["missile_z"][-1]
        missile_vel_vec = [final_missile.v * np.cos(final_missile.theta) * np.cos(final_missile.phi),
                           final_missile.v * np.cos(final_missile.theta) * np.sin(final_missile.phi),
                           final_missile.v * np.sin(final_missile.theta)]
        draw_seeker_cone(ax1, np.array([mx_end, my_end, mz_end]), missile_vel_vec, fov_deg=3, length=6000)

    ax1.set_xlabel('X 轴 (m)')
    ax1.set_ylabel('Y 轴 (m)')
    ax1.set_zlabel('Z 轴 (m)')
    ax1.set_zlim(8000, 12000)
    ax1.set_title(f'理想三维弹道及末制导截获视场')
    handles, labels = ax1.get_legend_handles_labels()
    # 去重图例
    by_label = dict(zip(labels, handles))
    ax1.legend(by_label.values(), by_label.keys(), loc='upper left')


    # 2. 绘制俯视图
    fig2 = plt.figure(figsize=(10, 5))

    # 轨迹线
    ax2 = fig2.add_subplot(111)
    ax2.plot(traj_data["target_x"], traj_data["target_y"], label="目标飞行轨迹", color="red")
    ax2.plot(traj_data["missile_x"], traj_data["missile_y"], label="导弹飞行轨迹", color="blue")
    ax2.plot(traj_data["guider_x"], traj_data["guider_y"], label="前置无人机(制导)轨迹", color="purple")
    ax2.plot(traj_data["launcher_x"], traj_data["launcher_y"], label="发射机轨迹", color="orange")
    ax2.plot(traj_data["detector_x"], traj_data["detector_y"], label="预警机轨迹", color="green", linestyle="--")

    start_label_added_2 = False
    end_label_added_2 = False

    for name, color, label in [
        ("target", "red", "目标"),
        ("missile", "blue", "导弹"),
        ("guider", "purple", "前置无人机(制导)"),
        ("launcher", "orange", "发射机"),
        ("detector", "green", "预警机(探测)")
    ]:
        x = traj_data[f"{name}_x"]
        y = traj_data[f"{name}_y"]
        if len(x) > 0:
            start_label = "起点" if not start_label_added_2 else ""
            ax2.scatter([x[0]], [y[0]], color="black", marker="o", s=60, label=start_label)
            start_label_added_2 = True

            end_label = "终点" if not end_label_added_2 else ""
            ax2.scatter([x[-1]], [y[-1]], color="green", marker="o", s=60, label=end_label)
            end_label_added_2 = True

    ax2.set_xlabel('X 轴 (m)')
    ax2.set_ylabel('Y 轴 (m)')
    handles2, labels2 = ax2.get_legend_handles_labels()
    by_label2 = dict(zip(labels2, handles2))
    ax2.legend(by_label2.values(), by_label2.keys(), loc='upper left')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.axis('auto')  # 改为自动调节比例，避免因 x 轴跨度大导致 Y 轴上下留白过多
    ax2.set_title(f'理想弹道平面俯视图')

    ts_str = datetime.now().strftime("%Y%m%d_%H%M%S")
    pic_name_3d = f"ANOVA_experiment_results/test_shot_3d_{ts_str}.png"
    pic_name_2d = f"ANOVA_experiment_results/test_shot_2d_{ts_str}.png"
    
    fig1.savefig(pic_name_3d, dpi=1000)
    fig2.savefig(pic_name_2d, dpi=1000)
    plt.close(fig1)
    plt.close(fig2)
    print(f">> 试射轨迹图已分别保存至:\n   {pic_name_3d}\n   {pic_name_2d}\n")
    return True


def run_monte_carlo(row_levels, dt = 0.1, num_simulations=100, base_seed=None):
    """
    执行该组水平组合下的多次蒙特卡洛并返回截获概率
    :param row_levels: 长度为7的列表，包含每个因素对应的水平 (1, 2, 3, 4)
    :param dt: 仿真积分步长 (s)，默认为0.1s
    :param num_simulations: 每组水平组合下的蒙特卡洛仿真次数，默认为100次
    :param base_seed: 该组蒙特卡洛主种子
    :return: 导弹截获概率 (0.0 ~ 1.0)
    """
    level_A, level_B, level_C, level_D, level_E, level_F, level_G = row_levels
    params = (
        ERROR_LEVELS["A_GuiderRadarDist"][level_A], ERROR_LEVELS["B_GuiderRadarAngle"][level_B],
        ERROR_LEVELS["C_PlaneINS"][level_C], ERROR_LEVELS["D_MissileINS"][level_D],
        ERROR_LEVELS["E_FormationGeometry"][level_E], ERROR_LEVELS["F_DatalinkDelay"][level_F],
        ERROR_LEVELS["G_TransferAlignErr"][level_G]
    )

    pool_size = mp.cpu_count()  # 根据系统CPU核心数自动设置进程池大小

    if base_seed is None:
        seeds = [None] * num_simulations
    else:
        rng = np.random.default_rng(int(base_seed))
        seeds = rng.integers(0, np.iinfo(np.uint32).max, size=num_simulations, dtype=np.uint32).tolist()

    params_list = [(params, dt, False, seed) for seed in seeds]

    with mp.Pool(processes=pool_size) as pool:
        results = pool.starmap(run_single_simulation, params_list) # 并行执行蒙特卡洛仿真

    return sum(results) / num_simulations


def calculate_anova(n:int,k:int,m:int,results_list, levels_matrix, save_dir = "ANOVA_experiment_results"):
    """
    方差分析 (ANOVA) 计算，评估 k 因素 m 水平的显著性
    :param n: 总实验次数
    :param k: 因素个数
    :param m: 每个因素的水平数
    :param results_list:  列表，包含每组水平组合对应的截获概率结果
    :param levels_matrix: 列表，每个元素是一个长度为k的列表，表示该行对应的k个因素的水平组合
    :param save_dir: 结果保存目录，默认为 "ANOVA_experiment_results"
    :return: 无返回值，直接打印 ANOVA 结果表格，并保存至 CSV 文件
    """
    r_repeats = n / m  # 每个水平的重复次数
    factor_names = ['A(雷达测距)', 'B(雷达测角)', 'C(载机INS)', 'D(导弹INS)',
                    'E(空间态势)', 'F(数据链时延)', 'G(传递对准)']
    factors_stats = []
    SS_factors_total = 0.0
    anova_rows = []

    # 1.计算纠偏值 CT
    T = sum(results_list)
    CT = (T ** 2) / n
    # 2.计算总离差平方和 SS_T
    SS_T = sum(y ** 2 for y in results_list) - CT
    # 3.计算各离差平方和 SS_j 以及对应的自由度 f_j 和均方 MS_j
    for j in range(k):  # 遍历 k 个因素
        K_j_l = {1: 0, 2: 0, 3: 0, 4: 0}
        for i in range(n):  #   遍历 n 个实验结果
            level = levels_matrix[i][j] # 因素水平值为第 i 个实验的第 j 个因素
            K_j_l[level] += results_list[i]  # 将该实验结果累加到对应水平的 K_jl 中

        SS_j = sum(val ** 2 for val in K_j_l.values()) / r_repeats - CT
        f_j = m - 1 # 计算对应的自由度
        MS_j = SS_j / f_j  # 计算对应的均方

        factors_stats.append({'name': factor_names[j], 'SS': SS_j, 'f': f_j, 'MS': MS_j})
        SS_factors_total += SS_j

    # 4.计算误差离差平方和 SS_e、自由度 f_e 和均方 MS_e
    SS_e = SS_T - SS_factors_total
    f_T = n - 1
    f_e = f_T - k * (m - 1)

    MS_e = (SS_e / f_e) if f_e > 0 else 0
    if MS_e <= 1e-10: MS_e = 1e-10

    print("\n--- ANOVA 方差分析结果 ---")
    print(f"{'因素':<14} | {'离差平方和(SS)':<15} | {'自由度(f)':<8} | {'均方(MS)':<12} | {'F值':<10}")
    print("-" * 70)
    for stat in factors_stats:
        F_val = stat['MS'] / MS_e
        print(f"{stat['name']:<14} | {stat['SS']:<17.4f} | {stat['f']:<9} | {stat['MS']:<12.4f} | {F_val:<10.4f}")
        anova_rows.append([stat['name'], f"{stat['SS']:.4f}", stat['f'], f"{stat['MS']:.4f}", f"{F_val:.4f}"])

    print(f"{'Error(e)':<14} | {SS_e:<17.4f} | {f_e:<9} | {MS_e:<12.4f} | -")
    anova_rows.append(["Error(e)", f"{SS_e:.4f}", f_e, f"{MS_e:.4f}", "-"])
    print("-" * 70)
    print("注：查表可得 F_0.95(3, 7) ≈ 4.35, F_0.90(3, 7) ≈ 3.07。F值大于临界值即为显著。")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    anova_csv_filename = os.path.join(save_dir, f"ANOVA_results_{ts}.csv")
    with open(anova_csv_filename, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["因素", "离差平方和(SS)", "自由度(f)", "均方(MS)", "F值"])
        for row in anova_rows:
            writer.writerow(row)
    print(f"ANOVA 方差分析结果已保存至: {os.path.abspath(anova_csv_filename)}")


def draw_seeker_cone(ax, apex, velocity_vector, fov_deg=Missile.fov_max_deg, length=Missile.seeker_activation_distance):
    """辅助函数：在导弹末端绘制导引头圆锥覆盖范围"""
    vec = np.array(velocity_vector)
    norm = np.linalg.norm(vec)
    if norm < 1e-5: return
    vec = vec / norm

    # 构造正交基
    if abs(vec[0]) < 1e-3 and abs(vec[1]) < 1e-3:
        n1 = np.array([1, 0, 0])
    else:
        n1 = np.array([-vec[1], vec[0], 0])
    n1 = n1 / np.linalg.norm(n1)
    n2 = np.cross(vec, n1)

    r = length * np.tan(np.radians(fov_deg))
    theta = np.linspace(0, 2 * np.pi, 20)

    base_points = []
    for th in theta:
        pt = apex + vec * length + r * np.cos(th) * n1 + r * np.sin(th) * n2
        base_points.append(pt)
    base_points = np.array(base_points)

    # 绘制锥体素线和底面
    for pt in base_points:
        ax.plot([apex[0], pt[0]], [apex[1], pt[1]], [apex[2], pt[2]], color='orange', alpha=0.3)
    ax.plot(base_points[:, 0], base_points[:, 1], base_points[:, 2], color='orange', alpha=0.5)


def draw_initial_situation_2d(guider_x=10000, guider_y=10000):
    """
    绘制编队协同作战二维初始态势图
    """
    fig, ax = plt.subplots(figsize=(12, 6))

    # 各平台初始状态
    platforms = {
        "Target(目标)": {"x": 30000, "y": 20000, "z": -10000, "v": 250, "phi": -np.pi/6, "theta": 0, "color": "red", "label_offset": (-20000, -2000), "va": "bottom", "ha": "center"},
        "Detector(预警机)": {"x": -100000, "y": 0, "z": -10000, "v": 200, "phi": 0, "theta": 0, "color": "green", "label_offset": (10000, 2000), "va": "bottom", "ha": "center"},
        "Launcher(发射机)": {"x": 0, "y": 0, "z": -10000, "v": 300, "phi": 0, "theta": 0, "color": "orange", "label_offset": (-15000, 2000), "va": "top", "ha": "center"},
        "Guider(制导机)": {"x": guider_x, "y": guider_y, "z": -10000, "v": 200, "phi": 0, "theta": 0, "color": "purple", "label_offset": (-12000, 1200), "va": "bottom", "ha": "center"}
    }

    # 绘制各平台的位置、速度矢量和文本说明
    scale = 30  # 速度矢量长度的缩放因子，使箭头在图中可见
    for name, p in platforms.items():
        # 绘制位置点
        ax.plot(p["x"], p["y"], marker='o', color=p["color"], markersize=8, label=name.split('(')[0])

        # 标注名称、坐标、航向
        label_text = (f"【{name.split('(')[-1].strip(')')}】\n"
                      f"坐标:({p['x']}, {p['y']}, {p['z']})\n"
                      f"v={p['v']}m/s | 航向:{np.degrees(p['phi']):.1f}°")
        bbox_props = dict(boxstyle="round,pad=0.4", fc="white", ec=p["color"], lw=1.2, alpha=0.9)

        # 应用独立设置的标注位置偏移和对齐方式
        lx = p["x"] + p["label_offset"][0]
        ly = p["y"] + p["label_offset"][1]
        ax.text(lx, ly, label_text, fontsize=9, ha=p["ha"], va=p["va"], color="black", bbox=bbox_props, zorder=5)

        # 绘制速度矢量箭头
        dx = p["v"] * np.cos(p["phi"]) * scale
        dy = p["v"] * np.sin(p["phi"]) * scale
        ax.arrow(p["x"], p["y"], dx, dy, head_width=300, head_length=500,
                 fc=p["color"], ec=p["color"], zorder=3)

    # 绘制平台间的信息流/关系连线
    bbox_msg = dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8)

    # 1. 预警机 -> 制导无人机 (目标粗略信息推送)
    p_det = platforms["Detector(预警机)"]
    p_gui = platforms["Guider(制导机)"]
    ax.plot([p_det["x"], p_gui["x"]], [p_det["y"], p_gui["y"]], color="gray", linestyle="--", alpha=0.7)
    ax.text((p_det["x"]+p_gui["x"])/2, (p_det["y"]+p_gui["y"])/2,
            "目标粗略信息推送", color="gray", ha="center", va="center", fontsize=10, bbox=bbox_msg)

    # 2. 制导无人机 -> 发射机 (高精度目标指示)
    p_lau = platforms["Launcher(发射机)"]
    ax.plot([p_gui["x"], p_lau["x"]], [p_gui["y"], p_lau["y"]], color="blue", linestyle="--", alpha=0.7)
    ax.text((p_gui["x"]+p_lau["x"])/2-10000, (p_gui["y"]+p_lau["y"])/2,
            "高精度目标指示", color="blue", ha="center", va="center", fontsize=10, bbox=bbox_msg)

    # 3. 发射机 -> 目标 (预计导弹发射)
    p_tgt = platforms["Target(目标)"]
    ax.plot([p_lau["x"], p_tgt["x"]], [p_lau["y"], p_tgt["y"]], color="red", linestyle="-.", alpha=0.5)
    ax.text((p_lau["x"]+p_tgt["x"])/2+6000, (p_lau["y"]+p_tgt["y"])/2-2000,
            "预计导弹发射", color="red", ha="center", va="center", fontsize=10, bbox=bbox_msg)

    # 图表设置
    ax.set_xlabel('X 轴 (m)')
    ax.set_ylabel('Y 轴 (m)')
    ax.set_title('编队协同作战初始态势图', fontsize=14)
    ax.grid(True, linestyle=':', alpha=0.6)
    ax.legend(loc='upper left')

    # 调整坐标轴比例避免畸变
    ax.axis('auto')
    # 保存结果
    save_path = "ANOVA_experiment_results/initial_situation_2d.png"
    plt.savefig(save_path, dpi=1000, bbox_inches='tight')
    print(f">> 二维初始态势图已保存至: {save_path}")
    plt.close()


if __name__ == "__main__":
    print("==========================================================================")
    print(" L32 (4^7) 预警机协同中制导截获概率 正交实验")
    print(" 包含 7 因素：雷达测距, 雷达测角, 载机INS, 弹载INS, 协同飞机间态势, 数据链时延, 初始对准失准角")
    print("==========================================================================")
    seed= 44 # 随机种子
    results_P = []
    MONTE_CARLO_N = 5000  # 每组蒙特卡洛仿真次数
    MONTE_CARLO_N = 100  # 每组蒙特卡洛仿真次数

    base_workspace = os.path.dirname(os.path.abspath(__file__))
    save_dir = os.path.join(base_workspace, "ANOVA_experiment_results")
    tacview_dir = os.path.join(save_dir, "Tacview_Trajectories")
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
    if not os.path.exists(tacview_dir):
        os.makedirs(tacview_dir, exist_ok=True)

    # 提取与试射一致的参数状态
    geometry_params = ERROR_LEVELS["E_FormationGeometry"][1]
    draw_initial_situation_2d(guider_x=geometry_params["det_x"], guider_y=geometry_params["det_y"])

    if not run_test_shot(): # 进行试射，确保理想状态下弹道能命中目标
        sys.exit(0)

    print(f"即将执行 L32(4^7) 正交实验，共 32 组，每组 {MONTE_CARLO_N} 次蒙特卡洛仿真...")

    # 使用 tqdm 包装循环显示进度条
    pbar = tqdm(total=len(L32_4_7_MATRIX), desc="仿真进度", unit="组")

    for idx, row in enumerate(L32_4_7_MATRIX):
        start_time = time.time()
        row_seed = seed + idx
        p_acq = run_monte_carlo(row, dt = 0.1, num_simulations=MONTE_CARLO_N, base_seed=row_seed)
        results_P.append(p_acq)
        
        # 挑选一次成功截获的弹道保存为CSV以供Tacview回放
        if p_acq > 0:
            target_seed = row_seed
            attempts = 0
            while attempts < 100:
                params = (
                    ERROR_LEVELS["A_GuiderRadarDist"][row[0]], ERROR_LEVELS["B_GuiderRadarAngle"][row[1]],
                    ERROR_LEVELS["C_PlaneINS"][row[2]], ERROR_LEVELS["D_MissileINS"][row[3]],
                    ERROR_LEVELS["E_FormationGeometry"][row[4]], ERROR_LEVELS["F_DatalinkDelay"][row[5]],
                    ERROR_LEVELS["G_TransferAlignErr"][row[6]]
                )
                acq, traj_data, t_sum, miss = run_single_simulation(params, dt=0.1, is_test=False, seed=target_seed, record_traj=True)
                if acq:
                    acmi_path = os.path.join(tacview_dir, f"Exp_{idx+1:02d}_Trajectory.acmi")
                    
                    # 确保写入文件前，父级目录绝对存在
                    if not os.path.exists(os.path.dirname(acmi_path)):
                        os.makedirs(os.path.dirname(acmi_path), exist_ok=True)
                        
                    with open(acmi_path, mode='w', encoding='utf-8') as f:
                        f.write("FileType=text/acmi/tacview\n")
                        f.write("FileVersion=2.1\n")
                        f.write("0,ReferenceTime=2026-06-01T12:00:00Z\n")
                        
                        missile_spawned = False
                        factor = 111320.0 # 局部指角坐标(米)转经纬度的粗略缩放比例
                        
                        for i in range(len(traj_data["time"])):
                            t_val = traj_data["time"][i]
                            f.write(f"#{t_val:.2f}\n")
                            
                            tx, ty, tz = traj_data["target_x"][i], traj_data["target_y"][i], traj_data["target_z"][i]
                            gx, gy, gz = traj_data["guider_x"][i], traj_data["guider_y"][i], traj_data["guider_z"][i]
                            lx, ly, lz = traj_data["launcher_x"][i], traj_data["launcher_y"][i], traj_data["launcher_z"][i]
                            dx, dy, dz = traj_data["detector_x"][i], traj_data["detector_y"][i], traj_data["detector_z"][i]
                            mx, my, mz = traj_data["missile_x"][i], traj_data["missile_y"][i], traj_data["missile_z"][i]
                            
                            if i == 0:
                                f.write(f"101,T={tx/factor:.6f}|{ty/factor:.6f}|{tz:.1f},Name=Target,Type=Air+FixedWing,Color=Red\n")
                                f.write(f"103,T={gx/factor:.6f}|{gy/factor:.6f}|{gz:.1f},Name=Guider,Type=Air+FixedWing,Color=Violet\n")
                                f.write(f"104,T={lx/factor:.6f}|{ly/factor:.6f}|{lz:.1f},Name=Launcher,Type=Air+FixedWing,Color=Orange\n")
                                f.write(f"105,T={dx/factor:.6f}|{dy/factor:.6f}|{dz:.1f},Name=Detector,Type=Air+FixedWing,Color=Green\n")
                            else:
                                f.write(f"101,T={tx/factor:.6f}|{ty/factor:.6f}|{tz:.1f}\n")
                                f.write(f"103,T={gx/factor:.6f}|{gy/factor:.6f}|{gz:.1f}\n")
                                f.write(f"104,T={lx/factor:.6f}|{ly/factor:.6f}|{lz:.1f}\n")
                                f.write(f"105,T={dx/factor:.6f}|{dy/factor:.6f}|{dz:.1f}\n")
                            
                            if not np.isnan(mx):
                                if not missile_spawned:
                                    f.write(f"102,T={mx/factor:.6f}|{my/factor:.6f}|{mz:.1f},Name=Missile,Type=Weapon+Missile,Color=Blue\n")
                                    missile_spawned = True
                                else:
                                    f.write(f"102,T={mx/factor:.6f}|{my/factor:.6f}|{mz:.1f}\n")
                    break
                target_seed += 1001
                attempts += 1

        elapsed_time = time.time() - start_time
        
        # 更新进度条
        pbar.set_postfix({"上一组耗时": f"{elapsed_time:.2f}s", "截获率": f"{p_acq * 100:.0f}%"})
        pbar.update(1)
        
    pbar.close()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_filename = os.path.join(save_dir, f"L32_results_{ts}.csv")

    with open(csv_filename, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(["Exp_ID", "A(RadarDist)", "B(RadarAngle)", "C(PlaneINS)",
                         "D(MissileINS)", "E(Geometry)", "F(Delay)", "G(AlignErr)", "Acq_Prob"])
        for idx, (row, prob) in enumerate(zip(L32_4_7_MATRIX, results_P)):
            writer.writerow([idx + 1] + row + [prob])

    print(f"实验结果已成功导出至 CSV 文件: {os.path.abspath(csv_filename)}")

    results_P_percent = [p * 100 for p in results_P]
    calculate_anova(n = 32,k = 7,m = 4,results_list=results_P_percent, levels_matrix=L32_4_7_MATRIX)
