import os
import sys
import time
import itertools
import multiprocessing as mp
from datetime import datetime
import numpy as np
import pandas as pd
from tqdm import tqdm

# 将项目根目录加入 Python 搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import ObjectState, Maneuver, DynamicManeuver
from src.plane import Plane
from src.missile import Missile
from src.sensors import INSErrorModel, RadarErrorModel

GLOBAL_ERROR_LEVELS = {
    "A_GuiderRadarDist": {
        1: {"sigma_r": 50.0},
        2: {"sigma_r": 100.0},
        3: {"sigma_r": 150.0},
        4: {"sigma_r": 200.0}
    },
    "B_GuiderRadarAngle": {
        1: {"sigma_az_deg": 0.1, "sigma_el_deg": 0.1},
        2: {"sigma_az_deg": 0.15, "sigma_el_deg": 0.15},
        3: {"sigma_az_deg": 0.2, "sigma_el_deg": 0.2},
        4: {"sigma_az_deg": 0.25, "sigma_el_deg": 0.25}
    },
    "C_PlaneINS": {
        1: {"init_pos_err": 0.0, "init_vel_err": 0.6, "init_angle_err_deg": 0.06,
            "bias_acc": 0.001, "noise_acc": 0.002, "bias_gyro_deg": 0.0002, "noise_gyro_deg": 0.0005,
            "scale_acc": 50e-6, "scale_gyro": 50e-6},
        2: {"init_pos_err": 5.0, "init_vel_err": 0.8, "init_angle_err_deg": 0.08,
            "bias_acc": 0.0015, "noise_acc": 0.0025, "bias_gyro_deg": 0.0003, "noise_gyro_deg": 0.0008,
            "scale_acc": 70e-6, "scale_gyro": 70e-6},
        3: {"init_pos_err": 10.0, "init_vel_err": 1.0, "init_angle_err_deg": 0.1,
            "bias_acc": 0.002, "noise_acc": 0.003, "bias_gyro_deg": 0.0005, "noise_gyro_deg": 0.001,
            "scale_acc": 100e-6, "scale_gyro": 100e-6},
        4: {"init_pos_err": 15.0, "init_vel_err": 1.2, "init_angle_err_deg": 0.15,
            "bias_acc": 0.005, "noise_acc": 0.005, "bias_gyro_deg": 0.001, "noise_gyro_deg": 0.002,
            "scale_acc": 200e-6, "scale_gyro": 200e-6}
    },
    "D_MissileINS": {
        1: {"bias_acc": 0.002, "noise_acc": 0.003, "bias_gyro_deg": 0.0005, "noise_gyro_deg": 0.001,
            "scale_acc": 300e-6, "scale_gyro": 300e-6},
        2: {"bias_acc": 0.01,  "noise_acc": 0.01,  "bias_gyro_deg": 0.005,  "noise_gyro_deg": 0.005,
            "scale_acc": 1000e-6, "scale_gyro": 1000e-6},
        3: {"bias_acc": 0.03,  "noise_acc": 0.04,  "bias_gyro_deg": 0.01,   "noise_gyro_deg": 0.015,
            "scale_acc": 3000e-6, "scale_gyro": 3000e-6},
        4: {"bias_acc": 0.05,  "noise_acc": 0.06,  "bias_gyro_deg": 0.015,  "noise_gyro_deg": 0.02,
            "scale_acc": 5000e-6, "scale_gyro": 5000e-6}
    },
    "E_FormationGeometry": {
        1: {"det_x": 10000.0, "det_y": 10000.0},
        2: {"det_x": 7000.0, "det_y": 7000.0},
        3: {"det_x": 4000.0, "det_y": 4000.0},
        4: {"det_x": 1000.0, "det_y": 1000.0}
    },
    "F_DatalinkDelay": {
        1: 0.2,
        2: 0.6,
        3: 1.0,
        4: 1.4
    },
    "G_TransferAlignErr": {
        1: 1/12,
        2: 1/6,
        3: 1/4,
        4: 1/3
    }
}

def run_single_simulation(args):
    """
    运行单次仿真
    args = (factor_levels, dt, seed)
    factor_levels: 包含 'A' 到 'G' 各个因子的水平值 (1, 2, 3) 的字典。
    """
    factor_levels, dt, seed = args
    if seed is not None:
        np.random.seed(int(seed))

    current_dt = 1.0

    # 解析因子水平获取具体误差参数
    radar_dist = GLOBAL_ERROR_LEVELS["A_GuiderRadarDist"][factor_levels["A"]]
    radar_angle = GLOBAL_ERROR_LEVELS["B_GuiderRadarAngle"][factor_levels["B"]]
    plane_ins_params = GLOBAL_ERROR_LEVELS["C_PlaneINS"][factor_levels["C"]]
    missile_ins_params = GLOBAL_ERROR_LEVELS["D_MissileINS"][factor_levels["D"]]
    geometry_params = GLOBAL_ERROR_LEVELS["E_FormationGeometry"][factor_levels["E"]]
    datalink_delay = GLOBAL_ERROR_LEVELS["F_DatalinkDelay"][factor_levels["F"]]
    align_err_deg = GLOBAL_ERROR_LEVELS["G_TransferAlignErr"][factor_levels["G"]]

    radar_params = {"sigma_v_track": 5.0} # default parameter
    radar_params.update(radar_dist)
    radar_params.update(radar_angle)

    coarse_radar_params = {"sigma_r": 200.0, "sigma_az_deg": 1.5, "sigma_el_deg": 1.5}

    # 仿真单位初始参数设置
    target = Plane(ObjectState(x=30000, y=20000, z=-10000, v=250, theta=0, phi=-np.pi/6),
                   time_step=current_dt, role="TARGET")
    detector = Plane(ObjectState(x=-100000, y=0, z=-10000, v=200, theta=0, phi=0),
                     time_step=current_dt, role="DETECTOR", datalink_delay=1.0, datalink_update=5.0)
    guider = Plane(ObjectState(x=geometry_params["det_x"], y=geometry_params["det_y"], z=-10000, v=200, theta=0, phi=0),
                   time_step=current_dt, role="GUIDER", datalink_delay=datalink_delay, datalink_update=0.5)
    launcher = Plane(ObjectState(x=0, y=0, z=-10000, v=300, theta=0, phi=0),
                     time_step=current_dt, role="LAUNCHER")

    detector.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params),
                         radar_model=RadarErrorModel(**coarse_radar_params))
    guider.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params),
                       radar_model=RadarErrorModel(**radar_params))
    launcher.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params))

    missile = None
    t = 0.0
    MAX_GLOBAL_TIME = 500.0
    kill_chain_state = "FIND"

    acq_flag = False
    dx, dy, dz = np.nan, np.nan, np.nan
    d_az, d_el = np.nan, np.nan
    t_flight = np.nan

    while t < MAX_GLOBAL_TIME:
        if kill_chain_state == "FIND":
            detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            guider.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            launcher.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

            if detector.is_target_detected(target):
                detector.update_datalink(t, target)
                kill_chain_state = "FIX"

        elif kill_chain_state == "FIX":
            detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            launcher.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

            assert detector.datalink is not None
            rough_pkg = detector.datalink.get_latest_delayed_info(t)
            if rough_pkg is not None:
                tgt_state = ObjectState(x=rough_pkg.target_state[0], y=rough_pkg.target_state[1], z=rough_pkg.target_state[2],
                                        v=0, theta=0, phi=0)
                guider.dynamic(DynamicManeuver.pure_pursuit(guider, tgt_state))

                if guider.try_capture_target(target, rough_pkg.target_state):
                    kill_chain_state = "TRACK"
                    guider.update_datalink(t, target)

                    current_dt = dt
                    target.time_step = current_dt
                    detector.time_step = current_dt
                    guider.time_step = current_dt
                    launcher.time_step = current_dt
                    if guider.ins_model: guider.ins_model.dt = current_dt
                    if launcher.ins_model: launcher.ins_model.dt = current_dt
                    if detector.ins_model: detector.ins_model.dt = current_dt
                else:
                    detector.update_datalink(t, target)
            else:
                guider.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

        elif kill_chain_state in ["TRACK", "TARGET"]:
            launcher.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            guider.dynamic(DynamicManeuver.pure_pursuit(guider, target))
            guider.update_datalink(t, target)

            assert guider.datalink is not None
            datalink_pkg_launch = guider.datalink.get_latest_delayed_info(t)
            assert datalink_pkg_launch is not None
            if launcher.is_missile_launch(current_time=t,
                                          datalink_package=datalink_pkg_launch):
                missile = Missile(
                    ObjectState(launcher.x, launcher.y, launcher.z, launcher.v, launcher.theta, launcher.phi),
                    time_step=current_dt)
                missile.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **missile_ins_params))
                assert missile.ins_model is not None
                missile.ins_model.apply_transfer_alignment(launcher.ins_model,
                                                           sigma_omega_deg=align_err_deg)
                kill_chain_state = "ENGAGE"
                t_engage = t

        elif kill_chain_state in ["ENGAGE", "ASSESS"]:
            target.dynamic(Maneuver.UNIFORM_LEFT.value)
            guider.dynamic(DynamicManeuver.pure_pursuit(guider, target))
            guider.update_datalink(t, target)

            assert missile is not None
            assert guider.datalink is not None
            datalink_pkg = guider.datalink.get_latest_delayed_info(t)
            assert datalink_pkg is not None
            missile.update_guidance_info(true_target_obj=target, current_time=t,
                                         datalink_package=datalink_pkg)
            missile.dynamic()

            if missile.guidance_phase == "TERMINAL" or missile.status in ["HIT", "MISS_FOV", "MISS_ENERGY", "CRASH"]:
                if missile.guidance_phase == "TERMINAL" or missile.status == "MISS_FOV":
                    if missile.last_capture_measured_target and missile.last_capture_true_target:
                        t_flight = missile.t_work_sum
                        m_pos = np.array([missile.x, missile.y, missile.z])
                        t_pos = np.array([target.x, target.y, target.z])
                        m_hat = np.array([missile.hat_state[0], missile.hat_state[1], missile.hat_state[2]])
                        t_est = np.array(missile.last_capture_measured_target[:3])

                        R_true = np.linalg.norm(t_pos - m_pos)
                        vec_ant = t_est - m_hat
                        norm_ant = np.linalg.norm(vec_ant)
                        u_ant = vec_ant / norm_ant if norm_ant > 1e-6 else np.array([1, 0, 0])
                        look_pt = m_pos + u_ant * R_true
                        err_ned = look_pt - t_pos

                        v_los = t_pos - m_pos
                        u_los = v_los / np.linalg.norm(v_los)
                        u_y = np.cross(u_los, np.array([0, 0, 1]))
                        if np.linalg.norm(u_y) < 1e-6:
                            u_y = np.array([0, 1, 0])
                        else:
                            u_y = u_y / np.linalg.norm(u_y)
                        u_z = np.cross(u_los, u_y)

                        dx = np.dot(err_ned, u_los)
                        dy = np.dot(err_ned, u_y)
                        dz = np.dot(err_ned, u_z)

                        true_mt_dist = np.linalg.norm(t_pos - m_pos)
                        d_az = np.rad2deg(np.arcsin(dy / true_mt_dist)) if true_mt_dist > 1e-6 else 0.0
                        d_el = np.rad2deg(np.arcsin(dz / true_mt_dist)) if true_mt_dist > 1e-6 else 0.0

                    if missile.guidance_phase == "TERMINAL":
                        acq_flag = True
                break
        t += current_dt

    return int(acq_flag), dx, dy, dz, d_az, d_el, t_flight

def run_full_factorial_experiment(fixed_levels_config=None, num_simulations=500, dt=0.1, acq_prob_threshold=95.0):
    """
    执行全因子实验，结合每个因子的3个水平进行蒙特卡洛仿真。
    :param fixed_levels_config: 包含部分固定参数水平的字典。示例：{"A": 1, "E": 2}。未指定的将全排列。
    :param num_simulations: 每一组水平组合重复的仿真次数。
    :param dt: 仿真步长。
    :param acq_prob_threshold: 截获概率阈值，用于筛选满足精度要求的结果。
    """
    save_dir = "ErrorAllocation_results"
    os.makedirs(save_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_filename = os.path.join(save_dir, f"ErrorAllocation_results_{ts}.xlsx")

    factors = ["A", "B", "C", "D", "E", "F", "G"]

    factor_mapping = {
        "A": "A_GuiderRadarDist",
        "B": "B_GuiderRadarAngle",
        "C": "C_PlaneINS",
        "D": "D_MissileINS",
        "E": "E_FormationGeometry",
        "F": "F_DatalinkDelay",
        "G": "G_TransferAlignErr"
    }

    levels_config = {}
    if fixed_levels_config is None:
        fixed_levels_config = {}

    for f in factors:
        if f in fixed_levels_config and fixed_levels_config[f] is not None:
            levels_config[f] = [fixed_levels_config[f]]
        else:
            levels_config[f] = list(GLOBAL_ERROR_LEVELS[factor_mapping[f]].keys())

    # 全排列组合
    combinations = list(itertools.product(
        levels_config["A"], levels_config["B"], levels_config["C"],
        levels_config["D"], levels_config["E"], levels_config["F"], levels_config["G"]
    ))

    total_combinations = len(combinations)
    print(f"全因子实验：共计 {total_combinations} 组水平组合，每组组合将执行 {num_simulations} 次蒙特卡洛仿真。")

    pool = mp.Pool(processes=min(32, (os.cpu_count() or 1) * 2))

    excel_data_rows = []

    try:
        with tqdm(total=total_combinations, desc="正在仿真各因子组合") as pbar:
            for idx, combo in enumerate(combinations):
                factor_dict = {
                    "A": combo[0], "B": combo[1], "C": combo[2], "D": combo[3],
                    "E": combo[4], "F": combo[5], "G": combo[6]
                }

                args_list = []
                base_seed = int(time.time() * 1000) % 1000000
                for i in range(num_simulations):
                    args_list.append((factor_dict, dt, base_seed + i))

                results = pool.map(run_single_simulation, args_list)

                acq_count = sum(r[0] for r in results)
                p_acq = (acq_count / num_simulations) * 100.0

                # 提取计算成功的位移与角度误差数据
                valid_dy = [r[2] for r in results if not np.isnan(r[2])]
                valid_dz = [r[3] for r in results if not np.isnan(r[3])]
                valid_daz = [r[4] for r in results if not np.isnan(r[4])]
                valid_del = [r[5] for r in results if not np.isnan(r[5])]

                mean_dy = np.mean(valid_dy) if valid_dy else np.nan
                std_dy = np.std(valid_dy, ddof=1) if len(valid_dy) > 1 else 0.0
                mean_dz = np.mean(valid_dz) if valid_dz else np.nan
                std_dz = np.std(valid_dz, ddof=1) if len(valid_dz) > 1 else 0.0

                mean_daz = np.mean(valid_daz) if valid_daz else np.nan
                std_daz = np.std(valid_daz, ddof=1) if len(valid_daz) > 1 else 0.0
                mean_del = np.mean(valid_del) if valid_del else np.nan
                std_del = np.std(valid_del, ddof=1) if len(valid_del) > 1 else 0.0

                excel_data_rows.append([
                    combo[0], combo[1], combo[2], combo[3], combo[4], combo[5], combo[6],
                    round(p_acq, 2),
                    round(mean_dy, 4) if not np.isnan(mean_dy) else np.nan,
                    round(std_dy, 4),
                    round(mean_dz, 4) if not np.isnan(mean_dz) else np.nan,
                    round(std_dz, 4),
                    round(mean_daz, 4) if not np.isnan(mean_daz) else np.nan,
                    round(std_daz, 4),
                    round(mean_del, 4) if not np.isnan(mean_del) else np.nan,
                    round(std_del, 4),
                    num_simulations
                ])
                pbar.update(1)

        # 保存为 Excel 文件
        columns = ["A_GuiderRadarDist", "B_GuiderRadarAngle", "C_PlaneINS", "D_MissileINS",
                   "E_FormationGeometry", "F_DatalinkDelay", "G_TransferAlignErr",
                   "Acquisition_Prob(%)",
                   "Mean_dy(m)", "Std_dy(m)", "Mean_dz(m)", "Std_dz(m)",
                   "Mean_daz(deg)", "Std_daz(deg)", "Mean_del(deg)", "Std_del(deg)",
                   "Simulations"]
        df = pd.DataFrame(excel_data_rows, columns=columns)
        df.to_excel(xlsx_filename, index=False)

        # 筛选满足截获概率要求的数据并保存为另一个Excel文件
        filtered_filename = os.path.join(save_dir, f"ErrorAllocation_results_filtered_{ts}.xlsx")
        df_filtered = df[df["Acquisition_Prob(%)"] >= acq_prob_threshold]
        df_filtered.to_excel(filtered_filename, index=False)

    finally:
        pool.close()
        pool.join()

    print(f"全因子实验完成，所有结果已成功保存至 {xlsx_filename}")
    print(f"一共有 {len(df_filtered)} 组满足精度要求的水平组合！")
    print(f"满足精度的结果（截获概率>={acq_prob_threshold}%）已保存至 {filtered_filename}")

if __name__ == "__main__":
    mp.freeze_support()
    # None 代表该因子采用 1,2,3 全水平变化，使用固定值（1、2、3）取消某个因子的循环
    # A:制导机雷达测距精度, B:制导机雷达测角精度, C:载机INS精度, D:导弹INS精度, E:相对态势, F:数据链时延, G:传递对准误差失准角
    user_fixed_config = {
        "A": 1,
        "B": None,
        "C": None,
        "D": 2,
        "E": None,
        "F": None,
        "G": 2
    }
    print("开始运行全因子误差分配仿真...")
    run_full_factorial_experiment(fixed_levels_config=user_fixed_config, num_simulations=2500, dt=0.1)
