import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
import sys
import threading
import time
import multiprocessing as mp
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import seaborn as sns
from datetime import datetime
import os

# 将项目根目录加入 Python 搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import ObjectState, Maneuver, DynamicManeuver
from src.plane import Plane
from src.missile import Missile
from src.sensors import INSErrorModel, RadarErrorModel
from scipy.stats import norm
import random

# 设置绘图字体，防止中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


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

    dt = p["【仿真控制参数】_仿真步长"] # 仿真参数设置的积分步长
    current_dt = 1.0    # 杀伤链"FIND"阶段初始仿真步长

    # 传感器参数配置
    plane_ins_params = {
        "init_pos_err": p["【误差因素】机载惯导精度_初始对准位置标准差 σ(m)"],
        "init_vel_err": p["【误差因素】机载惯导精度_初始对准速度标准差 σ(m/s)"],
        "init_angle_err_deg": p["【误差因素】机载惯导精度_初始对准姿态标准差 σ(°)"],
        "bias_acc": p["【误差因素】机载惯导精度_加速度计常值漂移(m/s²)"],
        "noise_acc": p["【误差因素】机载惯导精度_加速度计噪声(m/s²)"],
        "scale_acc": p["【误差因素】机载惯导精度_加速度计标度因数误差(ppm)"] * 1e-6,
        "bias_gyro_deg": p["【误差因素】机载惯导精度_陀螺仪常值漂移(°/s)"],
        "noise_gyro_deg": p["【误差因素】机载惯导精度_陀螺仪噪声(°/s)"],
        "scale_gyro": p["【误差因素】机载惯导精度_陀螺仪标度因数误差(ppm)"] * 1e-6
    }
    missile_ins_params = {
        "bias_acc": p["【误差因素】弹载惯导精度_加速度计常值漂移(m/s²)"],
        "noise_acc": p["【误差因素】弹载惯导精度_加速度计噪声(m/s²)"],
        "scale_acc": p["【误差因素】弹载惯导精度_加速度计标度因数误差(ppm)"] * 1e-6,
        "bias_gyro_deg": p["【误差因素】弹载惯导精度_陀螺仪常值漂移(°/s)"],
        "noise_gyro_deg": p["【误差因素】弹载惯导精度_陀螺仪噪声(°/s)"],
        "scale_gyro": p["【误差因素】弹载惯导精度_陀螺仪标度因数误差(ppm)"] * 1e-6
    }
    radar_params = {
        "sigma_r": p["【误差因素】制导机雷达精度_测距误差 σ_r(m)"],
        "sigma_az_deg": p["【误差因素】制导机雷达精度_测角误差 σ_az(°)"],
        "sigma_el_deg": p["【误差因素】制导机雷达精度_测角误差 σ_az(°)"],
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
                   time_step=current_dt, role="GUIDER", datalink_delay=p["【误差因素】数据链性能_数据链通信时延 Delay(s)"], datalink_update=p["【误差因素】数据链性能_数据链更新周期 D(s)"])

    launcher = Plane(ObjectState(p["【初始态势参数】发射机_X(m)"], p["【初始态势参数】发射机_Y(m)"],
                                 p["【初始态势参数】发射机_Z(m)"], p["【初始态势参数】发射机_V(m/s)"], 0, 0),
                     time_step=current_dt, role="LAUNCHER")


    detector.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params),
                         radar_model=RadarErrorModel(**coarse_radar_params))
    guider.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params),
                       radar_model=RadarErrorModel(**radar_params))
    launcher.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params))

    missile = None
    t = 0.0 # 当前仿真时间
    t_engage = 0.0 # 交战时间
    MAX_GLOBAL_TIME = 500.0 # 最大仿真时间
    kill_chain_state = "FIND"   # 杀伤链初始状态
    t_flight = np.nan
    phase_offset = np.random.uniform(0, 10.0)

    acq_flag = False # 导弹对目标中末交接时刻截获标志
    dx, dy, dz = np.nan, np.nan, np.nan
    dist_guider_target = np.nan
    d_az, d_el = np.nan, np.nan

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

            assert detector.datalink is not None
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
                                                           sigma_omega_deg=p["【误差因素】导弹初始传递对准_失准角 σ_align(角分)"] / 60.0)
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

            assert missile is not None
            assert guider.datalink is not None
            datalink_pkg = guider.datalink.get_latest_delayed_info(t)
            assert datalink_pkg is not None
            missile.update_guidance_info(true_target_obj=target, current_time=t,
                                         datalink_package=datalink_pkg)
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
                        
                        true_mt_dist = np.linalg.norm(t_pos - m_pos) # 当前的真实弹目距离
                        d_az = np.rad2deg(np.arcsin(dy / true_mt_dist)) if true_mt_dist > 1e-6 else 0.0
                        d_el = np.rad2deg(np.arcsin(dz / true_mt_dist)) if true_mt_dist > 1e-6 else 0.0

                    if missile.guidance_phase == "TERMINAL":
                        acq_flag = True
                break
        t += current_dt

    avg_v = np.mean(missile_v_list) if missile_v_list else 0.0
    avg_n = np.mean(missile_n_list) if missile_n_list else 0.0

    return acq_flag, dx, dy, dz, t_flight, avg_v, avg_n, dist_guider_target, d_az, d_el, kill_chain_state



def run_single_simulation_single_aircraft(args: tuple):
    """
    运行单次蒙特卡洛仿真任务（单机制导模式）。

    :param args: 包含参数和随机种子的元组。
    :return: 包含截获标志、位移误差(X,Y,Z)和有效飞行时间的元组。
    :rtype: tuple
    """
    p, seed = args
    if seed is not None:
        np.random.seed(int(seed))

    dt = p["【仿真控制参数】_仿真步长"]
    current_dt = 1.0

    # 传感器参数配置
    plane_ins_params = {
        "init_pos_err": p["【误差因素】机载惯导精度_初始对准位置标准差 σ(m)"],
        "init_vel_err": p["【误差因素】机载惯导精度_初始对准速度标准差 σ(m/s)"],
        "init_angle_err_deg": p["【误差因素】机载惯导精度_初始对准姿态标准差 σ(°)"],
        "bias_acc": p["【误差因素】机载惯导精度_加速度计常值漂移(m/s²)"],
        "noise_acc": p["【误差因素】机载惯导精度_加速度计噪声(m/s²)"],
        "scale_acc": p["【误差因素】机载惯导精度_加速度计标度因数误差(ppm)"] * 1e-6,
        "bias_gyro_deg": p["【误差因素】机载惯导精度_陀螺仪常值漂移(°/s)"],
        "noise_gyro_deg": p["【误差因素】机载惯导精度_陀螺仪噪声(°/s)"],
        "scale_gyro": p["【误差因素】机载惯导精度_陀螺仪标度因数误差(ppm)"] * 1e-6
    }
    missile_ins_params = {
        "bias_acc": p["【误差因素】弹载惯导精度_加速度计常值漂移(m/s²)"],
        "noise_acc": p["【误差因素】弹载惯导精度_加速度计噪声(m/s²)"],
        "scale_acc": p["【误差因素】弹载惯导精度_加速度计标度因数误差(ppm)"] * 1e-6,
        "bias_gyro_deg": p["【误差因素】弹载惯导精度_陀螺仪常值漂移(°/s)"],
        "noise_gyro_deg": p["【误差因素】弹载惯导精度_陀螺仪噪声(°/s)"],
        "scale_gyro": p["【误差因素】弹载惯导精度_陀螺仪标度因数误差(ppm)"] * 1e-6
    }
    radar_params = {
        "sigma_r": p["【误差因素】制导机雷达精度_测距误差 σ_r(m)"],
        "sigma_az_deg": p["【误差因素】制导机雷达精度_测角误差 σ_az(°)"],
        "sigma_el_deg": p["【误差因素】制导机雷达精度_测角误差 σ_az(°)"],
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

    # 创建发射机（虚拟单位，仅用于导弹发射和传递对准）
    launcher = Plane(ObjectState(p["【初始态势参数】发射机_X(m)"], p["【初始态势参数】发射机_Y(m)"],
                                 p["【初始态势参数】发射机_Z(m)"], p["【初始态势参数】发射机_V(m/s)"], 0, 0),
                     time_step=current_dt, role="LAUNCHER")
    # 创建制导机（真实飞机，初始态势与发射机相同）
    guider = Plane(ObjectState(p["【初始态势参数】发射机_X(m)"], p["【初始态势参数】发射机_Y(m)"],
                               p["【初始态势参数】发射机_Z(m)"], p["【初始态势参数】发射机_V(m/s)"], 0, 0),
                   time_step=current_dt, role="GUIDER",
                   datalink_delay=p["【误差因素】数据链性能_数据链通信时延 Delay(s)"],
                   datalink_update=p["【误差因素】数据链性能_数据链更新周期 D(s)"])

    # 设置传感器：制导机拥有完整传感器，发射机仅共享惯导模型
    launcher.datalink = guider.datalink
    guider_ins = INSErrorModel(time_step=current_dt, **plane_ins_params)
    guider_radar = RadarErrorModel(**radar_params)
    guider.set_sensors(ins_model=guider_ins, radar_model=guider_radar)
    launcher.set_sensors(ins_model=guider_ins)   # 共享同一个 INS 对象，保证传递对准一致性

    detector.set_sensors(ins_model=INSErrorModel(time_step=current_dt, **plane_ins_params),
                         radar_model=RadarErrorModel(**coarse_radar_params))

    missile = None
    t = 0.0
    MAX_GLOBAL_TIME = 500.0
    kill_chain_state = "FIND"
    t_flight = np.nan

    acq_flag = False
    dx, dy, dz = np.nan, np.nan, np.nan
    dist_guider_target = np.nan
    d_az, d_el = np.nan, np.nan

    missile_v_list = []
    missile_n_list = []
    last_theta = None
    last_phi = None

    def copy_guider_to_launcher():
        launcher.x, launcher.y, launcher.z = guider.x, guider.y, guider.z
        launcher.v = guider.v
        launcher.theta = guider.theta
        launcher.phi = guider.phi
        # 同步惯导估计状态，保证发射距离计算使用最新位置
        launcher.hat_state = np.array([launcher.x, launcher.y, launcher.z,
                                       launcher.v, launcher.theta, launcher.phi])

    while t < MAX_GLOBAL_TIME:
        if kill_chain_state == "FIND":
            detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            guider.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            copy_guider_to_launcher()
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

            if detector.is_target_detected(target):
                detector.update_datalink(t, target)
                kill_chain_state = "FIX"

        elif kill_chain_state == "FIX":
            detector.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)

            assert detector.datalink is not None
            rough_pkg = detector.datalink.get_latest_delayed_info(t)
            if rough_pkg is not None:
                tgt_state = ObjectState(x=rough_pkg.target_state[0], y=rough_pkg.target_state[1],
                                        z=rough_pkg.target_state[2], v=0, theta=0, phi=0)
                guider.dynamic(DynamicManeuver.pure_pursuit(guider, tgt_state))
                copy_guider_to_launcher()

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
                copy_guider_to_launcher()

        elif kill_chain_state in ["TRACK", "TARGET"]:
            target.dynamic(Maneuver.UNIFORM_STRAIGHT.value)
            guider.dynamic(DynamicManeuver.pure_pursuit(guider, target))
            copy_guider_to_launcher()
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
                                                           sigma_omega_deg=p["【误差因素】导弹初始传递对准_失准角 σ_align(角分)"] / 60.0)
                kill_chain_state = "ENGAGE"
                t_engage = t

        elif kill_chain_state in ["ENGAGE", "ASSESS"]:
            target.dynamic(Maneuver.UNIFORM_LEFT.value)
            guider.dynamic(DynamicManeuver.pure_pursuit(guider, target))
            copy_guider_to_launcher()
            guider.update_datalink(t, target)

            assert missile is not None
            assert guider.datalink is not None
            datalink_pkg = guider.datalink.get_latest_delayed_info(t)
            assert datalink_pkg is not None
            missile.update_guidance_info(true_target_obj=target, current_time=t,
                                         datalink_package=datalink_pkg)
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

            if missile.guidance_phase == "TERMINAL" or missile.status in ["HIT", "MISS_FOV", "MISS_ENERGY", "CRASH"]:
                if missile.guidance_phase == "TERMINAL" or missile.status == "MISS_FOV":
                    if missile.last_capture_measured_target and missile.last_capture_true_target:
                        t_flight = missile.t_work_sum
                        dist_guider_target = np.linalg.norm(
                            np.array([guider.x, guider.y, guider.z]) - np.array([target.x, target.y, target.z]))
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

    avg_v = np.mean(missile_v_list) if missile_v_list else 0.0
    avg_n = np.mean(missile_n_list) if missile_n_list else 0.0

    return acq_flag, dx, dy, dz, t_flight, avg_v, avg_n, dist_guider_target, d_az, d_el, kill_chain_state


# 2. GUI 主应用类
class PrecisionEvalApp:
    def __init__(self, root):
        """
        初始化应用程序GUI实例。

        :param root: Tkinter 根窗口对象。
        :type root: tkinter.Tk
        """
        self.root = root
        self.root.title("编队协同空战杀伤链精度评估系统")
        self.root.geometry("1200x900")
        self.is_running = False # 仿真运行状态标志
        self.is_paused = False  # 仿真暂停状态标志
        self.sim_thread = None  #  仿真线程对象
        self.mc_results = [] #  蒙特卡洛仿真结果列表，每个元素为 (acq_flag, dx, dy, dz, t_flight) 的元组
        self.show_3sigma = False
        self._build_ui() #  构建用户界面
        
        self._init_default_values() # 初始化默认仿真参数值
        self.sens_param_combo['values'] = list(self.entries.keys())
        if len(self.entries) > 0:
            self.sens_param_combo.set(list(self.entries.keys())[0])

        self.start_time_mc = 0 #  蒙特卡洛仿真开始时间戳

    def _build_ui(self):
        """
        构建用户界面组件。
        """
        self.paned = ttk.PanedWindow(self.root, orient=tk.HORIZONTAL)
        self.paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # ---- 左侧面板（参数输入区） ----
        left_outer_frame = ttk.Frame(self.paned)
        self.paned.add(left_outer_frame, weight=0)

        # 拆分为上方滚动区和下方固定控制区
        params_container = ttk.Frame(left_outer_frame)
        params_container.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        
        self.bottom_control_frame = ttk.Frame(left_outer_frame)
        self.bottom_control_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=5)

        canvas = tk.Canvas(params_container, width=280)
        scrollbar = ttk.Scrollbar(params_container, orient="vertical", command=canvas.yview)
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
            "【初始态势参数】发射机": ["X(m)", "Y(m)", "Z(m)", "V(m/s)"],
            "【初始态势参数】敌机(目标)": ["X(m)", "Y(m)", "Z(m)", "V(m/s)", "Theta(°)", "Phi(°)"],
            "【误差因素】制导机雷达精度": ["测距误差 σ_r(m)", "测角误差 σ_az(°)"],
            "【误差因素】机载惯导精度": ["初始对准位置标准差 σ(m)", "初始对准速度标准差 σ(m/s)", "初始对准姿态标准差 σ(°)", "加速度计常值漂移(m/s²)", "加速度计噪声(m/s²)",
                                      "加速度计标度因数误差(ppm)", "陀螺仪常值漂移(°/s)", "陀螺仪噪声(°/s)", "陀螺仪标度因数误差(ppm)"],
            "【误差因素】弹载惯导精度": ["加速度计常值漂移(m/s²)", "加速度计噪声(m/s²)",
                                      "加速度计标度因数误差(ppm)", "陀螺仪常值漂移(°/s)", "陀螺仪噪声(°/s)", "陀螺仪标度因数误差(ppm)"],
            "【误差因素】数据链性能": ["数据链通信时延 Delay(s)", "数据链更新周期 D(s)"],
            "【误差因素】导弹初始传递对准": ["失准角 σ_align(角分)"],
            "【仿真控制参数】": ["仿真步长", "初始仿真次数", "最大仿真次数", "置信水平(%)", "容许相对误差"]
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
        control_frame = ttk.Frame(self.bottom_control_frame)
        control_frame.pack(pady=5)
        
        # 灵敏度测试控制选项
        sensitivity_frame = ttk.LabelFrame(self.bottom_control_frame, text="灵敏度测试开关")
        sensitivity_frame.pack(fill=tk.X, padx=5, pady=5)
        
        self.sens_var = tk.BooleanVar(value=False)
        self.chk_sens = ttk.Checkbutton(sensitivity_frame, text="开启灵敏度测试", variable=self.sens_var, command=self.on_sens_toggle)
        self.chk_sens.pack(side=tk.LEFT, padx=5)
        
        self.sens_param_combo = ttk.Combobox(sensitivity_frame, state="disabled", width=25)
        self.sens_param_combo.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(sensitivity_frame, text="单步(%):").pack(side=tk.LEFT)
        self.ent_sens_step = ttk.Entry(sensitivity_frame, width=5, state="disabled")
        self.ent_sens_step.insert(0, "10")
        self.ent_sens_step.pack(side=tk.LEFT, padx=2)
        
        ttk.Label(sensitivity_frame, text="总步长(%):").pack(side=tk.LEFT)
        self.ent_sens_total = ttk.Entry(sensitivity_frame, width=5, state="disabled")
        self.ent_sens_total.insert(0, "100")
        self.ent_sens_total.pack(side=tk.LEFT, padx=2)
        
        self.btn_start = ttk.Button(control_frame, text="开始仿真", command=self.on_start)

        self.btn_start.pack(side=tk.LEFT, padx=5)
        self.btn_pause = ttk.Button(control_frame, text="暂停", command=self.on_pause, state=tk.DISABLED)
        self.btn_pause.pack(side=tk.LEFT, padx=5)
        self.btn_stop = ttk.Button(control_frame, text="停止", command=self.on_stop, state=tk.DISABLED)
        self.btn_stop.pack(side=tk.LEFT, padx=5)

        self.plot_mode = tk.StringVar(value="position") # 默认为位置散点图

        # 进度条及进度文本
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.bottom_control_frame, variable=self.progress_var, maximum=100)
        self.progress_bar.pack(fill=tk.X, padx=10, pady=5)
        self.lbl_progress = ttk.Label(self.bottom_control_frame, text="准备就绪")
        self.lbl_progress.pack(pady=(0, 5))

        
        # ---- 右侧面板（结果展示区） ----
        right_frame = ttk.Frame(self.paned)
        self.paned.add(right_frame, weight=4)

        # 结果切换栏
        res_ctrl = ttk.Frame(right_frame)
        res_ctrl.pack(fill=tk.X, pady=2)
        
        # 结果参数展示下拉框（灵敏度选择不同倍率的结果）
        ttk.Label(res_ctrl, text="灵敏度倍率:").pack(side=tk.LEFT, padx=5)
        self.result_factor_combo = ttk.Combobox(res_ctrl, state="readonly", width=8)
        self.result_factor_combo.pack(side=tk.LEFT, padx=5)
        self.result_factor_combo.bind("<<ComboboxSelected>>", self.on_result_factor_change)

        self.display_mode = tk.StringVar(value="cooperative")
        r1 = ttk.Radiobutton(res_ctrl, text="协同仿真", variable=self.display_mode, value="cooperative", command=self.on_display_mode_change)
        r1.pack(side=tk.LEFT, padx=10)
        r2 = ttk.Radiobutton(res_ctrl, text="单机仿真", variable=self.display_mode, value="single", command=self.on_display_mode_change)
        r2.pack(side=tk.LEFT, padx=10)

        # MC结果与3D图

        frame_mc = ttk.LabelFrame(right_frame, text="蒙特卡洛法仿真结果")
        frame_mc.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        # 数值结果显示文本框
        self.txt_mc = tk.Text(frame_mc, height=8, font=("Consolas", 10))
        self.txt_mc.pack(fill=tk.X, padx=5, pady=5) # 横向填充，固定高度

        self.fig = Figure(figsize=(6, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=frame_mc)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        btn_frame = ttk.Frame(frame_mc)
        btn_frame.pack(pady=5)

        self.btn_plot_pos_scatter = ttk.Button(btn_frame, text="位置误差散点图", command=lambda: self.on_switch_plot("pos_scatter"), state=tk.DISABLED)
        self.btn_plot_pos_scatter.pack(side=tk.LEFT, padx=5)

        self.btn_plot_ang_scatter = ttk.Button(btn_frame, text="角度误差散点图", command=lambda: self.on_switch_plot("ang_scatter"), state=tk.DISABLED)
        self.btn_plot_ang_scatter.pack(side=tk.LEFT, padx=5)

        self.btn_plot_pos_hist = ttk.Button(btn_frame, text="位置误差概率密度图", command=lambda: self.on_switch_plot("pos_hist"), state=tk.DISABLED)
        self.btn_plot_pos_hist.pack(side=tk.LEFT, padx=5)

        self.btn_plot_ang_hist = ttk.Button(btn_frame, text="角度误差概率密度图", command=lambda: self.on_switch_plot("ang_hist"), state=tk.DISABLED)
        self.btn_plot_ang_hist.pack(side=tk.LEFT, padx=5)

        self.btn_toggle_3sigma = ttk.Button(btn_frame, text="显示3σ误差范围", command=self.on_toggle_3sigma, state=tk.DISABLED)
        self.btn_toggle_3sigma.pack(side=tk.LEFT, padx=5)

        self.btn_save_plot = ttk.Button(btn_frame, text="保存所有图像", command=self.on_save_plot, state=tk.DISABLED)
        self.btn_save_plot.pack(side=tk.LEFT, padx=5)

    def _init_default_values(self):
        """
        为所有 UI 输入框初始化默认仿真参数值。
        """
        defaults = {
            "【初始态势参数】预警机(探测)_X(m)": "-100000", "【初始态势参数】预警机(探测)_Y(m)": "0",
            "【初始态势参数】预警机(探测)_Z(m)": "-7000", "【初始态势参数】预警机(探测)_V(m/s)": "200",
            "【初始态势参数】无人机(制导)_X(m)": "5000", "【初始态势参数】无人机(制导)_Y(m)": "5000",
            "【初始态势参数】无人机(制导)_Z(m)": "-7000", "【初始态势参数】无人机(制导)_V(m/s)": "200",
            "【初始态势参数】发射机_X(m)": "0", "【初始态势参数】发射机_Y(m)": "0",
            "【初始态势参数】发射机_Z(m)": "-7000", "【初始态势参数】发射机_V(m/s)": "300",
            "【初始态势参数】敌机(目标)_X(m)": "30000", "【初始态势参数】敌机(目标)_Y(m)": "20000",
            "【初始态势参数】敌机(目标)_Z(m)": "-5000", "【初始态势参数】敌机(目标)_V(m/s)": "250",
            "【初始态势参数】敌机(目标)_Theta(°)": "0", "【初始态势参数】敌机(目标)_Phi(°)": "-120",
            "【误差因素】制导机雷达精度_测距误差 σ_r(m)": "20", "【误差因素】制导机雷达精度_测角误差 σ_az(°)": "0.1",
            "【误差因素】机载惯导精度_初始对准位置标准差 σ(m)": "20", "【误差因素】机载惯导精度_初始对准速度标准差 σ(m/s)": "2.0",
            "【误差因素】机载惯导精度_初始对准姿态标准差 σ(°)": "0.05",
            "【误差因素】机载惯导精度_加速度计常值漂移(m/s²)": "0.0003", "【误差因素】机载惯导精度_加速度计噪声(m/s²)": "0.0003",
            "【误差因素】机载惯导精度_加速度计标度因数误差(ppm)": "300",
            "【误差因素】机载惯导精度_陀螺仪常值漂移(°/s)": "0.0007", "【误差因素】机载惯导精度_陀螺仪噪声(°/s)": "0.0007",
            "【误差因素】机载惯导精度_陀螺仪标度因数误差(ppm)": "300",
            "【误差因素】弹载惯导精度_加速度计常值漂移(m/s²)": "0.0003", "【误差因素】弹载惯导精度_加速度计噪声(m/s²)": "0.0003",
            "【误差因素】弹载惯导精度_加速度计标度因数误差(ppm)": "300",
            "【误差因素】弹载惯导精度_陀螺仪常值漂移(°/s)": "0.0007", "【误差因素】弹载惯导精度_陀螺仪噪声(°/s)": "0.0007",
            "【误差因素】弹载惯导精度_陀螺仪标度因数误差(ppm)": "300",
            "【误差因素】数据链性能_数据链通信时延 Delay(s)": "1.0", "【误差因素】数据链性能_数据链更新周期 D(s)": "0.1",
            "【误差因素】导弹初始传递对准_失准角 σ_align(角分)": "6",
            "【仿真控制参数】_仿真步长": "0.1", "【仿真控制参数】_初始仿真次数": "300",
            "【仿真控制参数】_最大仿真次数": "10000", "【仿真控制参数】_置信水平(%)": "95",
            "【仿真控制参数】_容许相对误差": "0.005"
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
        p = self._get_params()
        if p is None: return

        self.btn_start.config(state=tk.DISABLED)
        self.btn_pause.config(state=tk.NORMAL, text="暂停")
        self.btn_stop.config(state=tk.NORMAL)
        self.btn_save_plot.config(state=tk.DISABLED)

        self.is_running = True
        self.is_paused = False

        self.batch_results = {"cooperative": {}, "single": {}}
        self.start_time_mc = time.time()
        
        # Parse sensitivity
        factors = [1.0]
        self.sens_param = None
        if self.sens_var.get():
            self.sens_param = self.sens_param_combo.get()
            try:
                step = float(self.ent_sens_step.get()) / 100.0
                total = float(self.ent_sens_total.get()) / 100.0
                num_steps = int(total / step) + 1
                factors = [1.0 + i * step for i in range(num_steps)]
            except ValueError:
                messagebox.showerror("输入错误", "灵敏度参数格式错误")
                self._reset_buttons()
                return
                
        self.factors_to_run = factors
        self.result_factor_combo['values'] = [f"{f:.2f}" for f in factors]
        if factors:
            self.result_factor_combo.set(f"{factors[0]:.2f}")

        self.sim_thread = threading.Thread(target=self.run_batch_loop, args=(p,))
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

    # ==========================================
    # 多进程调度与 UI 更新
    # ==========================================
    def run_batch_loop(self, p_base:dict):
        N0 = int(p_base["【仿真控制参数】_初始仿真次数"])
        N_max = int(p_base["【仿真控制参数】_最大仿真次数"])
        conf_level = p_base["【仿真控制参数】_置信水平(%)"] / 100.0
        rel_err = p_base["【仿真控制参数】_容许相对误差"]
        z_val = norm.ppf((1 + conf_level) / 2)
        
        self.current_factor_idx = 0
        total_tasks = len(self.factors_to_run) * 2 # coop + single
        tasks_completed = 0
        
        max_workers = min(32, (os.cpu_count() or 1) * 2)
        pool = mp.Pool(processes=max_workers)
        
        import copy
        
        for f_idx, factor in enumerate(self.factors_to_run):
            if not self.is_running: break
            p = copy.deepcopy(p_base)
            if self.sens_param:
                p[self.sens_param] *= factor
            
            for md, fn in [("cooperative", run_single_simulation), ("single", run_single_simulation_single_aircraft)]:
                if not self.is_running: break
            
                current_target_N = N0
                completed_N = 0
                async_results = []
                self.mc_results = []
                self.all_phases = []



                for i in range(current_target_N):
                    seed = random.randint(0, 2 ** 31 - 1)
                    async_results.append(pool.apply_async(fn, args=((p, seed),)))
                    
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
                    
                    completed_this_iter = False
                    i = 0
                    while i < len(async_results):
                        res = async_results[i]
                        if res.ready():
                            try:
                                acq, dx, dy, dz, t_flight, avg_v, avg_n, dist_guider_target, d_az, d_el, final_phase = res.get()
                                self.all_phases.append((acq, final_phase))
                                if not np.isnan(dx):
                                    self.mc_results.append((acq, dx, dy, dz, t_flight, avg_v, avg_n, dist_guider_target, d_az, d_el))
                            except Exception as e:
                                import traceback, datetime
                                with open("pool_error.log", "a") as f:
                                    f.write(f"[{datetime.datetime.now()}] Simulation error: {e}\n")
                                    traceback.print_exc(file=f)
                                    f.write("\n")
                                
                            async_results.pop(i)
                            completed_N += 1
                            completed_this_iter = True
                            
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
                                                seed = int(time.time() * 1000) % 1000000 + j + hash(md)
                                                async_results.append(pool.apply_async(fn, args=((p, seed),)))
                        else:
                            i += 1
                            
                    if completed_this_iter:
                        prog = completed_N / current_target_N * 100
                        md_text = "协同" if md == "cooperative" else "单机"
                        self.root.after(0, self._update_progress_string, prog, completed_N, current_target_N, f"倍率 {factor:.2f} {md_text}仿真")
                    else:
                        time.sleep(0.05)
                        
                # save results to dict
                total_runs = len(self.all_phases)
                total_valid = len(self.mc_results)
                acq_count = sum(1 for r in self.mc_results if r[0])

                if not self.mc_results:
                    res_text = "所有仿真均未能到达末制导段，请检查参数设置。\n"
                    from collections import Counter
                    failed_phases = [phase for (acq, phase) in self.all_phases if not acq]
                    phase_counts = Counter(failed_phases)
                    res_text += f"\n==== 仿真终止时对应杀伤链阶段统计 ====\n"
                    for phase, count in phase_counts.items():
                        res_text += f"中止于 {phase} 阶段次数: {count} 次\n"
                    
                    self.batch_results[md][factor] = {
                        'text': res_text, 'dy': np.array([]), 'dz': np.array([]), 'daz': np.array([]), 'del': np.array([]), 'acq': np.array([])
                    }
                else:
                    acq_flags = np.array([r[0] for r in self.mc_results])
                    dy_arr = np.array([r[2] for r in self.mc_results])
                    dz_arr = np.array([r[3] for r in self.mc_results])
                    daz_arr = np.array([r[8] for r in self.mc_results])
                    del_arr = np.array([r[9] for r in self.mc_results])
                    
                    mean_dy, mean_dz = np.mean(dy_arr), np.mean(dz_arr)
                    std_dy, std_dz = np.std(dy_arr), np.std(dz_arr)
                    mean_daz, mean_del = np.mean(daz_arr), np.mean(del_arr)
                    std_daz, std_del = np.std(daz_arr, ddof=1), np.std(del_arr, ddof=1)
                    
                    res_text = f"测试倍率: {factor:.2f}\n"
                    res_text += f"模式: {'协同制导' if md=='cooperative' else '单机制导'}\n"
                    res_text += f"蒙特卡洛仿真次数: {total_runs} 次\n"
                    res_text += f"中末制导交接开机次数: {total_valid} 次\n"
                    res_text += f"截获成功次数: {acq_count} 次\n"
                    res_text += f"截获概率: {acq_count / total_valid * 100:.2f} %\n"
                    res_text += f"位置均值 - 方位: {mean_dy:.3f}m | 俯仰: {mean_dz:.3f}m\n"
                    res_text += f"位置标准差 - 方位: {std_dy:.3f}m | 俯仰: {std_dz:.3f}m\n"
                    res_text += f"角度均值 - 方位: {mean_daz:.3f}° | 俯仰: {mean_del:.3f}°\n"
                    res_text += f"角度标准差 - 方位: {std_daz:.3f}° | 俯仰: {std_del:.3f}°"
                    
                    self.batch_results[md][factor] = {
                        'text': res_text, 'dy': dy_arr, 'dz': dz_arr, 'daz': daz_arr, 'del': del_arr, 'acq': acq_flags
                    }

        pool.close()
        pool.join()
        
        self.root.after(0, self._finalize_simulation, p_base)

    def _update_progress_string(self, val:float, current:int, total:int, status:str):
        self.progress_var.set(val)
        self.lbl_progress.config(text=f"{status}... {current}/{total} 次")

    def _finalize_simulation(self, p_base):
        self.is_running = False
        self._reset_buttons()
        self.lbl_progress.config(text="仿真完成！")
        
        # log saving logic for batch
        os.makedirs("GUI_experiment_results", exist_ok=True)
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = f"GUI_experiment_results/CompareGUI_result_{timestamp}.log"
        try:
            with open(log_file, "w", encoding="utf-8") as f:
                f.write("==== 初始输入参数 ====\n")
                if p_base:
                    for k, v in p_base.items():
                        f.write(f"{k}: {v}\n")

                if self.sens_param:
                    f.write(f"\n==== 灵敏度测试开关: 开启 ====\n")
                    f.write(f"修改参数: {self.sens_param}\n")
                    
                f.write("\n==== 协同制导输出结果 ====\n")
                for fac in self.factors_to_run:
                    if fac in self.batch_results["cooperative"]:
                        f.write(self.batch_results["cooperative"][fac]['text'] + "\n\n")

                f.write("\n==== 单机制导输出结果 ====\n")
                for fac in self.factors_to_run:
                    if fac in self.batch_results["single"]:
                        f.write(self.batch_results["single"][fac]['text'] + "\n\n")
        except Exception as e:
            pass

        if len(self.factors_to_run) > 0:
            self._update_display(self.factors_to_run[-1])
            self.result_factor_combo.set(f"{self.factors_to_run[-1]:.2f}")


    def on_sens_toggle(self):
        state = "normal" if self.sens_var.get() else "disabled"
        self.sens_param_combo.config(state="readonly" if self.sens_var.get() else "disabled")
        self.ent_sens_step.config(state=state)
        self.ent_sens_total.config(state=state)

    def on_display_mode_change(self):
        factor = self.result_factor_combo.get()
        if factor:
            self._update_display(float(factor))

    def on_result_factor_change(self, event=None):
        factor = self.result_factor_combo.get()
        if factor:
            self._update_display(float(factor))

    def _update_display(self, factor):
        mode = self.display_mode.get()
        if not hasattr(self, 'batch_results'): return
        if factor not in self.batch_results[mode]: return
        
        res = self.batch_results[mode][factor]
        self.txt_mc.delete(1.0, tk.END)
        self.txt_mc.insert(tk.END, res['text'])
        
        self.cached_dy = res['dy']
        self.cached_dz = res['dz']
        self.cached_daz = res['daz']
        self.cached_del = res['del']
        self.cached_acq = res['acq']
        
        # update plot
        self.on_switch_plot(self.plot_mode.get())
        
        self.btn_save_plot.config(state=tk.NORMAL)
        self.btn_plot_pos_scatter.config(state=tk.NORMAL)
        self.btn_plot_ang_scatter.config(state=tk.NORMAL)
        self.btn_plot_pos_hist.config(state=tk.NORMAL)
        self.btn_plot_ang_hist.config(state=tk.NORMAL)
        self.btn_toggle_3sigma.config(state=tk.NORMAL)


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

    def on_switch_plot(self, mode):
        """视图切换操作"""
        self.plot_mode.set(mode)
        if mode == "pos_scatter":
            self._plot_2d_scatter(self.cached_dy, self.cached_dz, self.cached_acq)
            self.btn_toggle_3sigma.config(state=tk.NORMAL)
        elif mode == "ang_scatter":
            self._plot_angle_scatter(self.cached_daz, self.cached_del, self.cached_acq)
            self.btn_toggle_3sigma.config(state=tk.NORMAL)
        elif mode == "pos_hist":
            self._plot_pdf(self.cached_dy, self.cached_dz, "位置指向偏差", "Y_error (m)", "Z_error (m)")
            self.btn_toggle_3sigma.config(state=tk.DISABLED)
        elif mode == "ang_hist":
            self._plot_pdf(self.cached_daz, self.cached_del, "角度指向偏差", "ΔAz (°)", "ΔEl (°)")
            self.btn_toggle_3sigma.config(state=tk.DISABLED)

    def on_toggle_3sigma(self):
        """切换显示/隐藏3sigma误差范围"""
        self.show_3sigma = not getattr(self, 'show_3sigma', False)
        self.btn_toggle_3sigma.config(text="隐藏3σ误差范围" if self.show_3sigma else "显示3σ误差范围")
        self.on_switch_plot(self.plot_mode.get())

    def _plot_pdf(self, data1, data2, title_prefix, xlabel1, xlabel2):
        """绘制概率密度图"""
        self.fig.clear()

        ax1 = self.fig.add_subplot(121)
        if len(data1) > 1:
            sns.kdeplot(data1, ax=ax1, color='blue', fill=True, alpha=0.3)
            mu1, std1 = norm.fit(data1)

            # 画均值和+-3sigma竖线
            ax1.axvline(mu1, color='black', linestyle='--')
            ax1.axvline(mu1 + 3*std1, color='black', linestyle='--')
            ax1.axvline(mu1 - 3*std1, color='black', linestyle='--')

            ymin, ymax = ax1.get_ylim()
            y_pos = ymax * 0.97
            ax1.text(mu1, y_pos, f'μ={mu1:.2f}', color='black', ha='center', backgroundcolor='white')
            ax1.text(mu1 + 3*std1, y_pos, f'μ+3σ={mu1+3*std1:.2f}', color='black', ha='center', backgroundcolor='white')
            ax1.text(mu1 - 3*std1, y_pos, f'μ-3σ={mu1-3*std1:.2f}', color='black', ha='center', backgroundcolor='white')

        ax1.set_xlabel(xlabel1)
        ax1.set_ylabel("概率密度")
        ax1.set_title(f"{title_prefix} - {xlabel1.split(' ')[0]}")
        ax1.grid(True, linestyle=':', alpha=0.6)

        ax2 = self.fig.add_subplot(122)
        if len(data2) > 1:
            sns.kdeplot(data2, ax=ax2, color='red', fill=True, alpha=0.3)
            mu2, std2 = norm.fit(data2)

            # 画均值和+-3sigma竖线
            ax2.axvline(mu2, color='black', linestyle='--')
            ax2.axvline(mu2 + 3*std2, color='black', linestyle='--')
            ax2.axvline(mu2 - 3*std2, color='black', linestyle='--')

            ymin, ymax = ax2.get_ylim()
            y_pos = ymax * 0.97
            ax2.text(mu2, y_pos, f'μ={mu2:.2f}', color='black', ha='center', backgroundcolor='white')
            ax2.text(mu2 + 3*std2, y_pos, f'μ+3σ={mu2+3*std2:.2f}', color='black', ha='center', backgroundcolor='white')
            ax2.text(mu2 - 3*std2, y_pos, f'μ-3σ={mu2-3*std2:.2f}', color='black', ha='center', backgroundcolor='white')

        ax2.set_xlabel(xlabel2)
        ax2.set_ylabel("概率密度")
        ax2.set_title(f"{title_prefix} - {xlabel2.split(' ')[0]}")
        ax2.grid(True, linestyle=':', alpha=0.6)

        self.fig.tight_layout()
        self.canvas.draw()

    def _plot_angle_scatter(self, daz, del_arr, acq_flags):
        """绘制导引头视角下的角度误差二维散点图"""
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)

        # 确定坐标轴范围
        capture_radius = Missile.fov_max_deg
        max_data_val = max(np.max(np.abs(daz)), np.max(np.abs(del_arr))) if len(daz) > 0 else 0
        limit = max(capture_radius, max_data_val) * 1.2

        # 绘制散点
        # 真实目标原点
        self.ax.scatter([0], [0], color='red', s=100, marker='*', label="真实目标位置", zorder=5)

        # 分类绘制散点
        hit_idx = (acq_flags == True)
        self.ax.scatter(daz[hit_idx], del_arr[hit_idx], color='lime', alpha=0.6, s=15,
                        edgecolors='none', label=f"截获成功", zorder=3)

        miss_idx = (acq_flags == False)
        if np.any(miss_idx):
            self.ax.scatter(daz[miss_idx], del_arr[miss_idx], color='red', alpha=0.8, s=25,
                            marker='x', label=f"截获失败", zorder=4)

        # 绘制理论截获圆
        circle = Circle((0, 0), capture_radius, color='green', fill=False,
                            linestyle='--', linewidth=1.5, label=f"导引头视场 FOV", zorder=2)
        self.ax.add_artist(circle)

        # 绘制均值与3σ误差圆
        if getattr(self, "show_3sigma", False) and len(daz) > 0:
            mean_y, mean_z = np.mean(daz), np.mean(del_arr)
            std_eff = np.sqrt((np.std(daz)**2 + np.std(del_arr)**2) / 2.0)
            r_3sigma = 3 * std_eff
            circle3s = Circle((mean_y, mean_z), r_3sigma, color='orange', fill=False,
                            linestyle='--', linewidth=2.0, label=f"3σ误差范围", zorder=6)
            self.ax.add_artist(circle3s)
            self.ax.scatter([mean_y], [mean_z], color='orange', marker='+', s=100, label="误差均值中心", zorder=6)
            limit = max(limit, abs(mean_y) + r_3sigma, abs(mean_z) + r_3sigma)

        # 设置坐标轴
        self.ax.set_xlabel("视线方位角误差ΔAz(°)")
        self.ax.set_ylabel("视线俯仰角误差ΔEl(°)")
        self.ax.set_title("导引头指向角度偏差散点图")

        self.ax.set_xlim(-limit, limit)
        self.ax.set_ylim(-limit, limit)
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.grid(True, linestyle=':', alpha=0.6)
        self.ax.legend(loc='upper right', fontsize='small', framealpha=0.8)

        self.canvas.draw()

    def _plot_2d_scatter(self, dy, dz, acq_flags):
        """
        根据蒙特卡洛仿真输出的位移误差数据渲染绘制导引头视线系 2D 分布散点图。
        """
        self.fig.clear()
        self.ax = self.fig.add_subplot(111)

        # 确定坐标轴范围
        fov_rad = np.deg2rad(Missile.fov_max_deg)
        capture_radius = Missile.seeker_activation_distance * np.tan(fov_rad)
        max_data_val = max(np.max(np.abs(dy)), np.max(np.abs(dz))) if len(dy) > 0 else 0
        limit = max(capture_radius, max_data_val) * 1.2

        # 绘制散点
        # 真实目标原点
        self.ax.scatter([0], [0], color='red', s=100, marker='*', label="真实目标位置", zorder=5)

        # 分类绘制散点
        hit_idx = (acq_flags == True)
        self.ax.scatter(dy[hit_idx], dz[hit_idx], color='lime', alpha=0.6, s=15,
                        edgecolors='none', label=f"截获成功点", zorder=3)

        miss_idx = (acq_flags == False)
        if np.any(miss_idx):
            self.ax.scatter(dy[miss_idx], dz[miss_idx], color='red', alpha=0.8, s=25,
                            marker='x', label=f"截获失败点", zorder=4)

        # 绘制理论截获圆
        circle = Circle((0, 0), capture_radius, color='green', fill=False,
                            linestyle='--', linewidth=1.5, label=f"导引头理论截获范围", zorder=2)
        self.ax.add_artist(circle)

        # 绘制均值与3σ误差圆
        if getattr(self, "show_3sigma", False) and len(dy) > 0:
            mean_y, mean_z = np.mean(dy), np.mean(dz)
            std_eff = np.sqrt((np.std(dy)**2 + np.std(dz)**2) / 2.0)
            r_3sigma = 3 * std_eff
            circle3s = Circle((mean_y, mean_z), r_3sigma, color='orange', fill=False,
                            linestyle='--', linewidth=2.0, label=f"3σ误差范围", zorder=6)
            self.ax.add_artist(circle3s)
            self.ax.scatter([mean_y], [mean_z], color='orange', marker='+', s=100, label="误差均值中心", zorder=6)
            limit = max(limit, abs(mean_y) + r_3sigma, abs(mean_z) + r_3sigma)

        # 设置坐标轴和比例尺
        self.ax.set_xlabel("视线方位误差 Y_error (m)")
        self.ax.set_ylabel("视线俯仰误差 Z_error (m)")
        self.ax.set_title("导引头位置指向偏差散点图")

        # 统一设置 X 和 Y 的范围，确保图表始终以原点为中心且不越界
        self.ax.set_xlim(-limit, limit)
        self.ax.set_ylim(-limit, limit)

        # 使用 'box' 模式强制保持 1:1 比例，且不会因为窗口拉伸导致点被裁切
        self.ax.set_aspect('equal', adjustable='box')

        self.ax.grid(True, linestyle=':', alpha=0.6)
        self.ax.legend(loc='upper right', fontsize='small', framealpha=0.8)

        self.canvas.draw()

    def on_save_plot(self):
        """
        一次性保存所有图像到目标文件夹中。
        """
        initial_dir = os.path.join(os.getcwd(), "GUI_experiment_results")
        os.makedirs(initial_dir, exist_ok=True)

        save_dir = filedialog.askdirectory(
            initialdir=initial_dir,
            title="选择保存所有图像的文件夹"
        )

        if save_dir:
            try:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                # 记住当前处于哪个图表模式，稍后恢复
                current_mode = self.plot_mode.get()
                current_3sigma = getattr(self, "show_3sigma", False)

                # 图1: 位置散点图
                self.show_3sigma = current_3sigma
                self._plot_2d_scatter(self.cached_dy, self.cached_dz, self.cached_acq)
                self.fig.savefig(os.path.join(save_dir, f"pos_scatter_{timestamp}.png"), dpi=300, bbox_inches='tight')

                # 图2: 角度散点图
                self.show_3sigma = current_3sigma
                self._plot_angle_scatter(self.cached_daz, self.cached_del, self.cached_acq)
                self.fig.savefig(os.path.join(save_dir, f"ang_scatter_{timestamp}.png"), dpi=300, bbox_inches='tight')

                # 图3: 位置直方图
                self._plot_pdf(self.cached_dy, self.cached_dz, "位置指向偏差", "Y_error (m)", "Z_error (m)")
                self.fig.savefig(os.path.join(save_dir, f"pos_hist_{timestamp}.png"), dpi=300, bbox_inches='tight')

                # 图4: 角度直方图
                self._plot_pdf(self.cached_daz, self.cached_del, "角度指向偏差", "ΔAz (°)", "ΔEl (°)")
                self.fig.savefig(os.path.join(save_dir, f"ang_hist_{timestamp}.png"), dpi=300, bbox_inches='tight')

                # 恢复原视图
                self.show_3sigma = current_3sigma
                self.on_switch_plot(current_mode)

                messagebox.showinfo("保存成功", f"图像已成功保存至：\n{save_dir}")
            except Exception as e:
                messagebox.showerror("保存失败", f"保存图像时发生错误：\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = PrecisionEvalApp(root)
    root.mainloop()
