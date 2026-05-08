from enum import Enum
import numpy as np

class Maneuver(Enum):
    """
    飞机机动模式枚举类，值为 (nx, nz, mu)
    """
    """
    参数 (Args):
    controls (list/tuple/ndarray): 包含3个元素的控制指令数组，格式为 [nx, nz, mu]
        - nx (float): 切向过载 (Tangential load factor)。表示推力与阻力之差产生的加速度(单位:g)。
            nx = 0 为匀速，nx > 0 为加速，nx < 0 为减速。
        - nz (float): 法向过载 (Normal load factor)。表示升力产生的向心加速度(单位:g)。
            nz = 1 为维持平飞，nz > 1 为向后拉杆(抬头/转弯)，nz < 1 为向前压杆(俯冲)。
        - mu (float): 滚转角/倾斜角 (Bank angle)，单位为弧度(rad)。
    """
    # ---------------- 直线 ----------------
    UNIFORM_STRAIGHT = (0, 1, 0)
    ACCEL_STRAIGHT = (2, 1, 0)
    DECEL_STRAIGHT = (-1, 1, 0)

    # ---------------- 左转 ----------------
    UNIFORM_LEFT = (0, 6, np.arccos(1 / 6))
    ACCEL_LEFT = (2, 6, np.arccos(1 / 6))
    DECEL_LEFT = (-1, 6, np.arccos(1 / 6))

    # ---------------- 右转 ----------------
    UNIFORM_RIGHT = (0, 6, -np.arccos(1 / 6))
    ACCEL_RIGHT = (2, 6, -np.arccos(1 / 6))
    DECEL_RIGHT = (-1, 6, -np.arccos(1 / 6))

    # ---------------- 爬升 ----------------
    UNIFORM_CLIMB = (0, 6, 0)
    ACCEL_CLIMB = (2, 6, 0)
    DECEL_CLIMB = (-1, 6, 0)

    # ---------------- 俯冲 ----------------
    UNIFORM_DIVE = (0, 6, np.pi)
    ACCEL_DIVE = (2, 6, np.pi)
    DECEL_DIVE = (-1, 6, np.pi)

class DynamicManeuver:
    @staticmethod
    def snake(t:float, period=10.0, nz=6.0):
        """
        水平蛇形机动控制量生成。
        该方法用于生成周期性左右转弯的机动指令，模拟飞机在水平方向上的蛇形机动。
        :param t: 当前仿真时间（秒）
        :param period: 蛇形机动的完整周期时长（秒），默认10秒。
        :param nz: 机动过载（G），决定转弯半径，默认6G。
        :return: 控制指令三元组 (nx, nz, mu)：
                 nx=0（匀速），nz为指定过载，mu为左右交替的滚转角（弧度）。
                 在每个周期的前半段为左转，后半段为右转。
        """
        mu = np.arccos(1.0 / nz)
        nx = 0.0
        return (nx, nz, mu) if (t % period) < (period/2) else (nx, nz, -mu)

    @staticmethod
    def turn_to_heading(current_phi: float, target_phi: float, nz=6.0):
        """
        基于航向角反馈的转弯指令。加入了比例控制避免大步长过载振荡。
        :param current_phi: 飞机当前的航向角 (rad)
        :param target_phi: 期望到达的目标航向角 (rad)
        :param nz: 最大机动过载 (G)
        :return: (nx, nz_cmd, mu)
        """
        # 1. 计算航向角偏差，并归一化到 [-pi, pi]
        diff = target_phi - current_phi
        while diff > np.pi: diff -= 2 * np.pi
        while diff < -np.pi: diff += 2 * np.pi

        # 2. 设定一个0.5度的死区，到达目标航向角附近后平飞
        if abs(diff) < np.deg2rad(0.5):
            return 0.0, 1.0, 0.0  # 恢复平飞指令

        # 3. 比例控制缩小滚转角 (防止大步长引发振荡)
        mu_max = np.arccos(1.0 / nz)
        prop_band = np.deg2rad(10.0) # 偏差小于10度时开始平移减小滚转量

        if abs(diff) < prop_band:
            mu_val = (abs(diff) / prop_band) * mu_max
        else:
            mu_val = mu_max

        # 4. 根据偏差符号决定左转还是右转
        mu = mu_val if diff > 0 else -mu_val

        # 5. 动态计算当前的法向过载以完美平衡重力（nz = 1/cos(mu)）
        nz_cmd = 1.0 / np.cos(mu_val)

        return 0.0, nz_cmd, mu

    @staticmethod
    def pure_pursuit(current_state, target_state, nz=6.0):
        """
        纯追踪机动指令。
        使得飞机的速度矢量始终指向目标。
        :param current_state: 当前飞行器状态对象 (具有 x, y, phi 属性)
        :param target_state: 目标状态对象 (具有 x, y 属性)
        :param nz: 最大机动过载 (G)
        :return: 控制指令三元组 (nx, nz, mu)
        """
        dx = target_state.x - current_state.x
        dy = target_state.y - current_state.y
        target_phi = np.arctan2(dy, dx)
        return DynamicManeuver.turn_to_heading(current_state.phi, target_phi, nz)

# ==========================================
# 4 水平 (1, 2, 3, 4) x 7 因素 误差源定义
# A:制导机雷达测距精度, B:制导机雷达测角精度, C:载机INS精度, D:导弹INS精度, E:相对态势, F:数据链时延, G:传递对准误差失准角
# ==========================================
ERROR_LEVELS = {
    "A_GuiderRadarDist": {
        1: {"sigma_r": 50.0},
        2: {"sigma_r": 100.0},
        3: {"sigma_r": 150.0},
        4: {"sigma_r": 200.0}
    },
    "B_GuiderRadarAngle": {
        1: {"sigma_az_deg": 0.1, "sigma_el_deg": 0.1},
        2: {"sigma_az_deg": 0.2, "sigma_el_deg": 0.2},
        3: {"sigma_az_deg": 0.3, "sigma_el_deg": 0.3},
        4: {"sigma_az_deg": 0.4, "sigma_el_deg": 0.4}
    },
    "C_PlaneINS": {
        1: {"init_pos_err": 5.0, "init_vel_err": 0.2, "init_angle_err_deg": 0.02,
            "bias_acc": 0.001, "noise_acc": 0.002, "bias_gyro_deg": 0.0002, "noise_gyro_deg": 0.0005,
            "scale_acc": 50e-6, "scale_gyro": 50e-6},

        2: {"init_pos_err": 10.0, "init_vel_err": 0.5, "init_angle_err_deg": 0.05,
            "bias_acc": 0.002, "noise_acc": 0.003, "bias_gyro_deg": 0.0005, "noise_gyro_deg": 0.001,
            "scale_acc": 100e-6, "scale_gyro": 100e-6},

        3: {"init_pos_err": 20.0, "init_vel_err": 1.0, "init_angle_err_deg": 0.1,
            "bias_acc": 0.005, "noise_acc": 0.005, "bias_gyro_deg": 0.001, "noise_gyro_deg": 0.002,
            "scale_acc": 300e-6, "scale_gyro": 300e-6},

        4: {"init_pos_err": 30.0, "init_vel_err": 2.0, "init_angle_err_deg": 0.2,
            "bias_acc": 0.01, "noise_acc": 0.01, "bias_gyro_deg": 0.002, "noise_gyro_deg": 0.005,
            "scale_acc": 500e-6, "scale_gyro": 500e-6}
    },
    "D_MissileINS": {
        1: {"init_pos_err": 10.0, "init_vel_err": 0.5, "init_angle_err_deg": 0.05,
            "bias_acc": 0.002, "noise_acc": 0.003, "bias_gyro_deg": 0.0005, "noise_gyro_deg": 0.001,
            "scale_acc": 300e-6, "scale_gyro": 300e-6},

        2: {"init_pos_err": 30.0, "init_vel_err": 2.0, "init_angle_err_deg": 0.2,
            "bias_acc": 0.01,  "noise_acc": 0.01,  "bias_gyro_deg": 0.005,  "noise_gyro_deg": 0.005,
            "scale_acc": 1000e-6, "scale_gyro": 1000e-6},

        3: {"init_pos_err": 50.0, "init_vel_err": 5.0, "init_angle_err_deg": 0.5,
            "bias_acc": 0.03,  "noise_acc": 0.04,  "bias_gyro_deg": 0.01,   "noise_gyro_deg": 0.015,
            "scale_acc": 3000e-6, "scale_gyro": 3000e-6},

        4: {"init_pos_err": 100.0, "init_vel_err": 10.0, "init_angle_err_deg": 1.0,
            "bias_acc": 0.06,  "noise_acc": 0.08,  "bias_gyro_deg": 0.02,   "noise_gyro_deg": 0.03,
            "scale_acc": 5000e-6, "scale_gyro": 5000e-6}
    },
    "E_FormationGeometry": {
        1: {"det_x": 10000.0, "det_y": 10000.0},  # 极度优势
        2: {"det_x": 5000.0, "det_y": 5000.0},  # 优势态势
        3: {"det_x": 0.0, "det_y": 0.0},  # 一般态势
        4: {"det_x": -5000.0, "det_y": -5000.0}  # 恶劣态势
    },
    "F_DatalinkDelay": {
        1: 0.3,
        2: 1.2,
        3: 2.1,
        4: 3.0
    },
    "G_TransferAlignErr": {
        1: 1/12,  # 失准角 (度,对应5角分)
        2: 1/6,   # 失准角 (度,对应10角分)
        3: 1/4,   # 失准角 (度,对应15角分)
        4: 1/3    # 失准角 (度,对应20角分)
    }
}

class ObjectState(object):
    """
    通用对象状态类。
    用于描述飞机、导弹等运动体在三维空间中的状态信息。
    属性：
        x (float): 北向位置，单位米。
        y (float): 东向位置，单位米。
        z (float): 下向位置，单位米（NED坐标系，z为负表示高度）。
        v (float): 速度模，单位米/秒。
        theta (float): 航迹倾角，单位弧度。
        phi (float): 航向角，单位弧度。
    用法：
        可用于初始化、存储和传递飞行器/导弹等对象的状态。
    """
    def __init__(self, x, y, z, v, theta, phi):
        self.x = x
        self.y = y
        self.z = z
        self.v = v
        self.theta = theta
        self.phi = phi

def normalize_radian(radian:float):
    """
    使用模运算将弧度归一化到 0 到 2π 之间
    :param radian: 需要归一化的弧度值
    :return: 归一化后的弧度值，范围为 [0, 2π)
    """
    normalized_radian = radian % (2 * np.pi)
    # 如果结果是负数，则加上 2π 使其变为正数
    if normalized_radian < 0:
        normalized_radian += 2 * np.pi
    return normalized_radian

def obj_to_vector(plane_obj):
    """
    辅助函数：将飞机或导弹对象的当前状态转换为状态向量。
    :param plane_obj: 具有属性 x, y, z, v, theta, phi 的对象（如 Plane 或 Missile 实例）
    :return: numpy.ndarray，格式为 [x, y, z, vx, vy, vz]
        - x, y, z: 当前位置（NED坐标系，单位：米）
        - vx, vy, vz: 当前速度分量（单位：米/秒）
    """
    vx = plane_obj.v * np.cos(plane_obj.theta) * np.cos(plane_obj.phi)
    vy = plane_obj.v * np.cos(plane_obj.theta) * np.sin(plane_obj.phi)
    vz = -plane_obj.v * np.sin(plane_obj.theta)
    return np.array([plane_obj.x, plane_obj.y, plane_obj.z, vx, vy, vz])