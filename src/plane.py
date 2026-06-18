import warnings
import numpy as np   # 用于数学计算
from src.datalink import DataLinkPackage
from scipy.integrate import odeint  # 用于求解常微分方程的初始值问题
from src.utils import normalize_radian, ObjectState
from src.datalink import DataLink
from src.sensors import INSErrorModel, RadarErrorModel

class Plane(object):
    """
    三自由度质点模型飞机
    坐标系：地面坐标系 北-东-地 (NED)
    """

    DEFAULT_LAUNCH_RANGE = 32000.0  # 预设的默认发射距离

    def __init__(self, state:ObjectState, time_step:float, role: str = "TARGET", datalink_delay: float = 0.0, datalink_update:float = 0.5):
        """
        :param state: state (状态量): [x, y, z, v, theta, phi]
                    参数 (Args):
                    state (list/tuple/array): 包含6个元素的状态变量数组，格式为 [x, y, z, v, theta, phi]
                        x: North (m)
                        y: East (m)
                        z: Down (m) -> 高度 h = -z
                        v: 速度 (m/s)
                        theta: 航迹倾角 (rad) (-pi/2 ~ pi/2)
                        phi: 航向角 (rad) (0 ~ 2pi, 0为北)
        :param time_step:时间步长
        :param role: 职责 ("LAUNCHER", "GUIDER", "DETECTOR","TARGET")
        :param datalink_delay: 如果该机是 GUIDER，则配置数据链延迟时间
        :param datalink_update:  如果该机是 GUIDER，则配置数据链更新周期
        """
        self.x = state.x
        self.y = state.y
        self.z = state.z
        self.v = state.v
        self.theta = state.theta
        self.phi = state.phi
        self.time_step = time_step

        # 职责定义
        self.role = role  # "LAUNCHER" (发射机), "GUIDER" (制导机), "TARGET" (目标), "DETECTOR" (探测机)

        # 职责对应参数配置
        self.datalink = None
        if self.role in ["GUIDER", "DETECTOR"]:
            self.datalink = DataLink(delay_time=datalink_delay,update_time=datalink_update)
        elif self.role == "LAUNCHER":
            self.missile_launched = False

        # 误差模型与估计状态
        self.ins_model = None
        self.radar_model = None
        # hat_state 用于存放惯导解算出来的自身状态 [hat_x, hat_y, hat_z, hat_v, hat_theta, hat_phi]
        self.hat_state = np.array([self.x, self.y, self.z, self.v, self.theta, self.phi])

        # 物理常数
        self.g = 9.81  # 重力加速度 m/s^2
        self.v_min = 100 # 飞机飞行的最小速度 (m/s)
        self.v_max = 400 # 飞机飞行的最大速度 (m/s)

        # 飞机状态
        # 状态包括:
        # "FLYING": 正常飞行
        # "CRASH": 撞地 (高度 <= 0)
        # "DESTROYED": 被击毁
        self.status = "FLYING"

    def __equations_of_motion(self, state, t, controls):
        """
        动力学方程 (ODE)
        :param state: 状态量[x, y, z, v, theta, phi]
        :param t: 当前累积积分时间
        :param controls: 控制量[nx, nz, mu]
        :return: 状态导数 [dx, dy, dz, dv, d_theta, d_phi]
        """
        x, y, z, v, theta, phi = state # 解析状态量
        nx_cmd, nz, mu= controls # 解析控制量

        gravity_component = np.sin(theta) # 由于控制量只是意图指令，而未平衡重力部分的影响，此处消除重力影响用以确定真正的控制量nx
        nx = nx_cmd + gravity_component  # 不对微分方程组做任何修改，以保证方程组的正确性

        dx = v * np.cos(theta) * np.cos(phi)  # 飞机在坐标系中的横坐标
        dy = v * np.cos(theta) * np.sin(phi)  # 飞机在坐标系中的纵坐标
        dz = -v * np.sin(theta)  # 飞机在坐标系中的竖坐标
        dv = self.g * (nx - np.sin(theta))  # 飞机运行速度
        d_theta = self.g * (nz * np.cos(mu) - np.cos(theta)) / v  # 航迹角表示速度与水平面o-x-y之间的夹角
        d_phi = self.g * nz * np.sin(mu) / (v * np.cos(theta))  # 航向角表示速度向量在o-x-y平面上的投影与oy轴之间的夹角

        return np.array([dx, dy, dz, dv, d_theta, d_phi])

    def update_datalink(self, current_time, target_plane):
        """
        [制导机/探测机专用] 探测目标并推送到数据链
        :param current_time: 当前绝对仿真时间
        :param target_plane: 目标飞机对象
        """
        if self.role in ["GUIDER", "DETECTOR"] and self.datalink is not None and target_plane is not None:
            # 制导机真实状态
            guider_true_state = np.array([self.x, self.y, self.z, self.v, self.theta, self.phi])
            # 目标真实状态
            target_true_state = np.array([target_plane.x, target_plane.y, target_plane.z,
                                          target_plane.v, target_plane.theta, target_plane.phi])

            if self.radar_model is not None and self.ins_model is not None:
                # 使用误差模型解算目标的绝对坐标 (产生误差耦合)
                estimated_target_vector = self.radar_model.measure_target(
                    guider_true_state, target_true_state, self.hat_state)
            else:
                # 如果没装传感器模型，回退到完美信息提取
                vx = target_plane.v * np.cos(target_plane.theta) * np.cos(target_plane.phi)
                vy = target_plane.v * np.cos(target_plane.theta) * np.sin(target_plane.phi)
                vz = -target_plane.v * np.sin(target_plane.theta)
                estimated_target_vector = np.array([target_plane.x, target_plane.y, target_plane.z, vx, vy, vz])

            # 向数据链推入带有误差的目标信息向量 / 真实目标信息向量
            self.datalink.push(current_time, estimated_target_vector)
        else:
            warnings.warn("无法在非GUIDER(制导机)/DETECTOR(探测机)职责或未配置数据链路的情况下调用update_datalink。")

    def is_missile_launch(self, current_time: float, datalink_package:DataLinkPackage):
        """
        [发射机专用] 更新制导信息，判断是否发射导弹。该函数需要手动进行调用。
        :param current_time: 当前仿真时间
        :param datalink_package: 数据链包，包含目标状态信息和时间戳
        """
        if self.role != "LAUNCHER":
            warnings.warn("非发射机职责不应调用update_guidance_info函数。")
            return False

        # 导弹未发射，尝试更新制导信息并判断是否满足发射条件
        if not self.missile_launched and datalink_package is not None:
            current_target_state = datalink_package.target_state.copy()
            data_age = current_time - datalink_package.time

            current_target_state[0] += current_target_state[3] * data_age
            current_target_state[1] += current_target_state[4] * data_age
            current_target_state[2] += current_target_state[5] * data_age
            # 计算发射机当前与“估计目标(信息来源于数据链)”的距离
            dist_to_target = np.linalg.norm([
                current_target_state[0] - self.hat_state[0],
                current_target_state[1] - self.hat_state[1],
                current_target_state[2] - self.hat_state[2]
            ])
            if dist_to_target <= Plane.DEFAULT_LAUNCH_RANGE: # 如果距离小于默认发射距离，认为满足发射条件
                self.missile_launched = True
                return True
            else:
                return False
        # 导弹已经发射，不再尝试更新制导数据
        else:
            return False

    def try_capture_target(self, true_target_obj, rough_target_state, fov_half_deg=60.0) -> bool:
        """
        [制导机专用] 尝试捕获目标。计算无人机到预警机提供的粗糙坐标向量与到真实目标向量的夹角
        :param true_target_obj: 真实目标 Plane 对象
        :param rough_target_state: 粗糙坐标 [x, y, z, vx, vy, vz]
        :param fov_half_deg: 雷达半视场角，默认60度 (即FOV=120度)
        """
        if self.role != "GUIDER":
            warnings.warn("非 GUIDER 职责不应调用 try_capture_target 函数。")
            return False

        # 无人机到粗糙坐标的向量
        v_rough = np.array([
            rough_target_state[0] - self.x,
            rough_target_state[1] - self.y,
            rough_target_state[2] - self.z
        ])

        # 无人机到真实目标的向量
        v_true = np.array([
            true_target_obj.x - self.x,
            true_target_obj.y - self.y,
            true_target_obj.z - self.z
        ])

        norm_rough = np.linalg.norm(v_rough)
        norm_true = np.linalg.norm(v_true)

        if norm_rough < 1e-3 or norm_true < 1e-3:
            return True

        cos_theta = np.dot(v_rough, v_true) / (norm_rough * norm_true)
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        angle_deg = np.degrees(np.arccos(cos_theta))

        return angle_deg <= fov_half_deg

    def is_target_detected(self, target_plane) -> bool:
        """
        [探测机专用] 探测机雷达搜索判定
        :param target_plane: 目标飞机对象
        :return: 是否探测到目标
        """
        if self.role != "DETECTOR":
            warnings.warn("非 DETECTOR 职责不应调用 is_target_detected 函数。")
            return False

        # 预警机大范围广角雷达搜索简化：距离小于150km即可发现
        dist = np.linalg.norm([
            target_plane.x - self.x,
            target_plane.y - self.y,
            target_plane.z - self.z
        ])

        if dist <= 150000:
            return True
        return False

    def check_status(self):
        """
        检查飞机当前状态
        """
        # 1. 已经不再飞行，则直接返回当前状态
        if self.status != "FLYING":
            return self.status

        # 2. 撞地检查
        # NED坐标系中，Z轴向下。地面通常定义为 z = 0 (或者 z = -海拔)。
        # 如果 z > 0，说明钻入地下了。
        if self.z > 0:
            self.status = "CRASH"

        return self.status

    def set_sensors(self, ins_model: INSErrorModel = None, radar_model: RadarErrorModel = None):
        """
        装配惯性导航系统/雷达传感器模型
        :param ins_model:
        :param radar_model:
        :return:
        """
        self.ins_model = ins_model
        self.radar_model = radar_model

    def dynamic(self, controls):
        """
        飞机状态步进更新函数 (Step Engine)
        :param controls: 控制量[nx, nz, mu]
        """
        if self.status == "FLYING":
            state = np.array([self.x, self.y, self.z, self.v, self.theta, self.phi])    # 封装状态量
            solution = odeint(self.__equations_of_motion, state, [0, self.time_step], args=(controls,))  # 利用odeint求解微分方程组

            # 返回微分方程求解结果，更新飞机当前状态量
            final_state = solution[-1]  # 提取最后一行的状态结果
            self.x = final_state[0]
            self.y = final_state[1]
            self.z = final_state[2]
            self.v = final_state[3]
            self.theta = final_state[4]
            self.phi = final_state[5]

            # 姿态和速度的限幅与归一化
            # 限制速度上下限：
            self.v = max(self.v_min, min(self.v, self.v_max))
            # 限制航迹倾角在 -89.9度 ~ 89.9度之间
            limit = np.deg2rad(89.9)
            self.theta = max(-limit, min(self.theta, limit))
            # 航向角归一化到 0 ~ 2π 之间
            self.phi = normalize_radian(self.phi)

            # 单步仿真结束后，更新惯导测量的估计状态
            true_state = np.array([self.x, self.y, self.z, self.v, self.theta, self.phi])
            if self.ins_model is not None:
                # 惯导模型随时间积分，必须且只能每步调用一次
                self.hat_state = self.ins_model.measure(true_state)
            else:
                self.hat_state = true_state  # 没装惯导则认为无误差

            # 单步仿真结束后检查自身状态
            self.check_status()