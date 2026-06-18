import numpy as np   # 用于数学计算
from scipy.integrate import odeint  # 用于求解常微分方程的初始值问题
from src.utils import normalize_radian, ObjectState, obj_to_vector
from src.sensors import INSErrorModel
from src.datalink import DataLinkPackage

class Missile(object):
    """
    三自由度质点模型导弹
    坐标系：地面坐标系 北-东-地 (NED)
    """
    seeker_activation_distance = 6000.0  # 导引头开机/截获距离 (m)
    fov_max_deg = 3  # 导引头最大视场角的一半 (半锥角 alpha_FOV_max) / 固定瞬时视场，单位：度

    # 物理常数
    g = 9.81  # 重力加速度 m/s^2

    def __init__(self, state:ObjectState, time_step: float):
        """
        :param state: 状态量[x, y, z, v, theta, phi]
        :param time_step: 时间步长
        """
        self.x = state.x
        self.y = state.y
        self.z = state.z
        self.v = state.v
        self.theta = state.theta
        self.phi = state.phi
        self.time_step = time_step

        # 速度约束
        self.v_min = 100  # 导弹飞行的最小速度 (m/s)
        self.v_max = 1500  # 导弹飞行的最大速度 (m/s)
        self.vm_min = 300  # 导弹最小可控飞行速度 (m/s)
        self.vmt_min = 150  # 弹目最小接近速度 (m/s)

        # 动力学与气动参数
        self.m0 = 150.0  # 导弹发射初始总质量 kg (用于推力计算)
        self.P_avg = 12000.0   # 导弹的平均推力 (N)
        self.tw = 20.0   # 发动机的可工作时间 (s)
        self.Gsec = 3.0   # 燃料秒流量 (kg/s)

        self.Sm = 0.03  # 导弹横截面积 (m^2)
        self.Cdm = 0.1  # 导弹零升阻力系数
        self.n_max = 40.0   # 导弹最大可用过载 (G)

        # 导引与杀伤链参数
        self.K = 3.0  # 比例导引系数
        self.attack_range = 20.0  # 导弹的最大杀伤半径 (m)
        self.t_uncontrol = 1.0   # 导弹非可控飞行时间 (s)
        self.t_control = 80.0   # 导弹最大可控飞行时间 (s)
        self.t_battery = 90.0   # 导弹能源工作时间 (s)

        # 记录导引头随动天线与真实目标视线的夹角 (度)
        self.last_dl_target_state = None  # 记录最后一次收到的目标状态
        self.last_dl_time = 0.0  # 记录最后一次收到的数据链时间戳
        self.last_capture_alpha_deg = None
        self.last_capture_measured_target = None
        self.last_capture_true_target = None

        # 导弹状态
        self.t_work_sum = 0  # 导弹已总计工作时间 (s)
        # 状态包括:
        # "FLYING": 正常飞行
        # "HIT": 命中目标
        # "MISS_FOV": 目标脱离视线
        # "MISS_ENERGY": 弹上能源耗尽
        # "CRASH": 导弹撞地 (高度 <= 0)
        self.status = "FLYING"  # 导弹当前状态 (FLYING, HIT, MISS_FOV, MISS_ENERGY, CRASH)
        # 数据链配置
        self.datalink = None
        # 目标信息配置
        self.current_target_state = None
        # 制导阶段状态: "INITIAL"(初始段) "MID_COURSE" (中段-数据链) or "TERMINAL" (末段-主动雷达)
        self.guidance_phase = "INITIAL"
        # 导弹惯导模型
        self.ins_model = None
        # 导弹状态向量估计值
        self.hat_state = np.array([self.x, self.y, self.z, self.v, self.theta, self.phi])

    def set_sensors(self, ins_model: INSErrorModel = None):
        self.ins_model = ins_model

    def _equations_of_motion(self, state, t, controls):
        """
        动力学方程 (ODE)
        :param state: 状态量[x, y, z, v, theta, phi]
        :param t: 当前累积积分时间
        :param controls: 控制量[pm, qm, gm, n_mc, n_mh]
        :return: 状态导数 [dx, dy, dz, dv, d_theta, d_phi]
        """
        x, y, z, v, theta, phi = state  # 解析状态量
        pm, qm, gm, n_mc, n_mh = controls  # 解析控制量

        dx = v * np.cos(theta) * np.cos(phi)  # 导弹在坐标系中的横坐标
        dy = v * np.cos(theta) * np.sin(phi)  # 导弹在坐标系中的纵坐标
        dz = -v * np.sin(theta)  # 导弹在坐标系中的竖坐标
        dv = Missile.g * ((pm - qm) / gm - np.sin(theta)) # 导弹飞行速度
        d_theta = Missile.g / v * (n_mh - np.cos(theta)) # 俯仰角表示速度与水平面o-x-y之间的夹角
        d_phi = Missile.g * n_mc / v / np.cos(theta)  # 航向角表示速度向量在o-x-y平面上的投影与oy轴之间的夹角

        return np.array([dx, dy, dz, dv, d_theta, d_phi])

    @staticmethod
    def _rho_estimate(h: float):
        """
        空气密度估算函数
        :param h: 导弹目前所处的高度
        :return: 当前高度空气密度
        """
        rho = None
        if h <= 11000:  # 飞行高度低于11000m
            rho = 359.935 / (288.2 - 0.0065 * h) * np.power((1 - h / 44338.46), 5.2575)
        elif h > 11000:  # 飞行高度高于11000m
            rho = 0.03709 * np.exp((11000 - h) / 6341.07)
        return rho

    def _pm(self):
        """
        计算导弹的推力
        :return: 当前状态下导弹所受的推力大小
        """
        if self.t_work_sum <= self.tw:  # 导弹飞行时间低于发动机的工作时间，仍可提供推力
            return self.P_avg
        else:   # 导弹飞行时间高于发动机的工作时间，无法提供推力
            return 0

    def _gm(self):
        """
        计算导弹的重量
        :return: 当前状态下导弹的重量(N)
        """
        if self.t_work_sum <= self.tw:  # 导弹飞行时间低于发动机的工作时间，持续消耗燃料
            return (self.m0 - self.Gsec * self.t_work_sum) * Missile.g
        else:   # 导弹飞行时间高于发动机的工作时间，不再消耗燃料
            return (self.m0 - self.Gsec * self.tw) * Missile.g

    def _qm(self):
        """
        计算导弹所受空气阻力
        :return: 当前状态下导弹所受的空气阻力大小
        """
        rho = self._rho_estimate(-self.z)
        return rho * (self.v ** 2) * self.Sm * self.Cdm * 0.5

    def _n_mc(self, los_data):
        """
        偏航方向侧向控制过载
        :param los_data:弹幕相对运动几何参数 (beta, d_beta, epsilon, d_epsilon, R)
        :return: 偏航方向侧向控制过载大小
        """
        # 导弹处于不可控状态或超出最大可控时间，不再计算过载
        if self.t_work_sum < self.t_uncontrol or self.t_work_sum > self.t_control:
            return 0

        # 解析视线矢量
        beta, d_beta, epsilon, d_epsilon, R= los_data
        # 计算理论过载
        n_mc = self.K * self.hat_state[3] * np.cos(self.hat_state[4]) / Missile.g * (d_beta + np.tan(epsilon) * np.tan(epsilon + beta) * d_epsilon)
        # 输出过载逻辑限幅
        n_mc = np.clip(n_mc, -self.n_max, self.n_max)
        return n_mc

    def _n_mh(self, los_data):
        """
        俯仰方向的侧向控制过载
        :param los_data:弹幕相对运动几何参数 (beta, d_beta, epsilon, d_epsilon, R)
        :return: 俯仰方向的侧向控制过载的大小
        """
        # 导弹处于不可控状态或超出最大可控时间，不再计算过载
        if self.t_work_sum < self.t_uncontrol or self.t_work_sum > self.t_control:
            return 0

        # 解析视线矢量
        beta, d_beta, epsilon, d_epsilon, R= los_data
        # 计算理论过载
        n_mh = (self.hat_state[3] * self.K * d_epsilon) / Missile.g / np.cos(epsilon + beta) + np.cos(self.hat_state[4])
        # 输出过载逻辑限幅
        n_mh = np.clip(n_mh, -self.n_max, self.n_max)
        return n_mh

    def _los(self):
        """
        解算弹目相对运动几何参数 (适用于 北-东-地 NED 坐标系)
        :return: (beta, d_beta, epsilon, d_epsilon, R)
        """
        if self.current_target_state is None:
            return 0, 0, 0, 0, 1e6  # 默认无目标时的返回值

        # 1. 提取状态量
        if self.guidance_phase == "TERMINAL":
            # 【末制导阶段】：导引头直接测量相对关系。
            xm, ym, zm = self.x, self.y, self.z
            vm, theta_m, phi_m = self.v, self.theta, self.phi
        else:
            # 【中制导阶段】：盲飞，依赖惯导测量的自身状态 和 数据链传来的目标估计状态
            xm, ym, zm = self.hat_state[0], self.hat_state[1], self.hat_state[2]
            vm, theta_m, phi_m = self.hat_state[3], self.hat_state[4], self.hat_state[5]

        xt, yt, zt = self.current_target_state[0], self.current_target_state[1], self.current_target_state[2]
        vt_x, vt_y, vt_z = self.current_target_state[3], self.current_target_state[4], self.current_target_state[5]

        # 2. 计算速度分量 (NED坐标系)
        # theta > 0 表示仰头，在NED中意味着 Z 减小，因此 Vz = -V * sin(theta)
        cos_gm, sin_gm = np.cos(theta_m), np.sin(theta_m)
        cos_pm, sin_pm = np.cos(phi_m), np.sin(phi_m)

        vm_x = vm * cos_gm * cos_pm  # 北向速度
        vm_y = vm * cos_gm * sin_pm  # 东向速度
        vm_z = -vm * sin_gm  # 地向速度 (仰头为负)

        # 3. 计算相对位置与相对速度 (Target - Missile)
        rx = xt - xm
        ry = yt - ym
        rz = zt - zm  # NED中，若目标在导弹上方，rz 为负值

        # 相对速度 (dr/dt)
        vx_rel = vt_x - vm_x
        vy_rel = vt_y - vm_y
        vz_rel = vt_z - vm_z

        # 4. 辅助变量预计算
        # 水平距离平方 (R_xy^2)
        R_xy2 = rx ** 2 + ry ** 2
        R_xy = np.sqrt(R_xy2)

        # 总距离平方 (R^2)
        R2 = R_xy2 + rz ** 2
        R = np.sqrt(R2)

        # 5. 计算视线角
        # beta: 视线方位角 (-pi ~ pi), NED下顺时针为正，但atan2计算的是数学平面角
        # 这里维持标准数学定义 (东与北的夹角)，后续导引律需保持一致即可
        beta = np.atan2(ry, rx)

        # epsilon: 视线高低角 (-pi/2 ~ pi/2)
        # NED坐标系中，Z轴向下。计算"仰角"时，需要取高度差 (-rz)
        # 若目标在上方 (rz < 0)，-rz > 0，则 epsilon > 0 (符合直觉)
        epsilon = np.atan2(-rz, R_xy)

        # 6. 计算视线角速率
        if R_xy2 < 1e-6:
            d_beta = 0.0
            d_epsilon = 0.0
        else:
            # d_beta 公式: 水平面运动与坐标系Z轴定义无关，公式不变
            # (rx * vy - ry * vx) / R_xy^2
            d_beta = (rx * vy_rel - ry * vx_rel) / R_xy2

            # d_epsilon 公式: 需适配 NED
            # 推导: epsilon = atan(-z / R_xy)
            # 对时间求导后，分子项符号与 NEU(天向) 坐标系相反
            # 分子 = -R_xy^2 * vz_rel + rz * (rx * vx_rel + ry * vy_rel)
            term_num = -R_xy2 * vz_rel + rz * (rx * vx_rel + ry * vy_rel)
            d_epsilon = term_num / (R2 * R_xy)

        # 7. 返回元组
        return beta, d_beta, epsilon, d_epsilon, R

    def dynamic(self):
        """
        使用odeint求解导弹的三自由度运动学模型
        """
        # 如果已经不是飞行状态，停止更新
        if self.status != "FLYING":
            return

        state = np.array([self.x, self.y, self.z, self.v, self.theta, self.phi])
        los_data = self._los()
        control = (self._pm(), self._qm(), self._gm(), self._n_mc(los_data), self._n_mh(los_data))  # 解算当前导弹控制量
        solution = odeint(self._equations_of_motion, state, [0, self.time_step], args=(control,))    # 利用odeint求解微分方程组
        self.t_work_sum = self.t_work_sum + self.time_step       # 更新导弹已工作时间

        # 返回微分方程求解结果，更新导弹当前状态量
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

        # 更新导弹惯导估计状态
        true_state = np.array([self.x, self.y, self.z, self.v, self.theta, self.phi])
        if self.ins_model is not None:
            self.hat_state = self.ins_model.measure(true_state)
        else:
            self.hat_state = true_state

        # 单步仿真结束，检查导弹状态
        self.check_status()

    def update_guidance_info(self, true_target_obj, current_time:float, datalink_package:DataLinkPackage | None = None):
        """
        更新制导信息与阶段切换逻辑 (INITIAL -> MID_COURSE -> TERMINAL)
        :param true_target_obj: 真实的仿真目标对象 (用于判断导引头是否能截获)
        :param current_time: 当前仿真时间
        :param datalink_package: 数据链包，包含目标状态信息和时间戳
        """
        # 阶段 1: 初始段 (INITIAL) - 刚脱离载机，此时不可控
        if self.guidance_phase == "INITIAL":
            if self.t_work_sum >= self.t_uncontrol:  # 从 初始段 转入 中段
                self.guidance_phase = "MID_COURSE"
            else:
                return

        # 2. 中段制导 (MID_COURSE) - 依靠数据链指引并进行交班判定
        if self.guidance_phase == "MID_COURSE":
            # 如果有新的数据链包到达，更新基准状态
            if datalink_package is not None:
                self.last_dl_target_state = datalink_package.target_state.copy()
                self.last_dl_time = datalink_package.time

            # 只要收到过至少一次数据链，每一步仿真进行目标外推和交班判定
            if self.last_dl_target_state is not None:
                self.current_target_state = self.last_dl_target_state.copy()
                data_age = float(current_time - self.last_dl_time)  # 计算自上次数据链更新后的流逝时间

                # 目标位置信息外推 (匀速直线外推)
                self.current_target_state[0] += self.current_target_state[3] * data_age
                self.current_target_state[1] += self.current_target_state[4] * data_age
                self.current_target_state[2] += self.current_target_state[5] * data_age

                # 计算导弹当前与“估计目标(数据链外推)”的距离
                dist = np.linalg.norm([
                    self.current_target_state[0] - self.hat_state[0],
                    self.current_target_state[1] - self.hat_state[1],
                    self.current_target_state[2] - self.hat_state[2]
                ])

                # --- 达到开机距离，进行交班截获判定 ---
                if dist <= Missile.seeker_activation_distance:
                    if true_target_obj is not None:
                        # 向量A：天线指向矢量 (假设导引头天线一直随动于数据链外推目标)
                        vec_antenna = np.array([
                            self.current_target_state[0] - self.hat_state[0],
                            self.current_target_state[1] - self.hat_state[1],
                            self.current_target_state[2] - self.hat_state[2]
                        ])

                        # 向量B：真实目标相对矢量
                        vec_real = np.array([
                            true_target_obj.x - self.x,
                            true_target_obj.y - self.y,
                            true_target_obj.z - self.z
                        ])

                        norm_a = np.linalg.norm(vec_antenna)
                        norm_b = np.linalg.norm(vec_real)

                        if norm_a < 1e-6 or norm_b < 1e-6:
                            alpha = 0.0
                        else:
                            cos_alpha = np.clip(np.dot(vec_antenna, vec_real) / (norm_a * norm_b), -1.0, 1.0)
                            alpha = np.arccos(cos_alpha)

                        self.last_capture_alpha_deg = np.rad2deg(alpha)
                        self.last_capture_measured_target = (self.current_target_state[0],
                                                             self.current_target_state[1],
                                                             self.current_target_state[2])
                        self.last_capture_true_target = (true_target_obj.x, true_target_obj.y,
                                                         true_target_obj.z)

                        limit = np.deg2rad(Missile.fov_max_deg)

                        if alpha <= limit:
                            # 【截获成功】转入末段，制导源切换为无延迟的真实目标，继续飞行
                            self.guidance_phase = "TERMINAL"
                            self.current_target_state = obj_to_vector(true_target_obj)
                        else:
                            # 【截获失败】真实目标落在瞬时视场之外，直接脱靶
                            self.status = "MISS_FOV"

        # 3. 末段制导 (TERMINAL) - 导引头已锁定，直接读取真实目标
        if self.guidance_phase == "TERMINAL":
            if true_target_obj is not None:
                self.current_target_state = obj_to_vector(true_target_obj)
            else:
                self.status = "MISS_FOV"
            return

    def check_status(self):
        """
        检查导弹当前状态：命中、脱靶、坠毁、超时等
        """
        # 如果不再飞行，则直接返回当前状态
        if self.status != "FLYING":
            return self.status

        # 1. 高度检查 (坠毁) -> NED坐标系中，z > 0 为钻入地下
        if self.z > 0:
            self.status = "CRASH"
            return self.status

        # 2. 能源/时间检查 (超时)
        if self.t_work_sum > self.t_battery:
            self.status = "MISS_ENERGY"
            return self.status

        # 如果还没有目标信息，保持飞行
        if self.current_target_state is None:
            return self.status

        # 3. 距离检查 (命中判定)
        dist_vec = np.array([
            self.current_target_state[0] - self.x,
            self.current_target_state[1] - self.y,
            self.current_target_state[2] - self.z
        ])
        distance = np.linalg.norm(dist_vec)

        if distance <= self.attack_range:
            self.status = "HIT"
            return self.status

        return self.status
