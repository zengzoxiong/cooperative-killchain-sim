import numpy as np
from src.utils import normalize_radian


class INSErrorModel:
    """
    惯导系统 (INS) 误差模型
    """
    def __init__(self, time_step: float,
                 init_pos_err=0.0, init_vel_err=0.0, init_angle_err_deg=0.0,
                 scale_acc=500e-6, bias_acc=0.0006 * 9.81, noise_acc=0.0003 * 9.81,
                 scale_gyro=500e-6, bias_gyro_deg=0.0007, noise_gyro_deg=0.0007):
        """
        :param time_step: 仿真积分步长 (s)
        :param init_pos_err: 初始对准位置标准差 (m)
        :param init_vel_err: 初始对准速度标准差 (m/s)
        :param init_angle_err_deg: 初始对准姿态角标准差 (度)
        :param scale_acc: 加速度计标度因数误差/一次项系数 (无量纲，500ppm = 500e-6 = 0.0005)
        :param bias_acc: 加速度计常值偏置 (m/s^2)
        :param noise_acc: 加速度计随机白噪声 (m/s^2)
        :param scale_gyro: 陀螺仪标度因数误差/一次项系数 (无量纲，500ppm = 500e-6 = 0.0005)
        :param bias_gyro_deg: 陀螺仪常值偏置 (度/s)
        :param noise_gyro_deg: 陀螺仪随机白噪声 (度/s)
        """

        self.dt = time_step
        self.noise_acc = noise_acc
        self.noise_gyro = np.deg2rad(noise_gyro_deg)

        # 加速度计/陀螺仪一次项系数/标度因数误差，假设每个轴的误差独立且服从正态分布
        self.scale_acc_vec = np.random.normal(0, scale_acc, 3)
        self.scale_gyro_vec = np.random.normal(0, scale_gyro, 2)

        # 加速度计/陀螺仪常值偏置
        self.bias_acc_vec = np.random.normal(0, bias_acc, 3)
        self.bias_gyro_vec = np.random.normal(0, np.deg2rad(bias_gyro_deg), 2)

        # 记录初始误差
        self.init_err_pos = np.random.normal(0, init_pos_err, 3)
        self.init_err_vel = np.random.normal(0, init_vel_err, 3)
        self.init_err_theta = np.random.normal(0, np.deg2rad(init_angle_err_deg))
        self.init_err_phi = np.random.normal(0, np.deg2rad(init_angle_err_deg))

        # INS 导航计算机内部的最新解算状态
        self.nav_pos = None
        self.nav_vel_ned = None
        self.nav_theta = 0.0
        self.nav_phi = 0.0

        # 用于计算加速度和角速度的上一时刻状态缓存
        self.last_true_state = None
        self.last_v_vec_true = None

    @property
    def err_pos(self):
        if self.nav_pos is not None and self.last_true_state is not None:
            return self.nav_pos - self.last_true_state[0:3]
        return self.init_err_pos

    @property
    def err_vel(self):
        if self.nav_vel_ned is not None and self.last_true_state is not None:
            v, theta, phi = self.last_true_state[3], self.last_true_state[4], self.last_true_state[5]
            v_true_ned = np.array([v * np.cos(theta) * np.cos(phi), v * np.cos(theta) * np.sin(phi), -v * np.sin(theta)])
            return self.nav_vel_ned - v_true_ned
        return self.init_err_vel

    @property
    def err_theta(self):
        if self.nav_pos is not None and self.last_true_state is not None:
            return self.nav_theta - self.last_true_state[4]
        return self.init_err_theta

    @property
    def err_phi(self):
        if self.nav_pos is not None and self.last_true_state is not None:
            return normalize_radian(self.nav_phi - self.last_true_state[5])
        return self.init_err_phi

    def measure(self, true_state):
        # 导航系下载体真实状态
        x, y, z, v, theta, phi = true_state
        cos_p, sin_p = np.cos(phi), np.sin(phi)
        cos_t, sin_t = np.cos(theta), np.sin(theta)

        # 载体真实的导航系速度矢量
        v_vec_true = np.array([v * cos_t * cos_p, v * cos_t * sin_p, -v * sin_t])

        # 真实姿态转移矩阵 (载体系->导航系)
        R_b2n = np.array([
            [cos_p * cos_t, -sin_p, cos_p * sin_t],
            [sin_p * cos_t,  cos_p, sin_p * sin_t],
            [-sin_t,         0.0,   cos_t]
        ])

        # INS 首次初始化计算
        if self.last_true_state is None:
            self.nav_pos = np.array([x, y, z]) + self.init_err_pos
            self.nav_vel_ned = v_vec_true + self.init_err_vel
            self.nav_theta = theta + self.init_err_theta
            self.nav_phi = normalize_radian(phi + self.init_err_phi)

        # 1. 估算真实理想的 IMU 输出 (比力和角速度)
        if self.last_true_state is None:
            true_omega_theta, true_omega_phi = 0.0, 0.0
            # 初始默认加速度为 0: a^n = 0 -> f^n = -g^n
            true_spec_force = R_b2n.T @ np.array([0.0, 0.0, -9.81])
        else:
            _, _, _, last_v, last_theta, last_phi = self.last_true_state

            # 通过差分获取导航系真实角速度
            true_omega_theta = (theta - last_theta) / self.dt
            d_phi = phi - last_phi
            if d_phi > np.pi: d_phi -= 2 * np.pi
            if d_phi < -np.pi: d_phi += 2 * np.pi
            true_omega_phi = d_phi / self.dt

            # 通过差分获取导航系真实加速度
            a_ned_true = (v_vec_true - self.last_v_vec_true) / self.dt
            f_ned_true = a_ned_true - np.array([0.0, 0.0, 9.81])
            true_spec_force = R_b2n.T @ f_ned_true

        # 2. 生成包含误差的 IMU 器件输出
        inst_gyro_noise = np.random.normal(0, self.noise_gyro, 2)
        meas_omega_theta = true_omega_theta + self.scale_gyro_vec[0] * true_omega_theta + self.bias_gyro_vec[0] + inst_gyro_noise[0]
        meas_omega_phi = true_omega_phi + self.scale_gyro_vec[1] * true_omega_phi + self.bias_gyro_vec[1] + inst_gyro_noise[1]

        inst_acc_noise = np.random.normal(0, self.noise_acc, 3)
        meas_spec_force = true_spec_force + self.scale_acc_vec * true_spec_force + self.bias_acc_vec + inst_acc_noise

        # 3. 惯导解算
        if self.last_true_state is not None:
            # --- 姿态更新 ---
            self.nav_theta += meas_omega_theta * self.dt
            self.nav_phi = normalize_radian(self.nav_phi + meas_omega_phi * self.dt)
            self.nav_theta = max(-np.pi / 2, min(self.nav_theta, np.pi / 2))

            # --- 速度更新 ---
            cos_pn, sin_pn = np.cos(self.nav_phi), np.sin(self.nav_phi)
            cos_tn, sin_tn = np.cos(self.nav_theta), np.sin(self.nav_theta)

            R_b2n_nav = np.array([
                [cos_pn * cos_tn, -sin_pn, cos_pn * sin_tn],
                [sin_pn * cos_tn,  cos_pn, sin_pn * sin_tn],
                [-sin_tn,          0.0,    cos_tn]
            ])

            # 将机体系下带有误差的比力转换到导航系下
            f_ned_meas = R_b2n_nav @ meas_spec_force

            # 计算加速度 (扣除重力): a^n = f_ned + g^n
            a_ned_est = f_ned_meas + np.array([0.0, 0.0, 9.81])
            self.nav_vel_ned += a_ned_est * self.dt

            # --- 位置更新 ---
            self.nav_pos += self.nav_vel_ned * self.dt

        self.last_true_state = true_state.copy()
        self.last_v_vec_true = v_vec_true.copy()

        # 输出 INS 导航计算机估计的状态
        hat_v = np.linalg.norm(self.nav_vel_ned)
        return np.array([self.nav_pos[0], self.nav_pos[1], self.nav_pos[2], hat_v, self.nav_theta, self.nav_phi])

    def apply_transfer_alignment(self, launcher_ins_model, sigma_omega_deg = 0.1):
        """
        传递对准误差模型。模拟导弹发射前，以发射机惯导(Master INS)为基准进行空中传递对准的过程。
        导弹的初始误差 = 载机发射瞬间的累积误差 + 传递对准失准角
        :param launcher_ins_model: 载机(发射机)的 INSErrorModel 实例
        :param sigma_omega_deg: 传递对准失准角标准差 (度)
        """
        if launcher_ins_model is None:
            return

        # 1. 在协同作战中，发射机的误差被传递给了导弹
        self.init_err_pos = launcher_ins_model.err_pos.copy()
        self.init_err_vel = launcher_ins_model.err_vel.copy()
        self.init_err_theta = launcher_ins_model.err_theta
        self.init_err_phi = launcher_ins_model.err_phi

        # 2. 引入失准角误差
        misalign_theta = np.random.normal(0, np.deg2rad(sigma_omega_deg))
        misalign_phi = np.random.normal(0, np.deg2rad(sigma_omega_deg))

        self.init_err_theta += misalign_theta
        self.init_err_phi += misalign_phi


class RadarErrorModel:
    """
    雷达探测误差模型
    包含测距误差、测角误差和测速误差
    """

    def __init__(self, sigma_r=100.0, sigma_az_deg=0.1, sigma_el_deg=0.1, sigma_v_track=10.0):
        """
        :param sigma_r: 雷达测距标准差 (m)
        :param sigma_az_deg: 雷达测方位角标准差 (度)
        :param sigma_el_deg: 雷达测俯仰角标准差 (度)
        :param sigma_v_track: 雷达多普勒测速标准差 (m/s)
        """
        self.sigma_r = sigma_r
        self.sigma_az = np.deg2rad(sigma_az_deg)
        self.sigma_el = np.deg2rad(sigma_el_deg)
        self.sigma_v_track = sigma_v_track

    def measure_target(self, guider_true_state, target_true_state, guider_ins_state):
        """
        探测目标并解算全球坐标
        :param guider_true_state: 制导机真实状态 [x, y, z, v, theta, phi]
        :param target_true_state: 目标真实状态 [x, y, z, v, theta, phi]
        :param guider_ins_state： 制导机INS状态
        :return: 返回目标的雷达测算状态 [est_tx, est_ty, est_tz, est_tvx, est_tvy, est_tvz]
        """
        gx, gy, gz, gv, g_theta, g_phi = guider_true_state
        tx, ty, tz, tv, t_theta, t_phi = target_true_state

        # 1. 目标真实相对位置矢量（导航系）
        delta_pos_n = np.array([tx - gx, ty - gy, tz - gz])

        # 真实制导机姿态转移矩阵 (机体系->导航系)
        cos_p, sin_p = np.cos(g_phi), np.sin(g_phi)
        cos_t, sin_t = np.cos(g_theta), np.sin(g_theta)

        R_b2n = np.array([
            [cos_p * cos_t, -sin_p, cos_p * sin_t],
            [sin_p * cos_t,  cos_p, sin_p * sin_t],
            [-sin_t,         0.0,   cos_t]
        ])
        # 导航系->机体系
        R_n2b = R_b2n.T

        # 目标在制导机机体系下的相对位置矢量
        delta_pos_b = R_n2b @ delta_pos_n

        # 从机体系坐标中提取真实极坐标参数
        rx_b, ry_b, rz_b = delta_pos_b
        R_true = np.linalg.norm(delta_pos_b)
        Az_rel_true = np.arctan2(ry_b, rx_b)
        El_rel_true = np.arctan2(-rz_b, np.sqrt(rx_b ** 2 + ry_b ** 2))

        # 2. 雷达极坐标测量过程（加入高斯白噪声）
        R_measured = R_true + np.random.normal(0, self.sigma_r)
        Az_rel_measured = Az_rel_true + np.random.normal(0, self.sigma_az)
        El_rel_measured = El_rel_true + np.random.normal(0, self.sigma_el)

        # 3. 火控计算机解算目标绝对坐标（雷达测量值 + 惯导测量值）
        hat_gx, hat_gy, hat_gz, _, hat_g_theta, hat_g_phi = guider_ins_state

        # 由雷达测量的极坐标计算出机体系下的测量位置矢量
        cos_el_meas = np.cos(El_rel_measured)
        meas_pos_b = np.array([
            R_measured * cos_el_meas * np.cos(Az_rel_measured),
            R_measured * cos_el_meas * np.sin(Az_rel_measured),
            -R_measured * np.sin(El_rel_measured)
        ])

        # 估计的制导机姿态转移矩阵 (机体系->导航系)
        cos_hp, sin_hp = np.cos(hat_g_phi), np.sin(hat_g_phi)
        cos_ht, sin_ht = np.cos(hat_g_theta), np.sin(hat_g_theta)

        R_b2n_est = np.array([
            [cos_hp * cos_ht, -sin_hp, cos_hp * sin_ht],
            [sin_hp * cos_ht,  cos_hp, sin_hp * sin_ht],
            [-sin_ht,          0.0,    cos_ht]
        ])

        # 测量位置转换到导航系并加上制导机INS估计位置
        est_pos = np.array([hat_gx, hat_gy, hat_gz]) + R_b2n_est @ meas_pos_b
        est_tx, est_ty, est_tz = est_pos

        # 4. 估算目标速度
        # 制导机真实速度与目标真实速度 (导航系)
        v_g_true = np.array([
            gv * np.cos(g_theta) * np.cos(g_phi),
            gv * np.cos(g_theta) * np.sin(g_phi),
            -gv * np.sin(g_theta)
        ])
        v_t_true = np.array([
            tv * np.cos(t_theta) * np.cos(t_phi),
            tv * np.cos(t_theta) * np.sin(t_phi),
            -tv * np.sin(t_theta)
        ])

        # 真实相对速度 (导航系 -> 机体系)
        v_rel_n_true = v_t_true - v_g_true
        v_rel_b_true = R_n2b @ v_rel_n_true

        # 真实径向单位视线向量 (机体系)
        u_los_b_true = delta_pos_b / R_true

        # 分解出真实的径向（多普勒）与横向相对速度 (机体系)
        v_r_true = np.dot(v_rel_b_true, u_los_b_true)
        v_lat_b_true = v_rel_b_true - v_r_true * u_los_b_true

        # 雷达测量径向相对速度
        v_r_meas = v_r_true + np.random.normal(0, self.sigma_v_track)

        # 估算横向分量
        v_lat_b_meas = v_lat_b_true + np.random.normal(0, self.sigma_v_track * 3, 3)

        # 配合角度信息(测量的视线方向)进行正交化，确保横向速度位于测量视线的法平面上
        u_los_b_meas = meas_pos_b / R_measured
        v_lat_b_meas = v_lat_b_meas - np.dot(v_lat_b_meas, u_los_b_meas) * u_los_b_meas

        # 合成雷达测量的目标相对速度 (机体系)
        v_rel_b_meas = v_r_meas * u_los_b_meas + v_lat_b_meas

        # 利用惯导提供的制导机估计状态，解算目标绝对速度 (导航系)
        hat_gv = guider_ins_state[3]
        v_g_est = np.array([
            hat_gv * np.cos(hat_g_theta) * np.cos(hat_g_phi),
            hat_gv * np.cos(hat_g_theta) * np.sin(hat_g_phi),
            -hat_gv * np.sin(hat_g_theta)
        ])

        est_v_t = v_g_est + R_b2n_est @ v_rel_b_meas
        est_tvx, est_tvy, est_tvz = est_v_t

        return np.array([est_tx, est_ty, est_tz, est_tvx, est_tvy, est_tvz])
