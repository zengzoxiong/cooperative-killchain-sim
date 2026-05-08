import numpy as np
from utils import normalize_radian


class INSErrorModel:
    """
    惯导系统 (INS) 误差模型
    """
    def __init__(self, time_step: float,
                 init_pos_err=10.0, init_vel_err=0.5, init_angle_err_deg=0.05,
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

        # 初始化累积误差状态
        # 初始位置误差 (x, y, z)
        self.err_pos = np.random.normal(0, init_pos_err, 3)
        # 初始速度误差 (vx, vy, vz)
        self.err_vel = np.random.normal(0, init_vel_err, 3)
        # 初始姿态误差 (theta, phi)
        self.err_theta = np.random.normal(0, np.deg2rad(init_angle_err_deg))
        self.err_phi = np.random.normal(0, np.deg2rad(init_angle_err_deg))

        # 用于计算加速度和角速度的上一时刻状态缓存
        self.last_true_state = None

    def measure(self, true_state):
        x, y, z, v, theta, phi = true_state

        # --- 1. 估算真实比力(加速度)和角速度 ---
        if self.last_true_state is None:
            # 仿真第一步，假设无角速度，加速度仅为重力抵抗
            true_omega_theta, true_omega_phi = 0.0, 0.0
            # 3-DOF 粗略比力映射：前进方向近似 dv/dt，垂直方向抵消重力
            true_spec_force = np.array([0.0, 0.0, 9.81 * np.cos(theta)])
        else:
            _, _, _, last_v, last_theta, last_phi = self.last_true_state

            # 计算导数 (角速度和线加速度)
            true_omega_theta = (theta - last_theta) / self.dt
            # 处理航向角跨越 0~2pi 边界的问题
            d_phi = phi - last_phi
            if d_phi > np.pi: d_phi -= 2 * np.pi
            if d_phi < -np.pi: d_phi += 2 * np.pi
            true_omega_phi = d_phi / self.dt

            dv = (v - last_v) / self.dt

            # 估算三轴比力 (Specific Force)，即加速度计真正测量到的值
            # 纵向：切向加速度 + 重力分量
            f_x = dv + 9.81 * np.sin(theta)
            # 侧向：向心加速度
            f_y = v * true_omega_phi * np.cos(theta)
            # 法向：法向向心加速度 + 重力分量
            f_z = v * true_omega_theta + 9.81 * np.cos(theta)

            true_spec_force = np.array([f_x, f_y, f_z])

        self.last_true_state = true_state.copy()  # 更新缓存

        # --- 2. 陀螺仪误差更新 (零偏 + 噪声 + 标度因数*真实角速度) ---
        inst_gyro_noise = np.random.normal(0, self.noise_gyro, 2)
        # 一次项误差 = scale_gyro * true_omega
        err_gyro_scale = self.scale_gyro_vec * np.array([true_omega_theta, true_omega_phi])

        current_gyro_err_theta = self.bias_gyro_vec[0] + inst_gyro_noise[0] + err_gyro_scale[0]
        current_gyro_err_phi = self.bias_gyro_vec[1] + inst_gyro_noise[1] + err_gyro_scale[1]

        # --- 3. 加速度计误差更新 (零偏 + 噪声 + 标度因数*真实比力) ---
        inst_acc_noise = np.random.normal(0, self.noise_acc, 3)
        # 一次项误差 = scale_acc * true_spec_force
        err_acc_scale = self.scale_acc_vec * true_spec_force

        current_acc_err_vec = self.bias_acc_vec + inst_acc_noise + err_acc_scale
        # 叠加因姿态解算错误导致的重力投影误差 (舒拉振荡源)
        current_acc_err_vec[0] += 9.81 * np.sin(self.err_theta)

        # --- 4. 误差积分 ---
        self.err_vel += current_acc_err_vec * self.dt
        self.err_pos += self.err_vel * self.dt
        self.err_theta += current_gyro_err_theta * self.dt
        self.err_phi += current_gyro_err_phi * self.dt

        # --- 5. 叠加到真实值 ---
        hat_x = x + self.err_pos[0]
        hat_y = y + self.err_pos[1]
        hat_z = z + self.err_pos[2]
        hat_v = v + np.linalg.norm(self.err_vel) * (1 if self.err_vel[0] > 0 else -1)
        hat_theta = max(-np.pi / 2, min(theta + self.err_theta, np.pi / 2))
        hat_phi = normalize_radian(phi + self.err_phi)

        return np.array([hat_x, hat_y, hat_z, hat_v, hat_theta, hat_phi])

    def apply_transfer_alignment(self, launcher_ins_model, sigma_omega_deg = 0.1):
        """
        传递对准误差模型。模拟导弹发射前，以发射机惯导(Master INS)为基准进行空中传递对准的过程。
        导弹的初始误差 = 载机发射瞬间的累积误差 + 传递对准失准角
        :param launcher_ins_model: 载机(发射机)的 INSErrorModel 实例
        :param sigma_omega_deg: 传递对准失准角标准差 (度)
        """
        if launcher_ins_model is None:
            return

        # 1. 在协同作战中，发射机的误差被传递给了导弹，导弹继承发射载机(Launcher)当前的累积误差
        self.err_pos = launcher_ins_model.err_pos.copy()
        self.err_vel = launcher_ins_model.err_vel.copy()
        self.err_theta = launcher_ins_model.err_theta
        self.err_phi = launcher_ins_model.err_phi

        # 2. 引入失准角误差
        misalign_theta = np.random.normal(0, np.deg2rad(sigma_omega_deg))
        misalign_phi = np.random.normal(0, np.deg2rad(sigma_omega_deg))

        self.err_theta += misalign_theta
        self.err_phi += misalign_phi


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

        # 1. 计算目标相对于制导机的真实极坐标
        rx_true = tx - gx
        ry_true = ty - gy
        rz_true = tz - gz

        R_true = np.sqrt(rx_true ** 2 + ry_true ** 2 + rz_true ** 2)
        Az_global_true = np.arctan2(ry_true, rx_true)
        El_global_true = np.arctan2(-rz_true, np.sqrt(rx_true ** 2 + ry_true ** 2))

        # 真实相对雷达视线角
        Az_rel_true = normalize_radian(Az_global_true - g_phi)
        El_rel_true = El_global_true - g_theta

        # 2. 雷达极坐标测量过程（加入高斯白噪声）
        R_measured = R_true + np.random.normal(0, self.sigma_r)
        R_measured = max(0, R_measured)

        Az_rel_measured = Az_rel_true + np.random.normal(0, self.sigma_az)
        El_rel_measured = El_rel_true + np.random.normal(0, self.sigma_el)

        # 3. 火控计算机解算目标绝对坐标（雷达测量值 + 惯导测量值）
        hat_gx, hat_gy, hat_gz, _, hat_g_theta, hat_g_phi = guider_ins_state

        Az_calc = hat_g_phi + Az_rel_measured
        El_calc = hat_g_theta + El_rel_measured

        est_tx = hat_gx + R_measured * np.cos(El_calc) * np.cos(Az_calc)
        est_ty = hat_gy + R_measured * np.cos(El_calc) * np.sin(Az_calc)
        est_tz = hat_gz - R_measured * np.sin(El_calc)

        # 4. 估算目标速度
        tvx_true = tv * np.cos(t_theta) * np.cos(t_phi)
        tvy_true = tv * np.cos(t_theta) * np.sin(t_phi)
        tvz_true = -tv * np.sin(t_theta)

        est_tvx = tvx_true + np.random.normal(0, self.sigma_v_track)
        est_tvy = tvy_true + np.random.normal(0, self.sigma_v_track)
        est_tvz = tvz_true + np.random.normal(0, self.sigma_v_track)

        return np.array([est_tx, est_ty, est_tz, est_tvx, est_tvy, est_tvz])