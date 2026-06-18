import numpy as np

class DataLinkPackage(object):
    """
    数据链传输的数据包结构体
    包含时刻 t 的目标状态信息
    """
    def __init__(self, time: float, target_state: np.ndarray, delay_time = 0.0):
        """
        :param time: 时间戳 t
        :param target_state:目标状态 [x, y, z, vx, vy, vz]
        :param delay_time: 可选的通信延迟时间 (秒)，用于记录数据包被推入数据链时的延迟设置
        """
        self.time = time
        self.target_state = target_state    # 目标状态: [x, y, z, vx, vy, vz] in NED
        self.delay_time = delay_time


class DataLink(object):
    """
    机间数据链模型
    模拟通信延迟
    """
    def __init__(self, delay_time: float, update_time: float = 0.5):
        """
        :param delay_time: 数据链时延 (秒)
        :param update_time: 数据链更新周期（秒）
        """
        self.delay_time = delay_time
        self.update_time = update_time
        self.buffer = []  # 历史数据缓存区 [(time, package), ...]
        # 记录上一次成功推入数据链的时间，初始化为负周期，确保 t=0 时能发出第一帧
        self.last_transmit_time = -update_time

    def push(self, current_time:float, target_state_vector:np.ndarray):
        """
        [发送端] 制导机探测到目标，将(带有误差的)目标数据推入数据链
        :param current_time: 当前仿真时间
        :param target_state_vector: (带有误差的)目标状态向量 [x, y, z, vx, vy, vz]
        """
        # 模拟数据链的离散更新周期
        # 只有当前时间距离上次发送时间达到或超过一个更新周期，才允许推入新数据
        if current_time >= self.last_transmit_time + self.update_time - 1e-5:
            package = DataLinkPackage(current_time, target_state_vector, self.delay_time)
            self.buffer.append(package)
            self.last_transmit_time = current_time

        # 保留比延迟时间多一点的数据
        cutoff_time = current_time - self.delay_time - 5.0
        while self.buffer and self.buffer[0].time < cutoff_time:
            self.buffer.pop(0)

    def get_latest_delayed_info(self, current_time:float):
        """
        [接收端] 导弹或发射机从数据链获取最新数据包
        :param current_time: 当前仿真时间
        :return: DataLinkPackage 包含目标状态信息的完整数据包，或 None 如果没有可用数据
        """
        if not self.buffer:
            return None

        # 想要获取的时间点
        desired_time = current_time - self.delay_time

        # 如果期望时间小于0 (仿真刚开始，延迟还没过去)：
        # 返回最旧的一帧 buffer[0] (即初始时刻信息)，模拟初始锁定
        if desired_time < self.buffer[0].time - 1e-6:
            return None

        # 在 buffer 中寻找时间戳最接近 desired_time 的数据包
        # 由于 buffer 是按时间顺序存的，使用倒序线性查找
        for i in range(len(self.buffer) - 1, -1, -1):
            pkg = self.buffer[i]
            if pkg.time <= desired_time:
                # 找到了小于等于期望时刻的最新一帧
                return pkg

        return self.buffer[0]
