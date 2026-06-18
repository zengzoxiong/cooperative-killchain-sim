import os
import sys
import csv
import time
from datetime import datetime
import multiprocessing as mp
import numpy as np
import matplotlib.pyplot as plt
from pymoo.core.problem import Problem
from pymoo.algorithms.soo.nonconvex.pso import PSO
from pymoo.optimize import minimize
from pymoo.core.callback import Callback
from pymoo.operators.sampling.lhs import LHS

# 将项目根目录加入 Python 搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.precision_eval_gui import run_single_simulation

# ================= 1. 优化参数与边界配置 =================
MONTE_CARLO_N = 300
dt = 0.1
pop_size = 30
n_gen = 50
seed = 42
p_acq_re = 0.95

# 显式定义 11 维变量的上限 (下限统一为 0)
MAX_VALUES = np.array([
    0.4,  # 0: B_σ_az (°)
    100.0,  # 1: C_pos (m)
    2.0,  # 2: C_vel (m/s)
    0.5,  # 3: C_att (°)
    0.1,  # 4: C_acc_bias (m/s²)
    2000.0,  # 5: C_acc_scale (ppm)
    0.1,  # 6: C_gyro_bias (°/s)
    2000.0,  # 7: C_gyro_scale (ppm)
    20000.0,  # 8: UAV_X (m)
    20000.0,  # 9: UAV_Y (m)
    3.0  # 10: Delay (s)
])

BOUNDS_LOWER = np.zeros(11)  # 11维变量的下界统一为0
BOUNDS_UPPER = MAX_VALUES

# 变量名称列表 (用于CSV表头和结果打印)
VAR_NAMES = [
    "Radar_Az_Deg", "INS_Pos_m", "INS_Vel_ms", "INS_Att_Deg",
    "Acc_Bias_ms2", "Acc_Scale_ppm", "Gyro_Bias_Degs", "Gyro_Scale_ppm",
    "UAV_X_m", "UAV_Y_m", "Comm_Delay_s"
]

# ================= 2. 成本函数与映射 =================
def calculate_cost_11(x):
    weights = np.array([12, 2, 2, 4, 1, 1, 2, 2, 3, 3, 12])
    """
    # 0: B_σ_az (°)  12
    # 1: C_pos (m)  2
    # 2: C_vel (m/s) 2
    # 3: C_att (°) 4
    # 4: C_acc_bias (m/s²) 1
    # 5: C_acc_scale (ppm) 1
    # 6: C_gyro_bias (°/s) 2
    # 7: C_gyro_scale (ppm) 2
    # 8: UAV_X (m) 3
    # 9: UAV_Y (m) 3
    # 10: Delay (s) 12
    """
    b = 1.0 / MAX_VALUES
    cost_elements = weights * np.exp(-b * x)
    return np.sum(cost_elements)


def map_11var_to_dict(x):
    return {
        # 【优化变量部分】（键名须与 precision_eval_gui.run_single_simulation 一致）
        "【误差因素】制导机雷达精度_测角误差 σ_az(°)": x[0],
        "【误差因素】机载惯导精度_初始对准位置标准差 σ(m)": x[1],
        "【误差因素】机载惯导精度_初始对准速度标准差 σ(m/s)": x[2],
        "【误差因素】机载惯导精度_初始对准姿态标准差 σ(°)": x[3],
        "【误差因素】机载惯导精度_加速度计常值漂移(m/s²)": x[4],
        "【误差因素】机载惯导精度_加速度计标度因数误差(ppm)": x[5],
        "【误差因素】机载惯导精度_陀螺仪常值漂移(°/s)": x[6],
        "【误差因素】机载惯导精度_陀螺仪标度因数误差(ppm)": x[7],
        "【初始态势参数】无人机(制导)_X(m)": x[8],
        "【初始态势参数】无人机(制导)_Y(m)": x[9],
        "【误差因素】数据链性能_数据链通信时延 Delay(s)": x[10],

        # 固定参数部分
        "【误差因素】制导机雷达精度_测距误差 σ_r(m)": 150,
        "【误差因素】机载惯导精度_加速度计噪声(m/s²)": 0.0001,
        "【误差因素】机载惯导精度_陀螺仪噪声(°/s)": 0.0001,
        "【误差因素】弹载惯导精度_加速度计常值漂移(m/s²)": 0.01,
        "【误差因素】弹载惯导精度_加速度计噪声(m/s²)": 0.01,
        "【误差因素】弹载惯导精度_加速度计标度因数误差(ppm)": 1000.0,
        "【误差因素】弹载惯导精度_陀螺仪常值漂移(°/s)": 0.005,
        "【误差因素】弹载惯导精度_陀螺仪噪声(°/s)": 0.005,
        "【误差因素】弹载惯导精度_陀螺仪标度因数误差(ppm)": 1000.0,

        "【初始态势参数】无人机(制导)_Z(m)": -10000.0,
        "【初始态势参数】无人机(制导)_V(m/s)": 200.0,
        "【初始态势参数】预警机(探测)_X(m)": -100000.0,
        "【初始态势参数】预警机(探测)_Y(m)": 0.0,
        "【初始态势参数】预警机(探测)_Z(m)": -10000.0,
        "【初始态势参数】预警机(探测)_V(m/s)": 200.0,
        "【初始态势参数】发射机_X(m)": 0.0,
        "【初始态势参数】发射机_Y(m)": 0.0,
        "【初始态势参数】发射机_Z(m)": -10000.0,
        "【初始态势参数】发射机_V(m/s)": 300.0,
        "【初始态势参数】敌机(目标)_X(m)": 30000.0,
        "【初始态势参数】敌机(目标)_Y(m)": 20000.0,
        "【初始态势参数】敌机(目标)_Z(m)": -10000.0,
        "【初始态势参数】敌机(目标)_V(m/s)": 250.0,
        "【初始态势参数】敌机(目标)_Theta(°)": 0.0,
        "【初始态势参数】敌机(目标)_Phi(°)": -30.0,
        "【误差因素】导弹初始传递对准_失准角 σ_align(角分)": 15.0,
        "【误差因素】数据链性能_数据链更新周期 D(s)": 0.5,
        "【仿真控制参数】_仿真步长": dt,
    }


# ================= 3. 问题定义 =================
class HighDimAllocationProblem(Problem):
    def __init__(self, **kwargs):
        super().__init__(n_var=11,
                         n_obj=1,
                         n_ieq_constr=1,
                         xl=BOUNDS_LOWER,
                         xu=BOUNDS_UPPER,
                         **kwargs)
        self.cpu_count = mp.cpu_count()

    def _evaluate(self, X, out, *args, **kwargs):
        pop_size = X.shape[0]
        costs, pacqs = np.zeros(pop_size), np.zeros(pop_size)
        tasks = []
        for i in range(pop_size):
            costs[i] = calculate_cost_11(X[i])
            p_dict = map_11var_to_dict(X[i])
            for s in range(MONTE_CARLO_N):
                tasks.append((p_dict, int(time.time() * 1000 + i * 100 + s) % 4294967295))

        with mp.Pool(processes=self.cpu_count) as pool:
            results = pool.map(run_single_simulation, tasks)

        for i in range(pop_size):
            p_res = results[i * MONTE_CARLO_N: (i + 1) * MONTE_CARLO_N]
            pacqs[i] = sum([1 for res in p_res if res[0] is True]) / MONTE_CARLO_N

        out["F"] = costs
        out["G"] = p_acq_re - pacqs

# ================= 4. 回调函数 =================
class OptimizationTrackingCallback(Callback):
    def __init__(self, results_dir, timestamp):
        super().__init__()
        self.history = []
        self.csv_path = os.path.join(results_dir, f"generation_logs_{timestamp}.csv")

        # 扩充表头，无论是否可行都会记录关键信息
        with open(self.csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            header = [
                "Generation", "Best_Cost", "P_acq", "Min_CV",
                "Feasible_Count", "Total_Pop"
            ] + VAR_NAMES
            writer.writerow(header)

    def notify(self, algorithm):
        gen = algorithm.n_gen
        pop = algorithm.pop
        X, F, CV = pop.get("X", "F", "CV")

        # CV 形状为 (n, 1)，约束违反值越小越好（<=0 即可行）
        feasible_mask = (CV <= 0).flatten()
        n_feasible = np.sum(feasible_mask)
        total_pop = len(feasible_mask)

        # 找出当前代中约束违反最小的个体（无论是否可行）
        best_idx_overall = np.argmin(CV.flatten())          # 最小 CV 的索引
        best_x_overall = X[best_idx_overall]
        best_f_overall = F[best_idx_overall][0]
        best_cv_overall = CV.flatten()[best_idx_overall]

        if n_feasible > 0:
            # 如果有可行解，则进一步从中选成本最低的
            feasible_indices = np.where(feasible_mask)[0]
            best_feasible_idx = feasible_indices[np.argmin(F[feasible_mask])]
            best_cost = F[best_feasible_idx][0]
            best_vars = X[best_feasible_idx]
            best_cv = CV[best_feasible_idx][0]
            pacq = p_acq_re - best_cv   # 实际截获概率
        else:
            # 没有可行解时，用整体最优（约束违反最小）的个体代替
            best_cost = best_f_overall
            best_vars = best_x_overall
            pacq = p_acq_re - best_cv_overall
            best_cv = best_cv_overall

        # 统一写入 CSV
        with open(self.csv_path, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            row = [
                gen,
                f"{best_cost:.4f}",
                f"{pacq:.4f}",
                f"{best_cv_overall:.6f}",
                n_feasible,
                total_pop
            ] + [f"{v:.6f}" for v in best_vars]
            writer.writerow(row)

        # 记录到 history
        self.history.append([gen, best_cost, pacq])

        # 详细打印输出
        status = "Feasible" if n_feasible > 0 else "Infeasible"
        print(
            f"[{time.strftime('%H:%M:%S')}] "
            f">>> Gen {gen:02d} [{status}]: "
            f"Cost = {best_cost:.4f}, "
            f"P_acq = {pacq:.4f} (min CV = {best_cv_overall:.4f}), "
            f"Feasible = {n_feasible}/{total_pop}"
        )


# ================= 5. 绘图与主流程 =================
def plot_results(history, results_dir, timestamp):
    data = np.array(history)
    valid = ~np.isnan(data[:, 1])
    if not np.any(valid): return

    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(data[valid, 0], data[valid, 1], 'r-o', markersize=4, label='Min Cost')
    ax1.set_xlabel('Generation', fontsize=12)
    ax1.set_ylabel('Total Cost', color='r', fontsize=12)
    ax1.tick_params(axis='y', labelcolor='r')
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(data[valid, 0], data[valid, 2], 'b-s', markersize=4, label='P_acq')
    ax2.axhline(y=p_acq_re, color='k', linestyle='--', label='Threshold 0.95')
    ax2.set_ylabel('Interception Probability', color='b', fontsize=12)
    ax2.tick_params(axis='y', labelcolor='b')

    plt.title("PSO Optimization Convergence (11 Variables)", fontsize=14)
    plt.savefig(os.path.join(results_dir, f"convergence_{timestamp}.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    RESULTS_DIR = "PSO_experiment_results"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

    mp.freeze_support()

    problem = HighDimAllocationProblem()
    algorithm = PSO(pop_size=pop_size, sampling=LHS())
    callback = OptimizationTrackingCallback(RESULTS_DIR, TIMESTAMP)

    print(f"开始优化任务，记录文件: {callback.csv_path}")
    res = minimize(problem, algorithm, termination=('n_gen', n_gen), seed=seed, callback=callback, verbose=False)

    if len(callback.history) > 0:
        plot_results(callback.history, RESULTS_DIR, TIMESTAMP)

    if res.X is not None and res.F is not None and res.G is not None:
        print("\n优化结束！最优参数已保存至CSV并打印如下：")
        for n, v in zip(VAR_NAMES, res.X):
            print(f"  {n}: {v:.6f}")
        print(f"最终成本: {res.F[0]:.4f}, 截获概率: {p_acq_re - res.G[0]:.4f}")
    else:
        print("\n未能找到可行解。")
