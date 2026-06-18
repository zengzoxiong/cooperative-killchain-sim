import csv
import os
import sys
import time
from datetime import datetime
import multiprocessing as mp
import numpy as np
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze
from tqdm.auto import tqdm

# 将项目根目录加入 Python 搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from experiments.ANOVA_sensitivity_analysis import run_single_simulation
from src.utils import ERROR_LEVELS


FACTOR_KEYS = [
    "A_GuiderRadarDist",
    "B_GuiderRadarAngle",
    "C_PlaneINS",
    "D_MissileINS",
    "E_FormationGeometry",
    "F_DatalinkDelay",
    "G_TransferAlignErr",
]


FACTOR_NAMES = [
    "A(雷达测距)",
    "B(雷达测角)",
    "C(载机INS)",
    "D(导弹INS)",
    "E(空间态势)",
    "F(数据链时延)",
    "G(传递对准)",
]


def _compute_bounds(level_def):
    """
    从 ERROR_LEVELS 的4水平定义提取连续插值边界。
    :param level_def: ERROR_LEVELS 中某因素的4水平定义，可能是数值列表或字典（包含多个子参数）。
    :return: 如果是数值列表，返回 (min, max) 元组；如果是字典，返回 {子参数: (min, max)} 的字典。
    """
    level_values = list(level_def.values())
    first = level_values[0]
    if isinstance(first, dict):
        return {
            k: (float(min(v[k] for v in level_values)), float(max(v[k] for v in level_values)))
            for k in first.keys()
        }
    return float(min(level_values)), float(max(level_values))


def _lerp(min_val:float, max_val:float, alpha:float):
    """
        线性插值函数。
        :param min_val:区间下界
        :param max_val:区间上界
        :param alpha:归一化位置，通常在 [0, 1]。
        :return 从 [0,1] 映射到 [min_val,max_val] 的连续值。
    """
    return min_val + (max_val - min_val) * alpha

def _exp_lerp(min_val:float, max_val:float, alpha:float):
    """
        对数线性（指数）插值函数。
    """
    if min_val <= 0 or max_val <= 0:
        return _lerp(min_val, max_val, alpha)
    return np.exp(_lerp(np.log(min_val), np.log(max_val), alpha))

def sample_to_params(sample_7d):
    """
    将[0,1]^7连续采样点映射为 run_single_simulation 所需参数元组。
    :param sample_7d: 长度为7的连续向量，每个元素取值[0,1]
    :return: 包含7因素对应参数的元组
    """
    a_u, b_u, c_u, d_u, e_u, f_u, g_u = [float(v) for v in sample_7d]

    radar_dist = {
        "sigma_r": _lerp(*A_RADAR_DIST_BOUNDS, a_u),
    }

    angle_val = _lerp(*B_RADAR_ANGLE_BOUNDS, b_u)
    radar_angle = {
        "sigma_az_deg": angle_val,
        "sigma_el_deg": angle_val,
    }

    plane_ins = {
        k: (_exp_lerp(v_min, v_max, c_u) if v_min > 0 and (v_max / v_min >= 10.0) else _lerp(v_min, v_max, c_u))
        for k, (v_min, v_max) in C_PLANE_INS_BOUNDS.items()
    }

    missile_ins = {
        k: (_exp_lerp(v_min, v_max, d_u) if v_min > 0 and (v_max / v_min >= 10.0) else _lerp(v_min, v_max, d_u))
        for k, (v_min, v_max) in D_MISSILE_INS_BOUNDS.items()
    }

    geometry_params = {
        "det_x": _lerp(*E_GEOMETRY_BOUNDS["det_x"], e_u),
        "det_y": _lerp(*E_GEOMETRY_BOUNDS["det_y"], e_u),
    }

    delay_time = _lerp(*F_DATALINK_DELAY_BOUNDS, f_u)
    align_err = _lerp(*G_TRANSFER_ALIGN_ERR_BOUNDS, g_u)

    return (
        radar_dist,
        radar_angle,
        plane_ins,
        missile_ins,
        geometry_params,
        delay_time,
        align_err,
    )


def estimate_probability(sample_7d, num_monte_carlo:int, dt:float, pool, seed):
    """
    对一个连续样本点执行蒙特卡洛，返回截获概率。
    :param sample_7d: 长度为7的连续向量，每个元素取值[0,1]
    :param num_monte_carlo: 每个水平组合的蒙特卡洛仿真次数
    :param dt: 仿真步长
    :param pool: 多进程池对象，用于并行执行仿真
    :param seed: 随机种子
    :return: 截获概率：0~1。
    """
    params = sample_to_params(sample_7d) # 将连续样本映射为仿真参数

    rng = np.random.default_rng(seed) # 固定主种子
    seeds = rng.integers(0, np.iinfo(np.uint32).max, size=num_monte_carlo, dtype=np.uint32).tolist()

    params_list = [(params, dt, False, sim_seed) for sim_seed in seeds]
    results = pool.starmap(run_single_simulation, params_list) # 并行执行蒙特卡洛仿真，得到每次仿真的截获结果（0或1）
    return float(sum(results) / num_monte_carlo)


def evaluate_matrix(sample_matrix, num_monte_carlo: int, dt: float, pool, title, seed):
    """
    批量评估连续样本矩阵，输出每一行对应的截获概率。
    :param sample_matrix:   形状为 (N, 7) 的连续样本矩阵，每行是一个[0,1]^7的样本点
    :param num_monte_carlo: 每个样本点的蒙特卡洛仿真次数
    :param dt:  仿真步长
    :param pool:    多进程池对象，用于并行执行仿真
    :param title:   评估阶段标题，用于打印输出
    :param seed:   随机种子
    :return:    长度为N的数组，每个元素是对应行样本的截获概率
    """
    outputs = np.zeros(sample_matrix.shape[0], dtype=float)
    matrix_t0 = time.time()
    progress = tqdm(total=sample_matrix.shape[0], desc=title, unit="sample", dynamic_ncols=True)

    for idx, row in enumerate(sample_matrix):
        row_t0 = time.time()
        outputs[idx] = estimate_probability(row, num_monte_carlo, dt, pool, seed)
        row_elapsed = time.time() - row_t0
        matrix_elapsed = time.time() - matrix_t0
        progress.set_postfix({"row_s": f"{row_elapsed:.2f}", "total_s": f"{matrix_elapsed:.2f}"})
        progress.update(1)

    progress.close()

    return outputs


def sobol_indices(num_base_samples:int=64, num_monte_carlo:int=1000, dt:float=0.02, seed:float=42, save_dir="Sobol_experiment_results"):
    """
    基于连续区间[0,1]^7映射的 SALib Sobol 指数估计。
    :param save_dir:
    :param num_base_samples:
    :param num_monte_carlo:
    :param dt: 单步仿真步长
    :param seed：随机种子
    :return:  S1: 一阶敏感度指数数组，长度为7
              ST: 总效应敏感度指数数组，长度为7
    """
    # SALib 的问题定义：7个连续因素，统一在[0,1]上采样，再由 sample_to_params 映射到物理参数空间
    problem = {
        "num_vars": len(FACTOR_KEYS),
        "names": FACTOR_KEYS,
        "bounds": [[0.0, 1.0]] * len(FACTOR_KEYS),
    }

    # SALib 按 Sobol/Saltelli 方案直接生成用于指数估计的总样本矩阵
    sample_matrix = sobol_sample.sample(
        problem,
        N=num_base_samples,
        calc_second_order=False,
        scramble=True,
        seed=seed,
    )

    pool_size = mp.cpu_count()
    print(f"使用进程数: {pool_size}")
    print(f"Sobol基样本数: {num_base_samples}, 每点蒙特卡洛次数: {num_monte_carlo}")
    print(f"SALib总评估样本数: {sample_matrix.shape[0]}")

    with mp.Pool(processes=pool_size) as pool:
        block_t0 = time.time()
        Y = evaluate_matrix(sample_matrix, num_monte_carlo, dt, pool, "评估SALib样本矩阵", seed)
        print(f"评估SALib样本矩阵完成，总耗时: {time.time() - block_t0:.2f}s")

    # 保存 A、B、ABi 到 CSV 文件
    os.makedirs(save_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    abi_filename = f"Sobol_ABi_{ts}.csv"
    abi_path = os.path.join(save_dir, abi_filename)

    with open(abi_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["A_GuiderRadarDist", "B_GuiderRadarAngle", "ABi"])  # 表头
        for i in range(sample_matrix.shape[0]):
            a_val = sample_matrix[i, 0]
            b_val = sample_matrix[i, 1]
            abi_val = a_val * b_val  # ABi = A × B
            writer.writerow([a_val, b_val, abi_val])

    print(f"A、B、ABi 数据已保存至: {os.path.abspath(abi_path)}")

    # SALib 统一计算一阶与总效应指数
    si = sobol_analyze.analyze(
        problem,
        Y,
        calc_second_order=False,
        print_to_console=False,
    )
    # 处理数组中的非数值（NaN）和无穷大值（inf）,避免报错
    S1 = np.nan_to_num(np.asarray(si["S1"], dtype=float), nan=0.0)
    ST = np.nan_to_num(np.asarray(si["ST"], dtype=float), nan=0.0)
    return S1, ST


def save_and_print_results(S1, ST, save_dir="Sobol_experiment_results"):
    """

    :param S1:
    :param ST:
    :param save_dir:
    :return:
    """
    print("\n--- Sobol 灵敏度分析结果 ---")
    print(f"{'因素':<14} | {'S1(一阶)':<12} | {'ST(总效应)':<12}")
    print("-" * 46)
    for name, s1, st in zip(FACTOR_NAMES, S1, ST):
        print(f"{name:<14} | {s1:<12.6f} | {st:<12.6f}")
    os.makedirs(save_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    file_path = os.path.join(save_dir, f"Sobol_results_{ts}.csv")

    with open(file_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["因素", "S1(一阶)", "ST(总效应)"])
        for name, s1, st in zip(FACTOR_NAMES, S1, ST):
            writer.writerow([name, f"{s1:.6f}", f"{st:.6f}"])

    print(f"\nSobol结果已保存至: {os.path.abspath(file_path)}")


if __name__ == "__main__":
    print("==========================================================================")
    print(" Sobol 法灵敏度分析 - 基于连续区间映射的 Saltelli 估计")
    print("==========================================================================")

    A_RADAR_DIST_BOUNDS = _compute_bounds(ERROR_LEVELS["A_GuiderRadarDist"])["sigma_r"]
    B_RADAR_ANGLE_BOUNDS = _compute_bounds(ERROR_LEVELS["B_GuiderRadarAngle"])["sigma_az_deg"]
    C_PLANE_INS_BOUNDS = _compute_bounds(ERROR_LEVELS["C_PlaneINS"])
    D_MISSILE_INS_BOUNDS = _compute_bounds(ERROR_LEVELS["D_MissileINS"])
    E_GEOMETRY_BOUNDS = _compute_bounds(ERROR_LEVELS["E_FormationGeometry"])
    F_DATALINK_DELAY_BOUNDS = _compute_bounds(ERROR_LEVELS["F_DatalinkDelay"])
    G_TRANSFER_ALIGN_ERR_BOUNDS = _compute_bounds(ERROR_LEVELS["G_TransferAlignErr"])

    start_time = time.time()
    S1, ST = sobol_indices(
        num_base_samples=512,   # Sobol基样本数N
        num_monte_carlo=200, # 每个样本点蒙特卡洛次数
        dt=0.1, # 仿真步长
        seed=42, # 固定种子
    )
    elapsed = time.time() - start_time # 记录总耗时
    save_and_print_results(S1, ST)
    print(f"总耗时: {elapsed:.2f} 秒")
