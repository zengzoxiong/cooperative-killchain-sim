import numpy as np
from collections import Counter
from itertools import combinations

def check_column_balance(arr):
    """
    检查正交表每一列的均衡性，返回每列的水平分布。
    :param arr: 输入的二维数组，行表示试验组合，列表示因素。
    :return: 每列的水平分布统计结果列表，每个元素是一个字
    """
    n_cols = arr.shape[1]
    col_balance = []
    for col in range(n_cols):
        counts = Counter(arr[:, col])
        col_balance.append(dict(counts))
    return col_balance

def check_pairwise_orthogonality(arr, level=4):
    """
    检查正交表任意两列的正交性，返回不正交的列对和组合。
    :param arr: 输入的二维数组，行表示试验组合，列表示因素。
    :param level: 每个因素的水平数，默认为4。
    :return: 是否正交的布尔值，以及不正交的列对和
    """
    n_rows, n_cols = arr.shape
    is_orthogonal = True
    not_orthogonal_pairs = []
    expected = n_rows // (level * level)
    for col1, col2 in combinations(range(n_cols), 2):
        pairs = list(zip(arr[:, col1], arr[:, col2]))
        counts = Counter(pairs)
        for comb in [(i, j) for i in range(1, level+1) for j in range(1, level+1)]:
            if counts[comb] != expected:
                not_orthogonal_pairs.append((col1+1, col2+1, comb, counts[comb]))
                is_orthogonal = False
    return is_orthogonal, not_orthogonal_pairs

def print_orthogonal_table_summary(arr, level=4):
    """
    打印正交表的维度、单列均衡性检查结果、两列正交性检查结果，并给出最终结论。
    :param arr: 输入的二维数组，行表示试验组合，列表示因素。
    :param level: 每个因素的水平数，默认为4。
    :return: 无返回值，直接打印结果。
    """
    print("矩阵维度:", arr.shape)
    print("\n【单列均衡性检查】")
    col_balance = check_column_balance(arr)
    for idx, counts in enumerate(col_balance):
        print(f"列 {idx+1}: {counts}")
    print("\n【两列正交性检查】")
    is_orthogonal, not_orthogonal_pairs = check_pairwise_orthogonality(arr, level)
    for col1, col2, comb, count in not_orthogonal_pairs:
        print(f"[X] 列 {col1} & 列 {col2} 不正交: {comb} 出现 {count} 次")
    print("\n最终结论：")
    if is_orthogonal:
        print("[OK] 该矩阵是正交表（两列完全正交）")
    else:
        print("[X] 该矩阵不是正交表")

if __name__ == "__main__":
    # 测试正交表
    L32_4_7_MATRIX = [
        [1, 1, 1, 1, 1, 1, 1], [1, 2, 2, 2, 2, 2, 2], [1, 3, 3, 3, 3, 3, 3], [1, 4, 4, 4, 4, 4, 4],
        [2, 1, 2, 1, 2, 3, 3], [2, 2, 1, 2, 1, 4, 4], [2, 3, 4, 3, 4, 1, 1], [2, 4, 3, 4, 3, 2, 2],
        [3, 1, 3, 2, 4, 1, 2], [3, 2, 4, 1, 3, 2, 1], [3, 3, 1, 4, 2, 3, 4], [3, 4, 2, 3, 1, 4, 3],
        [4, 1, 4, 2, 3, 3, 4], [4, 2, 3, 1, 4, 4, 3], [4, 3, 2, 4, 1, 1, 2], [4, 4, 1, 3, 2, 2, 1],
        [1, 1, 1, 4, 4, 2, 3], [1, 2, 2, 3, 3, 1, 4], [1, 3, 3, 2, 2, 4, 1], [1, 4, 4, 1, 1, 3, 2],
        [2, 1, 2, 4, 3, 4, 1], [2, 2, 1, 3, 4, 3, 2], [2, 3, 4, 2, 1, 2, 3], [2, 4, 3, 1, 2, 1, 4],
        [3, 1, 3, 3, 1, 2, 4], [3, 2, 4, 4, 2, 1, 3], [3, 3, 1, 1, 3, 4, 2], [3, 4, 2, 2, 4, 3, 1],
        [4, 1, 4, 3, 2, 4, 2], [4, 2, 3, 4, 1, 3, 1], [4, 3, 2, 1, 4, 2, 4], [4, 4, 1, 2, 3, 1, 3]
    ]
    arr_test = np.array(L32_4_7_MATRIX)
    print_orthogonal_table_summary(arr_test, level=4)
