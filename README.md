# 编队协同空战杀伤链精度评估与分配系统

基于蒙特卡洛方法的编队协同空战杀伤链精度评估与误差分配系统。仿真从预警机探测、无人机制导、导弹发射到末制导截获的完整杀伤链流程，量化各环节传感器误差对最终截获精度的影响。

## 功能特性

- **完整杀伤链仿真**：FIND → FIX → TRACK → TARGET → ENGAGE → ASSESS 六阶段状态机
- **多平台协同**：预警机、制导无人机、发射机、目标机四平台协同作战仿真
- **误差源建模**：惯导误差（加速度计/陀螺仪偏置、噪声、标度因数）、雷达误差（测距/测角）、数据链时延、传递对准误差
- **蒙特卡洛评估**：支持动态样本量调整和置信区间控制
- **灵敏度分析**：ANOVA 正交实验（L32 正交表）、Sobol 全局灵敏度分析
- **误差分配优化**：基于 PSO 粒子群算法的最优误差分配
- **GUI 界面**：可视化参数配置、实时进度显示、多维度结果绘图

## 快速开始

### 环境要求

- Python 3.10+

### 安装

```bash
git clone https://github.com/zengzoxiong/cooperative-killchain-sim.git
cd cooperative-killchain-sim

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 运行

```bash
# 主 GUI 评估系统
python src/precision_eval_gui.py

# 协同/单机对比实验
python experiments/compare_gui.py

# ANOVA 灵敏度分析
python experiments/ANOVA_sensitivity_analysis.py

# Sobol 灵敏度分析
python experiments/Sobol_sensitivity_analysis.py

# PSO 误差分配优化
python experiments/PSO_error_allocation.py

# 实验结果绘图
python experiments/draw.py
```

## 项目结构

```
├── src/                              # 核心仿真模块
│   ├── utils.py                      # 基础数据结构与机动模型
│   ├── sensors.py                    # 传感器误差模型（INS、Radar）
│   ├── datalink.py                   # 数据链通信模型
│   ├── plane.py                      # 飞机平台模型
│   ├── missile.py                    # 导弹制导模型
│   └── precision_eval_gui.py         # 主 GUI 评估应用
├── experiments/                      # 实验脚本
│   ├── ANOVA_sensitivity_analysis.py # ANOVA 正交实验灵敏度分析
│   ├── ANOVA_orthogonal_table_checker.py  # 正交表验证工具
│   ├── Sobol_sensitivity_analysis.py # Sobol 全局灵敏度分析
│   ├── PSO_error_allocation.py       # PSO 误差分配优化
│   ├── error_allocation_experiment.py # 误差分配实验
│   ├── compare_gui.py                # 协同/单机对比实验 GUI
│   └── draw.py                       # 实验结果绘图
├── requirements.txt
└── pyproject.toml
```

## 技术栈

| 类别 | 技术 |
|------|------|
| 语言 | Python 3.10+ |
| 数值计算 | NumPy、SciPy |
| 数据处理 | Pandas |
| 绘图 | Matplotlib、Seaborn |
| 灵敏度分析 | SALib |
| GUI | Tkinter |
| 优化 | pymoo（PSO） |
| 并行 | multiprocessing |

## 坐标系约定

全程采用 NED（北-东-地）坐标系：
- `x` — 北向，`y` — 东向，`z` — 向下（`z < 0` 表示高度）
- 航迹倾角 `theta`：仰头为正，范围 `[-π/2, π/2]`
- 航向角 `phi`：正北为 0，顺时针增加，范围 `[0, 2π]`

## 许可证

本项目基于 [MIT 许可证](LICENSE) 开源。
