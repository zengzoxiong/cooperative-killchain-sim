# 编队协同空战杀伤链精度评估系统

> 西北工业大学本科毕业设计

基于蒙特卡洛方法的编队协同空战杀伤链精度评估系统，仿真从预警机探测、无人机制导、导弹发射到末制导截获的完整杀伤链流程。

## 功能特性

- **完整杀伤链仿真**：FIND → FIX → TRACK → TARGET → ENGAGE → ASSESS 六阶段状态机
- **多平台协同**：预警机、制导无人机、发射机、目标机四平台协同作战仿真
- **误差源建模**：惯导误差（INS）、雷达误差、数据链时延、传递对准误差等
- **蒙特卡洛评估**：支持动态样本量调整和置信区间控制
- **GUI 交互界面**：可视化参数配置、实时进度显示、多维度结果绘图
- **灵敏度分析**：ANOVA 正交实验、Sobol 全局灵敏度分析
- **误差分配优化**：基于 PSO 算法的误差分配优化

## 快速开始

### 环境要求

- Python 3.10+
- Windows / Linux / macOS

### 安装

```bash
# 克隆仓库
git clone https://github.com/zengzoxiong/NPU_CooperativeGuidance.git
cd NPU_CooperativeGuidance

# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境
# Windows PowerShell
.venv\Scripts\Activate.ps1
# Windows CMD
.venv\Scripts\activate.bat
# Linux/macOS
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt

# 以开发模式安装项目
pip install -e .
```

### 运行

```bash
# 启动主 GUI 评估系统
python src/precision_eval_gui.py

# 运行协同/单机对比实验
python experiments/compare_gui.py

# 运行 ANOVA 灵敏度分析
python experiments/ANOVA_sensitivity_analysis.py

# 运行 Sobol 灵敏度分析
python experiments/Sobol_sensitivity_analysis.py

# 生成实验结果图表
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
├── tests/                            # 测试文件
│   └── test_imports.py               # 导入测试
├── docs/                             # 文档
│   ├── architecture.md               # 架构说明（Mermaid 图）
│   └── module_dependencies.png       # 模块依赖关系图
├── requirements.txt                  # Python 依赖
├── pyproject.toml                    # 项目配置
└── CLAUDE.md                         # Claude Code 项目指引
```

## 技术栈

| 类别 | 技术 |
|------|------|
| 语言 | Python 3.13 |
| 数值计算 | NumPy、SciPy |
| 数据处理 | Pandas |
| 绘图 | Matplotlib、Seaborn |
| 灵敏度分析 | SALib |
| GUI | Tkinter |
| 优化 | pymoo（PSO） |
| 并行 | multiprocessing |

## 实验结果

### 导引头指向角度偏差

单机制导与协同制导模式下的导引头指向角度偏差对比分析。

### 灵敏度分析

- 机载惯导初始对准位置误差对截获概率的影响
- 雷达测角误差对截获概率的影响

## 许可证

本项目仅供学术研究使用。

## 作者

- **zengzoxiong** - 西北工业大学本科生
