# 项目指引 — 编队协同空战杀伤链精度评估系统

## 项目简介

本项目是西北工业大学本科毕业设计，基于蒙特卡洛方法对编队协同空战杀伤链进行精度评估。系统仿真了从预警机探测、无人机制导、导弹发射到末制导截获的完整杀伤链流程，并通过 GUI 界面进行交互式参数配置和结果可视化。

## 代码结构

```
├── src/                          # 核心仿真模块
│   ├── utils.py                  # 基础数据结构（ObjectState, Maneuver, DynamicManeuver）
│   ├── sensors.py                # 传感器误差模型（INS, Radar）
│   ├── datalink.py               # 数据链通信模型
│   ├── plane.py                  # 飞机平台模型（Plane 类）
│   ├── missile.py                # 导弹制导模型（Missile 类）
│   └── precision_eval_gui.py     # 主 GUI 评估应用
├── experiments/                  # 实验脚本
│   ├── ANOVA_sensitivity_analysis.py    # ANOVA 正交实验灵敏度分析
│   ├── ANOVA_orthogonal_table_checker.py # 正交表验证工具
│   ├── Sobol_sensitivity_analysis.py    # Sobol 全局灵敏度分析
│   ├── PSO_error_allocation.py          # PSO 误差分配优化
│   ├── error_allocation_experiment.py   # 误差分配实验 GUI
│   ├── compare_gui.py                   # 协同/单机对比实验 GUI
│   └── draw.py                          # 实验结果绘图
└── tests/                        # 测试文件
    └── test_imports.py           # 导入测试
```

## 运行指引

### 环境准备
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 运行 GUI 评估系统
```powershell
python src/precision_eval_gui.py
```

### 运行实验脚本
```powershell
python experiments/ANOVA_sensitivity_analysis.py
python experiments/draw.py
```

## 开发规范

- 语言：Python 3.10+
- 命名：小驼峰（camelCase）用于变量和函数，大驼峰（PascalCase）用于类
- 注释：中文，Sphinx 风格文档字符串
- 编码：UTF-8
- 绘图字体：SimHei / Microsoft YaHei（防止中文乱码）

## 核心类关系

```
ObjectState (数据类)
    ↓ 包含
Plane (飞机平台)
    ├── set_sensors(INSErrorModel, RadarErrorModel)
    ├── dynamic() / update_datalink()
    └── try_capture_target()
Missile (导弹，继承 Plane 部分逻辑)
    ├── update_guidance_info()
    └── dynamic()
```

## 杀伤链状态机

FIND → FIX → TRACK → TARGET → ENGAGE → ASSESS
