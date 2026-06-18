# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

基于蒙特卡洛方法的编队协同空战杀伤链精度评估与分配系统。仿真从预警机探测、无人机制导、导弹发射到末制导截获的完整杀伤链流程，支持灵敏度分析（ANOVA/Sobol）和误差分配优化（PSO），通过 GUI 进行交互式参数配置和结果可视化。

## 常用命令

```bash
# 环境准备
python -m venv .venv
pip install -r requirements.txt

# 运行主 GUI 评估系统
python src/precision_eval_gui.py

# 运行实验脚本
python experiments/compare_gui.py                # 协同/单机对比实验 GUI
python experiments/ANOVA_sensitivity_analysis.py  # ANOVA 正交实验灵敏度分析
python experiments/Sobol_sensitivity_analysis.py  # Sobol 全局灵敏度分析
python experiments/PSO_error_allocation.py        # PSO 误差分配优化
python experiments/draw.py                        # 实验结果绘图
```

## 仿真架构

### 杀伤链状态机（核心流程）

```
FIND → FIX → TRACK → TARGET → ENGAGE → ASSESS
```

每个阶段的逻辑在 [precision_eval_gui.py](src/precision_eval_gui.py) 的 `run_single_simulation()` 中实现：
- **FIND**：预警机（DETECTOR）搜索目标，发现后通过数据链广播
- **FIX**：制导无人机（GUIDER）根据预警机的粗略坐标执行纯追踪，尝试用机载雷达捕获目标
- **TRACK/TARGET**：制导机持续跟踪目标并通过数据链更新目标信息
- **ENGAGE**：发射机（LAUNCHER）判定射程后发射导弹，导弹进入中段制导
- **ASSESS**：导弹导引头开机截获判定，计算指向误差

### 核心类关系

```
ObjectState (NED 坐标系状态数据类)
    ↓ 被使用
Plane (三自由度质点飞机模型)
    ├── set_sensors(INSErrorModel, RadarErrorModel)
    ├── dynamic(controls) — ODE 积分步进
    ├── update_datalink() — 探测目标并推送数据链
    ├── try_capture_target() — 制导机雷达视场判定
    ├── is_missile_launch() — 发射机射程判定
    └── is_target_detected() — 预警机搜索判定

Missile (三自由度质点导弹模型，独立类，不继承 Plane)
    ├── set_sensors(INSErrorModel)
    ├── dynamic() — 内部自动解算控制量
    ├── update_guidance_info() — 中末制导交班与阶段切换
    └── check_status() — 命中/脱靶/坠毁判定

INSErrorModel — 惯导误差模型（IMU 器件误差 + 惯导解算）
RadarErrorModel — 雷达探测误差模型（测距/测角/测速）
DataLink — 数据链通信模型（时延 + 离散更新周期）
```

### 坐标系约定

- **NED**（北-东-地）：`x` 北向，`y` 东向，`z` 向下（`z < 0` 表示高度）
- 航迹倾角 `theta`：仰头为正，范围 `-π/2 ~ π/2`
- 航向角 `phi`：正北为 0，顺时针增加，范围 `0 ~ 2π`
- 速度限幅：飞机 `100~400 m/s`，导弹 `100~1500 m/s`

### 误差耦合链路

```
惯导(INSErrorModel) → 产生自身位置/速度/姿态误差
    ↓ 影响
雷达(RadarErrorModel) → 使用惯导姿态做坐标变换，误差耦合
    ↓ 传递
数据链(DataLink) → 传输带误差的目标状态 + 通信时延
    ↓ 传递
传递对准(apply_transfer_alignment) → 载机误差 + 失准角 → 导弹惯导
    ↓ 影响
导弹中制导 → 数据链外推目标 → 导引头开机截获判定
```

### 导弹制导阶段

导弹制导分三段（见 [missile.py](src/missile.py) `update_guidance_info()`）：
1. **INITIAL**：脱离载机后不可控飞行（默认 1 秒）
2. **MID_COURSE**：数据链制导，匀速外推目标位置，到达开机距离（6km）时进行截获判定
3. **TERMINAL**：导引头锁定真实目标，比例导引（PN）制导

截获判定：导弹天线指向矢量与真实目标矢量的夹角 ≤ 导引头半视场角（默认 3°）即截获成功。

## 开发规范

- Python 3.10+，UTF-8 编码
- 命名：camelCase（变量/函数），PascalCase（类），UPPER_SNAKE（常量）
- 注释：中文，Sphinx 风格文档字符串
- 绘图：`SimHei` / `Microsoft YaHei` 字体（防中文乱码），已全局设置
- 坐标系：全程 NED，不要混用其他坐标系

## 实验脚本说明

实验脚本在 `experiments/` 目录下，均通过 `sys.path.insert` 引用 `src/` 模块。各脚本独立运行，互不依赖（Sobol 分析复用 ANOVA 的仿真函数除外）。实验结果输出到各自的 `*_results/` 或 `*_experiment_results/` 目录。

| 脚本 | 方法 | 输出 |
|------|------|------|
| ANOVA_sensitivity_analysis.py | L32 正交表，7 因素 4 水平 | CSV + 图表 |
| Sobol_sensitivity_analysis.py | SALib Sobol 序列采样 | CSV + 灵敏度指数 |
| PSO_error_allocation.py | pymoo PSO 优化 | CSV + 收敛曲线 |
| compare_gui.py | Tkinter GUI，单机/协同对比 | 实时绘图 + 日志 |
| draw.py | 硬编码数据绘图 | 论文配图 |
