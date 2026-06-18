# 模块依赖关系图

## 导入关系图 (Mermaid)

```mermaid
graph TD
    utils[utils.py<br/>ObjectState, Maneuver,<br/>DynamicManeuver, ERROR_LEVELS]
    sensors[sensors.py<br/>INSErrorModel, RadarErrorModel]
    datalink[datalink.py<br/>DatalinkPacket, Datalink]

    plane[plane.py<br/>Plane]
    missile[missile.py<br/>Missile]

    precision_eval_gui[precision_eval_gui.py<br/>PrecisionEvalApp]
    compare_gui[compare_gui.py<br/>PrecisionEvalApp]
    error_allocation[error_allocation_experiment.py<br/>PrecisionEvalApp]
    ANOVA_sens[ANOVA_sensitivity_analysis.py]
    ANOVA_check[ANOVA_orthogonal_table_checker.py]
    Sobol_sens[Sobol_sensitivity_analysis.py]
    PSO[PSO_error_allocation.py]
    draw[draw.py]

    utils --> plane
    utils --> missile
    utils --> precision_eval_gui
    utils --> compare_gui
    utils --> error_allocation
    utils --> ANOVA_sens
    utils --> ANOVA_check
    utils --> Sobol_sens

    sensors --> plane
    sensors --> missile
    sensors --> precision_eval_gui
    sensors --> compare_gui
    sensors --> error_allocation
    sensors --> ANOVA_sens

    datalink --> plane
    datalink --> missile

    plane --> missile
    plane --> precision_eval_gui
    plane --> compare_gui
    plane --> error_allocation
    plane --> ANOVA_sens

    missile --> precision_eval_gui
    missile --> compare_gui
    missile --> error_allocation
    missile --> ANOVA_sens
    missile --> PSO

    error_allocation --> Sobol_sens
    error_allocation --> PSO
```

## 核心类关系图

```mermaid
classDiagram
    class ObjectState {
        +float x
        +float y
        +float z
        +float v
        +float theta
        +float phi
    }

    class Maneuver {
        <<enumeration>>
        UNIFORM_STRAIGHT
        UNIFORM_LEFT
        UNIFORM_RIGHT
        SNAKE
    }

    class DynamicManeuver {
        +pure_pursuit(target) dict
        +turn_to_heading(phi_target, phi_current) dict
    }

    class INSErrorModel {
        +float dt
        +apply_transfer_alignment()
        +step(true_state) hat_state
    }

    class RadarErrorModel {
        +measure(true_pos) measured_pos
    }

    class DatalinkPacket {
        +float timestamp
        +array target_state
    }

    class Datalink {
        +push(t, target_state)
        +get_latest_delayed_info(t) DatalinkPacket
    }

    class Plane {
        +float x, y, z, v, theta, phi
        +str role
        +set_sensors()
        +dynamic()
        +update_datalink()
        +is_target_detected()
        +try_capture_target()
        +is_missile_launch()
    }

    class Missile {
        +str guidance_phase
        +str status
        +float fov_max_deg
        +float seeker_activation_distance
        +update_guidance_info()
        +dynamic()
    }

    ObjectState <.. Plane : 使用
    INSErrorModel <.. Plane : 包含
    RadarErrorModel <.. Plane : 包含
    Datalink <.. Plane : 包含
    Plane <|-- Missile : 继承/扩展
```

## 杀伤链状态机

```mermaid
stateDiagram-v2
    [*] --> FIND
    FIND --> FIX : 预警机探测到目标
    FIX --> TRACK : 制导机成功定位目标
    TRACK --> TARGET : 满足导弹发射条件
    TARGET --> ENGAGE : 导弹发射
    ENGAGE --> ASSESS : 导弹进入末制导
    ASSESS --> [*] : 截获成功/失败
```
