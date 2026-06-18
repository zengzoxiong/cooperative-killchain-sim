# Cooperative Kill-Chain Simulation

Monte Carlo based precision evaluation and error allocation system for cooperative air-combat kill chains. Simulates the full engagement sequence — from early-warning detection, through UAV mid-course guidance and missile launch, to terminal seeker acquisition — and quantifies how sensor errors propagate through the chain.

## Features

- **Full kill-chain simulation**: FIND → FIX → TRACK → TARGET → ENGAGE → ASSESS state machine
- **Multi-platform cooperation**: early-warning aircraft, guidance UAV, launch aircraft, target
- **Error source modeling**: INS (accelerometer/gyro bias, noise, scale factor), radar (range/angle), data-link delay, transfer alignment
- **Monte Carlo evaluation**: dynamic sample-size adjustment with confidence-interval control
- **Sensitivity analysis**: ANOVA (L32 orthogonal table) and Sobol global sensitivity
- **Error allocation optimization**: PSO-based optimal error budget allocation
- **GUI interface**: interactive parameter configuration, real-time progress, multi-view result plots

## Quick Start

### Prerequisites

- Python 3.10+

### Installation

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

### Run

```bash
# Main GUI evaluation system
python src/precision_eval_gui.py

# Cooperative vs single-aircraft comparison experiment
python experiments/compare_gui.py

# ANOVA sensitivity analysis
python experiments/ANOVA_sensitivity_analysis.py

# Sobol sensitivity analysis
python experiments/Sobol_sensitivity_analysis.py

# PSO error allocation optimization
python experiments/PSO_error_allocation.py

# Generate publication figures
python experiments/draw.py
```

## Project Structure

```
├── src/                              # Core simulation modules
│   ├── utils.py                      # Data structures & maneuver models
│   ├── sensors.py                    # Sensor error models (INS, Radar)
│   ├── datalink.py                   # Data-link communication model
│   ├── plane.py                      # Aircraft platform model
│   ├── missile.py                    # Missile guidance model
│   └── precision_eval_gui.py         # Main GUI application
├── experiments/                      # Experiment scripts
│   ├── ANOVA_sensitivity_analysis.py # ANOVA orthogonal experiment
│   ├── ANOVA_orthogonal_table_checker.py
│   ├── Sobol_sensitivity_analysis.py # Sobol global sensitivity
│   ├── PSO_error_allocation.py       # PSO error allocation optimization
│   ├── error_allocation_experiment.py
│   ├── compare_gui.py                # Cooperative vs single comparison GUI
│   └── draw.py                       # Publication figure generation
├── requirements.txt
└── pyproject.toml
```

## Tech Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.10+ |
| Numerical | NumPy, SciPy |
| Data | Pandas |
| Plotting | Matplotlib, Seaborn |
| Sensitivity | SALib |
| GUI | Tkinter |
| Optimization | pymoo (PSO) |
| Parallelism | multiprocessing |

## Coordinate Convention

NED (North-East-Down) frame throughout:
- `x` — North, `y` — East, `z` — Down (negative `z` = altitude)
- Flight-path angle `theta`: nose-up positive, range `[-π/2, π/2]`
- Heading `phi`: North = 0, clockwise, range `[0, 2π]`

## License

For academic and research use only.
