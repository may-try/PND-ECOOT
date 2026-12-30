# PND-ECOOT

Research code for dual-network gating in enhanced coot optimization and multi-UAV power inspection.

| Experiment | Entry point | Outputs |
|---|---|---|
| CEC2017 comparison, 10 algorithms | [MATLAB/main.m](MATLAB/main.m) | MATLAB/results/ |
| 50-dimensional ablation, 12 variants | [MATLAB/main_ablation_D50.m](MATLAB/main_ablation_D50.m) | MATLAB/ablation_results/ |
| Multi-UAV inspection | [Single run](Python/main.py) · [Two-map comparison](Python/run_batch.py) · [Parameter study](Python/run_parameter_sensitivity_task_final.py) | Python/results/ |

## Experimental data

[Data guide](Experimental_Data/README.md) · [Inspection results](Experimental_Data/UAV_Inspection/Overall_Summary.csv) · [50D ablation](Experimental_Data/Ablation/D50/average_ranks.csv)

The archive contains 26,100 CEC2017 outcomes, 10,440 ablation runs and 300 inspection runs. Each inspection batch includes the per-run metrics, task assignments and trajectories. The inspection summary reports distance across all runs and gives separate counts for terrain feasibility and 4 m separation.

## CEC2017 comparison and ablation

Open the MATLAB folder in a fresh MATLAB session. The Windows x64 MEX binary and its C++ source share the input_data directory. The experiments use Statistics and Machine Learning Toolbox. Set requested_workers to 1 for serial ablation. Multiple workers require Parallel Computing Toolbox.

Run the scripts separately from the MATLAB folder.

```matlab
main
```

Set dimension at the top of main.m to 30, 50 or 100 before each comparison. Both scripts use F1 and F3 through F30, 30 runs, a population of 30 and 500 iterations. Each comparison writes per-function and summary spreadsheets in a new directory. PairNet_dual denotes PND-ECOOT. The seventh algorithm is COOT, labeled COA in the original driver.

```matlab
main_ablation_D50
```

The ablation script uses 50 dimensions and records paired seeds. To resume an interrupted batch, set resume_directory to its result folder and keep the settings and code unchanged. A one-run check uses points instead of a box plot.

## Urban inspection

Use Python 3.13 from the Python directory. Install one of the following dependency sets in a virtual environment. The GPU configuration uses CuPy and a CUDA 12 compatible NVIDIA driver.

```sh
python -m pip install -r requirements.txt
```

For GPU runs, including the parameter study, use the following command instead.

```sh
python -m pip install -r requirements-gpu.txt
```

Each map has an STL terrain mesh and a JSON file with the base, 20 inspection points and three UAVs in [data](Python/data). Coordinates are in metres. The map selection switches both geometry and points. The default backend is GPU.

### Quick CPU check

```sh
python main.py --map Map1 --compute-backend cpu --seed 42 --task-population 10 --path-population 10 --task-iterations 3 --path-iterations 3 --no-figures --no-show
```

### Two-map comparison

```sh
python run_batch.py --map Map1 --algorithm PND-ECOOT --runs 30
python run_batch.py --map Map2 --algorithm PND-ECOOT --runs 30
```

Repeat for COOT, ECOOT, ESC and GLO. Use --compute-backend cpu for CPU execution. The comparison uses a 4 m separation threshold, population 30 and 500 iterations for each stage. Each batch saves seeds, a CSV summary and individual run directories.

PND-ECOOT uses PairNet_dual_batch_task_marginal for allocation and PairNet_dual_value_gate_explore for path planning. Each baseline uses the same named optimizer at both stages.

### Parameter study on Map1

Four shared task and final scoring weight vectors are crossed with two separation thresholds (2 m and 4 m) and 30 seeds. Leg weights stay fixed. The first command prints a new plan directory. Replace PLAN_DIR in the next commands with that directory.

```sh
python run_parameter_sensitivity_task_final.py prepare
python run_parameter_sensitivity_task_final.py run "PLAN_DIR" --workers 1
python run_parameter_sensitivity_task_final.py status "PLAN_DIR"
```

## Source notes

- The comparison uses the 26_9_28 candidate driver and PairNet implementation. The original driver changed directories into 26_7_24. The packaged driver resolves dependencies locally, isolates algorithm helpers and defaults to 30 dimensions. The 26_7_24 ablation driver was named D30 despite its 50-dimensional settings.
- Map inputs were paired using the selected 300 run records. The parameter plan preserves the original 240 settings and seeds. The Python source is the supplied working version and has changed since the archived runs.
- The [experimental data](Experimental_Data/README.md) cover the CEC2017 comparison, the 50D ablation and both inspection maps. The parameter study has code only.
