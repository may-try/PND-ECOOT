# Experimental data

These files accompany the [PND-ECOOT programs](../README.md). CSV files use English headings. The tables retain the original units. Distances are in metres, times in seconds and smaller objective values are better. The [SHA-256 manifest](SHA256SUMS) covers the data files, including the archives.

| Experiment | Records | Start here |
|---|---:|---|
| CEC2017 comparison | 26,100 | [30D](CEC2017/D30/average_ranks.csv) · [50D](CEC2017/D50/average_ranks.csv) · [100D](CEC2017/D100/average_ranks.csv) |
| Mechanism ablation | 10,440 | [50D rankings](Ablation/D50/average_ranks.csv) · [Diagnostics](Ablation/D50/summary.json) |
| Multi-UAV inspection | 300 | [Summary of all 10 batches](UAV_Inspection/Overall_Summary.csv) |

## CEC2017 comparison

Each dimension covers F1 and F3–F30, with 30 independent trials for each of 10 algorithms. Population size is 30 and the iteration limit is 500.

- Each `runs.csv` has 870 rows. Select a function and run number, then read the final objective in the desired algorithm column. A shared row number identifies the trial index. The source files do not record random seeds for this comparison.
- `MAT/RawResults_D{dimension}_F{function}.mat` preserves the original MATLAB arrays. Rows of `FinalBest` are trials and columns follow `AlgoNames`. The comparison CSVs label the original COA column as COOT, matching the optimizer called by the driver. PairNet_dual denotes PND-ECOOT.
- `summary_by_function.csv` gives the arithmetic mean and sample standard deviation over 30 runs. Ascending mean fitness determines the rank for each function, with ties assigned the average rank. `average_ranks.csv` averages those ranks across the 29 functions. These tables are calculated from the original MAT arrays.

## 50D ablation

The [configuration](Ablation/D50/configuration.json) lists all 12 variants and the evaluation budget. [Raw results](Ablation/D50/raw_results.csv) use the original algorithm names. Use Function, Run and AlgorithmIndex to identify a trial. Variants share the seed within a function and run. The full method is PairNet_dual.

- [Function summaries](Ablation/D50/summary_by_function.csv) use BestFitness, the best valid fitness observed. AlgorithmReturnedFitness is a separate field. [Paired contrasts](Ablation/D50/paired_contrasts.csv) include both original and Holm-adjusted p-values.
- [Diagnostic records](Ablation/D50/issues.csv) are a subset of the raw results. All 10,440 trials were marked usable. ECOOT reached its evaluation budget in 567 trials and encountered nonfinite candidates in 64 trials. These counts overlap. Fields for inactive network components can contain NaN.
- [MAT](Ablation/D50/MAT) contains the original per-function arrays. [Run records](Ablation/D50/Run_Records) contains one ZIP per function, each with 360 original MAT files. For example, F01_R02_A03.mat is function 1, run 2, variant 3.

## Multi-UAV inspection

Each batch uses [one map](../Python/data), three UAVs, 20 tasks and 30 runs. Select a batch below, then use the run number to match metrics, assignments and coordinates within that batch.

| Map | COOT | ECOOT | ESC | GLO | PND-ECOOT |
|---|---|---|---|---|---|
| Map1 | [COOT](UAV_Inspection/Map1/COOT) | [ECOOT](UAV_Inspection/Map1/ECOOT) | [ESC](UAV_Inspection/Map1/ESC) | [GLO](UAV_Inspection/Map1/GLO) | [PND-ECOOT](UAV_Inspection/Map1/PND-ECOOT) |
| Map2 | [COOT](UAV_Inspection/Map2/COOT) | [ECOOT](UAV_Inspection/Map2/ECOOT) | [ESC](UAV_Inspection/Map2/ESC) | [GLO](UAV_Inspection/Map2/GLO) | [PND-ECOOT](UAV_Inspection/Map2/PND-ECOOT) |

- `runs.csv` reports seeds, each UAV's distance, objective components, evaluation counts, constraints and timings. Total distance is the sum of the three routes. The longest route is the maximum within that run. Solver time comes from the individual result and batch time from the outer batch runner.
- `task_allocation.csv` lists the visit order for each UAV. UAV and task IDs start at 1. The depot is excluded from this table.
- `Trajectories.zip` contains three original coordinate files per run. For example, run_02/uav_1_path.csv contains the second trial's first UAV route in travel order. Z is absolute height. Sum the Euclidean distances between consecutive XYZ samples to recover the route length.
- The overall summary includes all 30 runs per batch. Columns starting with mean_ and sd_ give the arithmetic mean and sample standard deviation. The terrain and separation flags are independent. A value of 1 means the recorded condition was met. The separation threshold is 4 m with the configured 10 m base exemption. The Map2 ESC batch is the selected 23:15 run.

The package excludes machine-specific file paths, launcher scripts, intermediate computation files and duplicate plots. The parameter study is outside this data collection.
