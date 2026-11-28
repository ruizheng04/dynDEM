# dynDEM

Companion research code for:

**A neural–Ritz deep energy method for dynamic phase-field fracture with crack-aware trial spaces**  
Ruizheng Zhang, Peng Zhang, and Keke Tang

**Status: Submitted.**

## Overview

The method combines neural incremental-energy minimization with a Ritz projection for dynamic displacement approximation. Chebyshev-based networks and crack-aware local trial spaces are used to represent the displacement increment. The dynamic formulation uses Houbolt time integration, while the phase-field damage is updated on the finite element mesh. Case-specific implementations include adaptive mesh refinement, spectral history updates, and local trial-space enrichment.

This repository is a compact source-code release with selected benchmark drivers and initial inputs. It is not a general-purpose solver or a complete archive of the computations reported in the manuscript. Parameter studies, ablation experiments, computed trajectories, pretrained models, intermediate checkpoints and manuscript files are not included.

## Repository structure

```text
dynDEM/
├── README.md
├── requirements.txt
├── SHA256SUMS.txt
└── benchmarks/
    ├── rod_1d/                 # Intact, prescribed-damage and released bars
    ├── sent/                   # Staged neural–Ritz and direct FE routes
    ├── kalthoff_winkler/       # Initial mesh, network and numerical operators
    ├── branching_n410/         # Dynamic branching numerical core
    └── multiple_cracks_mc4/    # Expansion-driven multiple cracking
```

The benchmark directories are independent. Run each command from its corresponding directory, preferably in a separate Python process, to avoid mixing case-specific modules that share names.

## Requirements

- Python, NumPy, SciPy, PyTorch, scikit-image, Matplotlib and psutil.
- The supplied `requirements.txt` records the numerical dependencies of the source snapshot. Python 3.10 or later is recommended for the case drivers.
- The rod verifications and direct FE routes run on the CPU. CUDA-enabled PyTorch and sufficient GPU/host memory are recommended for the larger neural calculations.

From the repository root:

```bash
python -m pip install -r requirements.txt
```

Use a compatible PyTorch build for the intended CPU or CUDA platform. No historical output directory or trained network is required for the time-zero entry points below.

## Benchmarks

| Section | Benchmark | Neural–Ritz implementation | Reference / check |
| --- | --- | --- | --- |
| 4.1 | One-dimensional bars | `work/rod_wave_w0/worker.py`, `work/rod_wave_w1/worker.py`, `release_bar.py` | Analytical wave reflection, prescribed AT2 profile, direct FE comparisons within the bar drivers |
| 4.2 | Single-edge-notched tension (SENT) | `run.py --method dyndem` | `run.py --method direct` |
| 4.3 | Kalthoff–Winkler impact | `initialize.py`, `numerical_core.py` | Initial mesh, direct displacement kernel and operator checks |
| 4.4 | Dynamic crack branching | `reference.py`, `parameters.json` | Numerical core only |
| 4.5 | Multiple cracking | `source/run_membrane.py --method dyndem` | `source/run_membrane.py --method direct`, `check_inputs.py` |

All paths in this table are relative to the relevant benchmark directory. The Direct routes solve the corresponding implemented physical model without neural displacement training. They are not used as displacement labels for the neural energy minimization.

### 1. One-dimensional bars

From `benchmarks/rod_1d/`:

```bash
python -m work.rod_wave_w0.worker --verify
python -m work.rod_wave_w1.worker --verify
```

The checks cover mass and stiffness assembly, Houbolt start-up, analytical wave reflection and the prescribed AT2 damage profile. The following commands start the respective wave calculations from their initial states:

```bash
python -m work.rod_wave_w0.worker --target 1
python -m work.rod_wave_w1.worker --target 1
python release_bar.py --target-ns 0.125 --wall-seconds 180
```

The rod drivers generate their meshes internally. They write locally generated results to `outputs/`; use a fresh directory for an independent calculation. The prescribed-damage and release drivers retain memory and runtime safeguards.

### 2. SENT

From `benchmarks/sent/`:

```bash
python run.py --method dyndem --out runs/sent --until-us 0.1 --device cuda
python run.py --method direct --out runs/sent_direct --until-us 0.1 --device cpu
```

The initial geometry is supplied in `assets/sent_native_geometry.npz`. The configuration is in `case.json`. Both routes use the staged model and time grid implemented in `extensions/v9/`; the Direct route uses sparse finite element displacement solves. These drivers start at time zero and are not a verified replay of an archived trajectory. Use `python run.py --help` for runtime options.

### 3. Kalthoff–Winkler impact

From `benchmarks/kalthoff_winkler/`:

```bash
python initialize.py
python numerical_core.py
```

The first command builds the initial physical and network state on the bundled common mesh (`assets/mesh.npz`). The mesh incorporates a refinement corridor informed by earlier crack-path calculations; it is provided as the selected initial mesh, not as an independently generated blind-prediction mesh.

The numerical core exposes physical incremental-energy training, full Chebyshev increments, rank reduction, reduced Ritz projection, final-operator joint Ritz projection, spectral driving energy, AT2 updates, direct sparse displacement solves and real-time Houbolt coefficients. The second command performs small operator-level checks. The mixed-precision training kernel is also supplied as source; it requires a caller-selected origin archive path. A full validated time-zero impact trajectory driver and a complete independent FE trajectory driver are not included. The selected kernels should not be interpreted as a verified replacement for the archived staged calculation.

### 4. Dynamic crack branching

From `benchmarks/branching_n410/`, the numerical functions can be imported with:

```bash
python -c "import reference"
```

The core includes crack-arm tracking, adaptive local supports, blockwise energy training and residual-consistent Ritz operators. `parameters.json` records the physical and network parameters. The archived branching route requires an evolved state, which is not included; a verified time-zero driver is unavailable in this release.

### 5. Multiple cracking

From `benchmarks/multiple_cracks_mc4/`:

```bash
python check_inputs.py
python source/run_membrane.py --method dyndem --out runs/mc4 --steps 1 --wall-seconds 300 --device cuda
python source/run_membrane.py --method direct --out runs/mc4_direct --steps 1 --wall-seconds 300 --device cpu
```

The original spatially varying fracture-toughness raster is supplied in `assets/gc_pixels.npz`; the mesh is generated by the driver. Material and numerical parameters are specified in `configs/main.json`. The neural route includes the local Ritz enrichment and phase-field update. Use separate, fresh output directories for the two routes.

## Inputs and outputs

The only binary inputs included are the SENT and Kalthoff–Winkler meshes and the multiple-cracking toughness raster. Output files are generated locally by the drivers and may include computed fields, scalar histories, model states, and checkpoint manifests. Store them under ignored `runs/` or `outputs/` directories. Do not commit generated results or checkpoints. Only load checkpoints created locally or obtained from a trusted source.

The short checks above establish basic operator or initialization behavior, not full trajectory or figure reproduction. Full numerical reproduction has not been verified for this compact release.

## Reference and license

If you use the numerical implementation, please acknowledge the companion manuscript identified above. Formal publication details can be added when available.

A project-wide license has not yet been assigned. In particular, redistribution permission for the bundled `phase_fem.py` dependency must be confirmed before public release.
