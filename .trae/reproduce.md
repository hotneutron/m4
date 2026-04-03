## Reproduction Plan (m4)

This document is a practical plan to reproduce the results reported in the m4 paper using this repository.

### 0) Execution Order (What We’re Doing Now)

1. Local macOS (this machine): reproduce plots from precomputed outputs (no rebuilds).
2. h100sjc0 (H100 GPU box): rebuild and rerun the m4 C++ backend, then re-run analysis.

### 1) Scope and Strategy

There are two kinds of “reproduction”:

- Plot-only reproduction (fast): regenerate figures from provided checkpoints and precomputed outputs.
- Full reproduction (slow): rebuild backends, rerun simulations/sweeps, and optionally retrain models.

Recommended order: do the plot-only path first to validate the environment, then progressively rerun components.

### 2) Prerequisites

- Git with submodule support
- Python environment manager: uv (repo expects uv-managed venv)
- OS considerations:
  - Plot-only reproduction works on macOS/Linux.
  - Rebuilding/rerunning m4 C++ backend typically requires Linux + NVIDIA GPU + CUDA.
  - Rerunning ns-3/UNISON and toolchains may require additional Linux packages (e.g., GCC-9 per README).

### 3) Get a Clean Checkout

From the repo root:

1. Initialize submodules:
   - git submodule update --init --recursive
2. Create Python environment:
   - uv sync
   - source .venv/bin/activate

### 4) Phase A (Local macOS): Reproduce Plots From Precomputed Outputs

This verifies that analysis and plotting code runs and produces the expected artifacts.

#### A1) Section 5.2: Testbed integration plots

From the repo root:

- uv sync
- cd testbed
- uv run python analyze.py

Expected artifacts (per README):
- testbed/results/m4-testbed-perflow.png
- testbed/results/accuracy_summary.txt

#### A2) Section 5.3: SimAI gray failure plots

From the repo root:

- uv sync
- uv run python SimAI/gray_failure_plot_results.py

Expected artifacts (per README): 6 figures under SimAI/:
- gray_failure_errors.png
- gray_failure_signed_errors.png
- gray_failure_runtimes.png
- gray_failure_mae_by_n.png
- gray_failure_mae_by_r.png
- gray_failure_scatter_n8.png

#### A3) Sections 5.4–5.6: m4 evaluation plots

- Open and run plot_results.ipynb

Inputs come from:
- results/ (precomputed .npz/.npy outputs)
- checkpoints/ (pretrained model artifacts)

Local macOS notes:

- If Jupyter is not installed in the environment, run the notebook using your preferred IDE (VS Code/Jupyter extension), or install Jupyter into the uv environment.

### 5) Phase B (h100sjc0): Rebuild and Rerun the m4 C++ Backend

Goal: rebuild and rerun the testbed’s m4 backend binary and regenerate m4 outputs, then re-run analysis.

What “m4 C++ backend” means here:

- Source: testbed/backends/m4/
- Built binary: testbed/backends/m4/build/main
- Runner: testbed/run.py invokes the binary for each scenario and writes results under testbed/eval_test/m4/

#### B0) Prepare the h100sjc0 environment

- Ensure NVIDIA driver + CUDA runtime are present and nvidia-smi works.
- Ensure you have a Python environment with PyTorch installed (Torch provides LibTorch CMake config used for linking):
  - Recommended: a conda env with a CUDA-enabled torch build.
  - Supported by this repo’s m4 backend build: either CONDA_PREFIX or the repo’s .venv (uv) as long as torch is installed and importable.

#### B1) Get the code on h100sjc0

Option A (recommended): clone and init submodules on h100sjc0:

- git clone <repo>
- cd m4
- git submodule update --init --recursive

Option B: sync your local checkout to h100sjc0 (preserves the exact state you have locally):

- rsync -a --delete /Users/bytedance/wk/m4/ h100sjc0:<target_dir>/m4/

#### B2) Build the m4 backend binary

From the repo root on h100sjc0:

- cd testbed
- ./build.sh m4

Sanity check: confirm the binary exists at testbed/backends/m4/build/main.

#### B3) Run a quick m4 rerun (recommended smoke test)

From testbed/ on h100sjc0:

- python run.py m4 --quick --jobs 1 --gpu 0 --model-dir checkpoints
- python analyze.py

Expected artifacts:

- testbed/eval_test/m4/ (fresh outputs per scenario)
- testbed/results/accuracy_summary.txt (updated after analyze.py)

#### B4) Run the full m4 rerun (optional, after smoke test)

From testbed/ on h100sjc0:

- python run.py m4 --jobs <N> --gpu <comma-separated GPU ids> --model-dir checkpoints
- python analyze.py

Guidance:

- Set --jobs to <= number of GPUs in --gpu. Each job uses one GPU.
- Example for 8 GPUs: --jobs 8 --gpu 0,1,2,3,4,5,6,7

### 6) Phase C: Rebuild and Rerun the Testbed Backend Suite (Heavier)

Goal: regenerate the testbed simulation outputs (not just plots), then re-run analysis.

1. Build backends:
   - cd testbed
   - ./build.sh all
2. Run simulations:
   - python run.py all
3. Analyze results:
   - python analyze.py

Notes:
- If you want to validate analysis without rerunning simulations, use:
  - python run.py all --process-only

### 7) Phase D: Rebuild and Rerun SimAI Gray Failure Sweeps (Heavier)

Goal: regenerate the 315-scenario sweep outputs instead of using the provided precomputed results.

1. Build backends:
   - cd SimAI
   - ./scripts/build.sh -c ns3
   - ./scripts/build.sh -c flowsim
   - ./scripts/build.sh -c m4
2. Run sweep (overwrites existing results under SimAI/results_gray_failures/):
   - python gray_failure_run_sweep.py ns3
   - python gray_failure_run_sweep.py flowsim
   - python gray_failure_run_sweep.py m4
3. Plot:
   - python gray_failure_plot_results.py

### 8) Phase E: Train and Test Your Own Model (ML Pipeline Validation)

Goal: validate that training + testing works end-to-end.

1. Training data:
   - Prefer demo data from parsimon-eval/expts/fig_8/eval_train_demo for a first pass.
2. Train:
   - Preferred (uv-managed env): uv run python main_train.py
   - If uv isn’t available, use an activated Python env and run: python main_train.py
   - Or point to configs and data dirs explicitly (see README “Training Your Own Model”).
3. Test:
   - Preferred (uv-managed env): uv run python main_train.py --mode=test
   - If uv isn’t available: python main_train.py --mode=test
4. Sanity checks:
   - Confirm new checkpoints and logs appear in the configured output directory (e.g., results_train/).

### 9) Known Gaps / What We’ll Verify Early

- The README notes incomplete “from scratch” instructions for Sections 5.4–5.6 under parsimon-eval.
  - Plan: start with notebook-based plot reproduction from provided results.
  - Then, if full reruns are needed, inspect parsimon-eval’s own docs/entrypoints and document the exact commands in this file.

### 10) Suggested Execution Checklist

- [ ] Submodules initialized
- [ ] Python env created and imports work (uv sync)
- [ ] Local macOS: testbed/analyze.py runs and generates plots
- [ ] Local macOS: SimAI/gray_failure_plot_results.py runs and generates figures
- [ ] Local macOS: plot_results.ipynb runs and generates paper plots
- [ ] h100sjc0: m4 backend rebuilds and quick rerun succeeds
- [ ] h100sjc0: full m4 rerun succeeds (optional)
- [ ] (Optional) testbed backends rebuild and rerun successfully
- [ ] (Optional) SimAI backends rebuild and rerun sweep successfully
- [ ] (Optional) training + test pipelines run on demo data
