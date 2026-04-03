# Reproduction Outcomes (m4)

This file summarizes what was executed and what was changed while running Phase C and Phase D from [.trae/reproduce.md](file:///home/cliu/wk/m4/.trae/reproduce.md).

## Phase C: Rebuild + Rerun Testbed Backend Suite

### What ran (verified)

- Backends built successfully:
  - NS3 (UNISON): `testbed/backends/UNISON/build/scratch/ns3.39-twelve-optimized`
  - FlowSim: `testbed/backends/flowsim/main`
  - M4: `testbed/backends/m4/build/main`
- Quick “all backends” sweep ran successfully (4 scenarios: `250_1`, `250_4`, `1000_1`, `1000_4`):
  - Outputs written under:
    - `testbed/eval_test/ns3/`
    - `testbed/eval_test/flowsim/`
    - `testbed/eval_test/m4/`
- Analysis ran successfully and regenerated expected artifacts:
  - `testbed/results/m4-testbed-overall-window2.png`
  - `testbed/results/m4-testbed-perflow.png`
  - `testbed/results/accuracy_summary.txt`

### Commands used

- Build NS3 + FlowSim:
  - `cd testbed && ./build.sh ns3`
  - `cd testbed && ./build.sh flowsim`
- Build M4 (H100 / sm_90) without changing testbed scripts:
  - `cd testbed/backends/m4 && rm -rf build && mkdir -p build && cd build`
  - `CUDACXX=/usr/local/cuda/bin/nvcc cmake .. -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCUDAToolkit_ROOT=/usr/local/cuda -DCMAKE_CUDA_ARCHITECTURES=90 -DTORCH_CUDA_ARCH_LIST=9.0`
  - `cmake --build . --target main -j$(nproc)`
- Run + analyze:
  - `cd testbed && python run.py all --quick --jobs 1 --gpu 0 --model-dir checkpoints`
  - `cd testbed && python analyze.py`

## Phase D: Rebuild + Rerun SimAI Gray Failure Sweeps

### What ran (verified)

- `SimAI` submodule initialized and Phase D entrypoints available:
  - `SimAI/gray_failure_run_sweep.py`
  - `SimAI/gray_failure_plot_results.py`
- Built backends successfully:
  - NS3: `SimAI/bin/SimAI_simulator`
  - FlowSim: `SimAI/bin/SimAI_flowsim`
  - M4: `SimAI/bin/SimAI_m4`
- Completed full sweeps:
  - FlowSim: 105/105 configurations completed (`N=2..16`, `R=4..10`)
    - Summary: `SimAI/results_gray_failures/flowsim_sweep_summary.txt`
  - M4: 105/105 configurations completed, executed with `--num-gpus 8`
    - Summary: `SimAI/results_gray_failures/m4_sweep_summary.txt`
- NS3 gray-failure run:
  - Before fixes: crashed (segfault) after routing precompute/sync on `N=8,R=4`
  - After fixes: `python gray_failure_run_sweep.py ns3 --n 8 --r 4 --workers 1` completed successfully
  - Full NS3 sweep (`python gray_failure_run_sweep.py ns3`) was not fully re-verified in this session.

### Fixes applied (to make Phase D runnable here)

- Make SimAI build scripts not require `gcc-9/g++-9` (fall back to `gcc/g++` when 9 is missing):
  - [astra_ns3/build.sh](file:///home/cliu/wk/m4/SimAI/astra-sim-alibabacloud/build/astra_ns3/build.sh)
  - [simai_flowsim/build.sh](file:///home/cliu/wk/m4/SimAI/astra-sim-alibabacloud/build/simai_flowsim/build.sh)
  - [simai_m4/build.sh](file:///home/cliu/wk/m4/SimAI/astra-sim-alibabacloud/build/simai_m4/build.sh)
- Make SimAI m4 build work on H100 and match local CUDA:
  - `SIMAI_CUDA_ARCHS` defaulted to `90`
  - Explicitly set `CUDACXX` and pass `CMAKE_CUDA_COMPILER` / `CUDAToolkit_ROOT` during CMake configure
  - File: [simai_m4/build.sh](file:///home/cliu/wk/m4/SimAI/astra-sim-alibabacloud/build/simai_m4/build.sh)
- Fix SimAI m4 / Torch ABI mismatch:
  - Exposed `SIMAI_GLIBCXX_USE_CXX11_ABI` CMake cache variable and set it to `1` by default
  - File: [CMakeLists.txt](file:///home/cliu/wk/m4/SimAI/astra-sim-alibabacloud/CMakeLists.txt)
- Fix NS3 segfault caused by hard-coded output paths in `SimAI/example/SimAI.conf`:
  - The config points `TRACE_OUTPUT_FILE` to `/data1/...` paths that don’t exist here.
  - NS3 writes `SimSetting` unconditionally to `TRACE_OUTPUT_FILE` (even when tracing is disabled), so `fopen()` could return null and `fwrite()` would segfault.
  - Fix: when opening `TRACE_OUTPUT_FILE` fails, fall back to `${result_dir}/sim_setting.bin` and only serialize if the file is non-null.
  - File: [ns3/common.h](file:///home/cliu/wk/m4/SimAI/astra-sim-alibabacloud/astra-sim/network_frontend/ns3/common.h)

### Commands used

- Build (per backend):
  - `cd SimAI && ./scripts/build.sh -c ns3`
  - `cd SimAI && ./scripts/build.sh -c flowsim`
  - `cd SimAI && ./scripts/build.sh -c m4`
- Run sweeps:
  - `cd SimAI && python gray_failure_run_sweep.py flowsim`
  - `cd SimAI && python gray_failure_run_sweep.py m4 --num-gpus 8`
  - `cd SimAI && python gray_failure_run_sweep.py ns3 --n 8 --r 4 --workers 1`
- Plot (recommended next step after all three sweeps):
  - `cd SimAI && python gray_failure_plot_results.py`

## Phase E: Train and Test Your Own Model

### What ran (verified)

- Demo dataset present at `parsimon-eval/expts/fig_8/eval_train_demo/`.
- Training ran successfully on the demo dataset and produced checkpoints and TensorBoard logs under:
  - `results_train/demo/version_1/checkpoints/` (includes `last.ckpt` and `last_epoch=*.ckpt`)
  - `results_train/demo/version_1/events.out.tfevents.*`
- Test mode ran successfully against the trained checkpoint and produced logs under:
  - `results_train/demo/version_1/test/version_0/`

### Fixes applied (to make Phase E runnable here)

- Install missing Python deps into the active conda Python (no uv venv was available on PATH in this session):
  - `pytorch-lightning`, `torch-geometric`, `scipy`, `pandas`, `tensorboard`, `seaborn`
- Fix test-mode device construction when `training.gpu` is a list of ints (e.g., `[0]`):
  - [main_train.py](file:///home/cliu/wk/m4/main_train.py)

### Commands used

- Train on demo data:
  - `python main_train.py`
- Test against the produced checkpoint:
  - `CUDA_VISIBLE_DEVICES=1 python main_train.py --mode=test --version_id 1`
