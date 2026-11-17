# GPT-2 Performance Analysis

This repository contains the code, profiling results, and documentation for our
GPU performance analysis of GPT-2 fine-tuning.

## Repository layout

- [`fixed/`](fixed/) contains the code and notebook for the fixed part of the
  assignment. The main entry point is
  [`fixed/Project_7.ipynb`](fixed/Project_7.ipynb), which contains the
  PyTorch workload, GPU monitoring, and profiling exercises. Existing fixed-part
  outputs are in [`fixed/results/`](fixed/results/) and screenshots are in
  [`fixed/Screenshots/`](fixed/Screenshots/).
- [`baseline/`](baseline/) contains the baseline experiments.
- [`dd_1/`](dd_1/), [`dd_2/`](dd_2/), and [`dd_3/`](dd_3/) contain the deep dive experiments.
- [`docs/`](docs/) contains the written deliverables:
  - [`docs/presentation/main.pdf`](docs/presentation/main.pdf) - Presentation
  - [`docs/report/main.pdf`](docs/report/main.pdf) - Report

## Running the experiments

The experiment folders include their own `run.sh` and `run.py` files. Run an
individual experiment from its folder:

```bash
cd baseline
./run.sh --output h200-141_results --epochs 3 --tokens-per-epoch 1048576
```

The same command structure can be used from [`dd_1/`](dd_1/),
[`dd_2/`](dd_2/), and [`dd_3/`](dd_3/). Each script creates a local Python
virtual environment, installs the required PyTorch and profiling dependencies,
and runs that folder's `run.py`.

To launch the configured set of experiments on the cluster, use the repository
script:

```bash
./run.sh
```

The root script currently requests an H200 GPU through `srun` and launches the
baseline and `dd_*` experiments. It expects a Linux environment with Bash,
`srun`, and an NVIDIA GPU. Adjust the GPU list, resource requests, or experiment
directories in [`run.sh`](run.sh) as needed for a different environment.

## Logs and profiling outputs

- Top-level launcher logs are written beside each experiment directory, for
  example [`baseline/run_h200-141.log`](baseline/run_h200-141.log) and
  [`dd_1/run_h200-141.log`](dd_1/run_h200-141.log).
- Per-run training logs are stored under the selected output directory in
  `clean/`, for example
  [`baseline/h200-141_results/clean/`](baseline/h200-141_results/clean/).
- PyTorch profiler traces are under the output directory's `torch/` folders,
  such as [`baseline/h200-141_results/torch/`](baseline/h200-141_results/torch/).
- Nsight Systems reports and export logs are under the output directory's
  `nsys/` folders, such as [`dd_1/h200-141_results/nsys/`](dd_1/h200-141_results/nsys/).
- The fixed-part Nsight Systems report is
  [`fixed/results/rnn_nsys.nsys-rep`](fixed/results/rnn_nsys.nsys-rep).

Most result directories also contain a `process.log` for each configuration and
an `nsys_export.log` for Nsight Systems exports. The generated `.nsys-rep`,
`.sqlite`, and profiler trace files can be opened with the corresponding NVIDIA
Nsight or TensorBoard tools.

## Requirements

- Python 3
- PyTorch 2.14.1 with CUDA 12.6 support
- NVIDIA GPU and CUDA-enabled runtime
- `srun` for the cluster launcher
- Nsight Systems for `.nsys-rep` profiling reports
