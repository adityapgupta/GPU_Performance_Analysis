# Project 7 — GPU Performance Analysis

This notebook explores GPU performance using PyTorch and NVIDIA profiling tools. It uses a three-layer recurrent neural network (RNN) and a Penn Treebank (PTB) training workload to compare CPU/GPU execution, monitor GPU activity, and investigate compute and memory bottlenecks.

## Contents

- **GPU monitoring:** `nvidia-smi` metrics such as utilization, memory, power, and temperature.
- **Timeline profiling:** Nsight Systems (`nsys`) and NVTX annotations to inspect CPU/GPU activity and CUDA kernels.
- **PyTorch profiling:** CPU/CUDA operator timing, memory usage, and trace visualization.
- **Performance examples:** CPU-vs-GPU matrix multiplication, GPU memory allocation, batch-size effects, and host-to-device transfers.
- **Hands-on analysis:**
  - Exercise 1.1 — compare one training epoch on CPU and GPU.
  - Exercise 2.1 — monitor GPU metrics during training.
  - Exercise 2.2 — profile training with Nsight Systems.
  - Exercise 2.3 — profile training with the PyTorch Profiler.
  - Exercise 3.1 — measure effective memory-copy bandwidth at different tensor sizes.
  - Exercise 3.2 — compare memory-bound and compute-bound workloads.

## Requirements

- Python 3
- PyTorch
- Matplotlib
- An NVIDIA GPU with CUDA support for the GPU experiments
- NVIDIA tools for the relevant profiling exercises:
  - `nvidia-smi` for monitoring
  - Nsight Systems (`nsys`) for timeline profiling

The experiments were run on an NVIDIA A100 GPU. The notebook includes profiler observations and trace references alongside the measurements.

## Running the Notebook

1. Open `Project_7(2).ipynb` in Jupyter Notebook, JupyterLab, or Google Colab.
2. Select a Python environment with PyTorch installed.
3. For GPU experiments, select a CUDA-enabled runtime and verify that PyTorch can access the GPU:
   ```python
   import torch
   print(torch.cuda.is_available())
   ```
4. Run the notebook cells in order. The exercises rely on model definitions, configuration variables, and helper functions created in earlier cells.
5. For Nsight Systems profiling, run the relevant cells in an environment with `nsys` available. Follow the notebook's HPC-cluster instructions if using the SoC cluster.

**Note:** GPU-specific cells will not run on a CPU-only environment. The open-ended problem and additional resources at the end of the notebook provide further directions for extending the performance analysis.
