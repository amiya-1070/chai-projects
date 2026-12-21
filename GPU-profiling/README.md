# GPU Profiling

Two Jupyter notebooks explore how batch size, precision, matrix dimensions, and tensor layout affect GPU performance. The experiments use PyTorch, cuBLAS, and Triton on an NVIDIA T4.

## Notebooks

| Notebook | What it covers |
| --- | --- |
| [profiling-mnist-and-stuff.ipynb](profiling-mnist-and-stuff.ipynb) | Trains and profiles a small fully connected MNIST classifier. Sweeps batch size and hidden-layer width, compares FP32 with FP16, and measures matrix multiplication latency, throughput, and estimated arithmetic intensity across matrix sizes. |
| [t4-experiment.ipynb](t4-experiment.ipynb) | Benchmarks FP16 matrix multiplication with contiguous, transposed, and strided inputs. Explores matrix dimension alignment and compares two Triton kernels, one with manual tile prefetching, against PyTorch's cuBLAS baseline. Includes profiler tables and generated PTX inspection. |

## Run on Kaggle

1. Open either notebook and select an NVIDIA T4 GPU accelerator. The experiments use the first visible GPU, `cuda:0`.
2. Use a CUDA-enabled PyTorch environment. The MNIST notebook also uses NumPy and pandas. The T4 notebook uses Triton.
3. For the MNIST notebook, attach the Kaggle dataset `tomatopdf/mnist-mine`. The first cell expects `mnist_train.csv` and `mnist_test.csv` under `/kaggle/input/datasets/tomatopdf/mnist-mine/`. Update the two CSV paths if your dataset is mounted elsewhere.
4. Run the cells from top to bottom. In the T4 notebook, the `%%writefile` cells generate `b1.py` through `b5.py` in the working directory before the following cells launch them.
