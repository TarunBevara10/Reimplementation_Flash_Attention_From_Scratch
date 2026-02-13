# Flash Attention from Scratch: Ampere Optimization

This repository accompanies the technical series **[Implementing Flash Attention from Scratch](https://lubits.ch/flash/)**. It documents a 16-step optimization journey targeting NVIDIA's Ampere architecture (A100, RTX 3090/4090), ultimately achieving performance parity with the industry-standard implementation.

## 🚀 Performance Highlights

The final iteration (Kernel 16) achieves:

* **99.2%** of the [official Flash Attention 2](https://github.com/Dao-AILab/flash-attention) performance on **A100**.
* **102.9%** of official performance on **RTX 3090**.
* Benchmarks measured at sequence length 4096, .

## 🛠️ Features & Scope

The kernels are designed with a specific focus on high-performance deep learning primitives:

* **Algorithm:** Flash Attention 2 (Forward Pass, Non-Causal).
* **Hardware:** Optimized for CUDA Compute Capability 8.x (Ampere).
* **Data Types:** 16-bit (BF16/FP16) I/O with FP32 precision for softmax accumulation.
* **Constraints:** Head dimension of 128; sequence lengths divisible by block sizes (64-128).

## 📂 Project Structure

* `src/`: Source code for the final **Kernel 16**.
* `previous_kernels/`: Evolution of the project (Kernels 1–15).
* `py/`: Python packages for `flash_helpers` and benchmarking.

## 📦 Installation

To build the `flash_attention` CUDA kernels and the accompanying Python utility suite:

```bash
# Build CUDA kernels
pip install --no-build-isolation .

# Build Python utilities and configuration helpers
pip install ./py

```

## 🧪 Testing

Testing requires an Ampere-class GPU. This script validates the kernels against the PyTorch reference implementation.

```bash
python py/flash_helpers/test/test.py

```

---

## 📈 Optimization Roadmap

Performance is represented as a percentage of the **Official Flash Attention 2** TFLOPs.

| Kernel Iteration | A100 (4k Seq) | A100 (H-Mean*) | RTX 3090 (4k) | 3090 (H-Mean*) |
| --- | --- | --- | --- | --- |
| **0. Reference (TFLOPs)** | **186.4** | **174.0** | **67.29** | **66.2** |
| 1. Base Implementation | 15.8% | 16.6% | 49.5% | 49.8% |
| 2. Swizzling | 72.6% | 72.4% | 98.3% | 98.6% |
| 7. Auto-Tuning | 80.3% | 82.3% | 101.5% | 101.8% |
| 10. Softmax Optimization | 93.9% | 95.0% | 102.9% | 102.3% |
| 13. Iterating Backwards | 97.6% | 98.8% | 101.5% | 101.2% |
| **16. Static GMEM Stride** | **99.2%** | **100.4%** | **100.9%** | **100.7%** |

**Harmonic mean calculated across sequence lengths: 512, 1024, 2048, 4096, 8192, 16384.*
