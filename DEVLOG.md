# DEVLOG

## 2026-12-11: Measure the GPU

**Setup**

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- torch: 2.11.0+cu128
- Run in WSL

**Memory bandwidth** (`bench/bandwidth.py`)

- Copy of 1 GiB float32 tensor, 50 copies after 10 warm-up copies
- 3 runs: 329.7, 325.4, 321.0 GB/s
- Typical: about 325 GB/s, which is about 85% of the 384 GB/s spec
- I will use 325 GB/s as the real memory speed limit in this project.

**Matmul** (`bench/matmul.py`)

- 8192 x 8192 bf16, 20 timed matmuls after 10 warm-up
- 3 runs: 32.4, 30.8, 31.2 TFLOPS (about 48-50 ms per matmul)
- Typical: about 31 TFLOPS
- I will use 31 TFLOPS as the real compute speed limit in this project.

**Ridge point** (compute limit / memory limit)

- 31e12 FLOPs/s / 325e9 bytes/s = about 95 FLOPs per byte
- If a step does fewer than about 95 FLOPs for every byte it reads, it is memory-bound (waits on memory).
- If it does more, it is compute-boun

**Notes**

- Laptop GPU, so numbers can change with heat and power mode.
