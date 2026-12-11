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
- 3 runs: 34.3, 34.2, 34.8 TFLOPS (about 32 ms per matmul)
- Typical: about 34 TFLOPS
- I will use 34 TFLOPS as the real compute speed limit in this project.
- An earlier set of runs gave about 31 TFLOPS (30.8 to 32.4). That was probably a slower power state or heat, so I use the faster, steady set.

**Ridge point** (compute limit / memory limit)
- 34e12 FLOPs/s / 325e9 bytes/s = about 105 FLOPs per byte
- If a step does fewer than about 105 FLOPs for every byte it reads, it is memory-bound (waits on memory).
- If it does more, it is compute-bound.

**Notes**

- Laptop GPU, so numbers can change with heat and power mode.
