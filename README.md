# infer-from-scratch

An LLM inference engine written from scratch in PyTorch (and later Triton). It runs [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) on a laptop GPU: an RTX 5060 with 8 GB.

I am building it to learn how LLM serving really works. From Phase 2 on, every core part is my own code: the KV cache, the scheduler, the GPU kernels and the API server. Phase 1 (the transformer itself) was written by Claude, an AI assistant, at my request, and I use Claude as a coach and code reviewer throughout. Hugging Face `transformers` is used only as the answer key in tests. The engine never imports it.

## Status

| Phase | What it adds | Status |
| --- | --- | --- |
| 0 | Setup and GPU benchmarks | Done |
| 1 | Correct forward pass: RMSNorm, RoPE, GQA attention with QK-norm, SwiGLU | Works: same tokens as Hugging Face. Next: bf16 and speed numbers |
| 2 | KV cache, sampling (temperature, top-k, top-p), streaming | Planned |
| 3 | Paged KV cache and continuous batching | Planned |
| 4 | Triton kernels, CUDA graphs, int8/int4 weights | Planned |
| 5 | Speculative decoding and an OpenAI-style API | Planned |

## Hardware and measured limits

Measured on my laptop (WSL2, PyTorch 2.11.0+cu128). Details are in [DEVLOG.md](DEVLOG.md).

| What | Value |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB GDDR7 |
| Memory bandwidth (1 GiB copy) | 325 GB/s, 85% of the 384 GB/s spec |
| bf16 matmul (8192 x 8192) | 34 TFLOPS |
| Ridge point | about 105 FLOPs per byte |

What this means for Qwen3-0.6B: its weights are 1.19 GB in bf16, and every decode step reads all of them. So one step at batch 1 takes at least 1.19 GB / 325 GB/s = 3.67 ms. That caps a single request at about 273 tokens/s. Batching many requests is how an engine gets past this limit.

## Setup

Needs Python 3.10 or newer. Tested on WSL2 Ubuntu, with the NVIDIA driver installed on Windows only. Do not install a Linux NVIDIA driver inside WSL.

```bash
git clone https://github.com/INKiE1911/infer-from-scratch.git
cd infer-from-scratch
python3 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

`requirements.txt` installs PyTorch 2.11.0 built with CUDA 12.8 (needed for RTX 50-series GPUs), this project in editable mode, and the dev tools.

Download the model weights (about 1.5 GB). They stay outside the repo:

```bash
hf download Qwen/Qwen3-0.6B --local-dir ~/models/Qwen3-0.6B
```

Check that PyTorch sees the GPU:

```bash
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0))"
```

## Try it

Generate text with the engine (from the repo root, with `.venv` active):

```bash
python scripts/demo.py "The capital of France is"
python scripts/demo.py --chat "Explain RoPE in one sentence." --compare-hf
```

The demo prints the engine's answer and a rough speed. With `--compare-hf` it also runs Hugging Face on the same prompt and checks that every generated token is the same. Phase 1 has no KV cache yet and runs in fp32, so it is not fast yet: it is the baseline that the later phases speed up.

## How it is checked

- 27 tests compare the engine with Hugging Face `transformers`, which is the answer key.
- 18 fast tests use a tiny random Qwen3 (2 layers, hidden size 64). They run in seconds on any machine and catch hard-coded sizes.
- 9 slow tests use the real Qwen3-0.6B on the GPU: every weight is identical, the logits match within 1e-3 in fp32, and greedy generation gives the same tokens as Hugging Face (up to 50) for 5 prompts.
- Parts are also checked on their own: RMSNorm, RoPE (with a worked example), attention (against a hand-written version, for prefill, decode and chunks), the MLP, and every decoder layer one by one.

## Run

```bash
python bench/bandwidth.py   # memory bandwidth in GB/s
python bench/matmul.py      # bf16 matmul speed in TFLOPS
pytest -m "not slow"        # the 18 fast tests (tiny random model, seconds)
pytest                      # all 27 tests (needs the real model and the GPU)
```

## Project layout

```text
engine/
  config.py      config.json -> dataclass
  weights.py     safetensors loading and name mapping
  layers.py      RMSNorm, RoPE, attention, MLP
  model.py       decoder layer and the full model
  generate.py    the generation loop
tests/           one test file per module, Hugging Face as the answer key
scripts/demo.py  try the engine from the command line
bench/           GPU benchmarks; later the full engine benchmark
DEVLOG.md        what I built, what broke, what I learned
```

## References

- [vLLM / PagedAttention](https://arxiv.org/abs/2309.06180)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm): a small engine I compare against only after my own tests pass