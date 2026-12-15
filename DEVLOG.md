# DEVLOG

What I built, what broke, what I learned, and the numbers. Newest entries are at the bottom.

## 2026-12-07: Project start

**Built:** I picked the project: my own small LLM inference engine (a mini vLLM) that runs Qwen3-0.6B on my laptop GPU. Claude is my coach. It gives the specs, the tests and code reviews, and I write the engine code ("coach mode"). The plan is in the project handbook and, since 13 Dec, in `docs/infer-from-scratch-playbook.md`. Both were written by Claude.

**Numbers:** Qwen3-0.6B has 28 layers, hidden size 1,024, 16 query heads and 8 KV heads of size 128, and a vocabulary of 151,936 tokens. That is 596,049,920 parameters = 1.19 GB in bf16.

## 2026-12-11: Measure the GPU

**Setup**

- GPU: NVIDIA GeForce RTX 5060 Laptop GPU
- torch: 2.11.0+cu128
- Run in WSL
- Added `README.md`, `pyproject.toml` and `requirements.txt` (written by Claude at my request).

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
- An earlier set of runs gave about 31 TFLOPS (30.8 to 32.4). That was not heat: `bench/matmul.py` had `N = 9182` instead of 8192, so it timed a different size (see Broke).

**Ridge point** (compute limit / memory limit)

- 34e12 FLOPs/s / 325e9 bytes/s = about 105 FLOPs per byte
- If a step does fewer than about 105 FLOPs for every byte it reads, it is memory-bound (waits on memory).
- If it does more, it is compute-bound.

**What this means for Qwen3-0.6B**

- Every decode step reads all the weights once: 1.19 GB in bf16.
- 1.19 GB / 325 GB/s = 3.67 ms per step, so at most about 273 tokens/s for one request.
- Batching many requests is how an engine gets past this limit.

**Broke:** `bench/matmul.py` had `N = 9182` instead of 8192. The times gave it away. An 8192 matmul is 2 × 8192³ = 1.10 × 10¹² FLOPs, so at 31 TFLOPS it should take about 35 ms, but my runs took 48–50 ms. A 9182 matmul is 2 × 9182³ = 1.55 × 10¹² FLOPs, which at 31 TFLOPS takes 50 ms: a perfect match. After the fix: 34 TFLOPS at about 32 ms. 9182 is not a multiple of 8, and GPU matmul kernels run best on sizes that are multiples of 8, 64 or 128. That probably explains why it was about 10% slower.

**Learned:** Check that your numbers agree with each other. A wrong size can still give a believable speed.

**Notes**

- Laptop GPU, so numbers can change with heat and power mode.

## 2026-12-14: Phase 1, first draft of the engine (`c1531e0`)

**Built:** A first draft of every Phase 1 file (`config.py`, `weights.py`, `layers.py`, `model.py`, `generate.py`) in one commit, without tests.

**Broke:** The review found it could not run. There were 5 crashes in a row:

1. `ModelConfig.from_json` passed every key in `config.json` to the dataclass: `TypeError: unexpected keyword argument 'architectures'`.
2. `torch.load` on a `.safetensors` file: `UnpicklingError`. `torch.load` reads pickle/zip files, but safetensors is a JSON header plus raw bytes.
3. `Attention` used config fields that don't exist (`max_positions`, `device`): `AttributeError`.
4. cos and sin did not spread over the heads: a shape error. Worse, when the number of tokens equals the number of heads, it runs and gives wrong values.
5. No GQA: 16 query heads against 8 KV heads gave an einsum error.

There were also about a dozen silent bugs (wrong numbers, no error):

- RMSNorm used the L2 norm instead of the RMS. For [1, 2, 3, 4] it gave 0.1826 instead of 0.3651, which is √4 = 2 times too small. With 1,024 numbers it is √1024 = 32 times too small.
- RoPE paired neighbours instead of j and j + 64.
- Attention compared each token only with itself, had no causal mask, and the output never summed over the keys.
- The MLP was GPT-2's (GELU with biases) instead of SwiGLU.
- No QK-norm, no residual adds, `LayerNorm` instead of RMSNorm, and an output layer not tied to the embedding.

**Learned:** A wrong model still produces numbers, so only a comparison with Hugging Face proves it is right. Write the test first and do one step per commit. Qwen3 differs from GPT-2 exactly in the places where my draft went wrong.

**Next:** Redo Phase 1 step by step, with tests.

## 2026-12-15: Steps 1.1 to 1.8, the Phase 1 engine matches Hugging Face (`a1031fa`)

**Built:** The engine code and the tests were written by Claude at my request.

- Config reader. It handles `rope_theta` at the top level (the official file) and inside `rope_parameters` (files saved by transformers 5.x).
- safetensors loader.
- RMSNorm and RoPE.
- Attention: QK-norm, then RoPE, then SDPA with GQA and a causal mask.
- SwiGLU MLP, the decoder layer, and the full 28-layer model with a tied lm_head.
- Greedy generation.
- Tests for every step against Hugging Face, on a tiny random model and on the real model.

**Puzzle (step 1.1):** Why is `model.safetensors` 1.5 GB when the model is 1.19 GB? The file has 311 tensors = 11 × 28 + 2 + 1. The extra one is `lm_head.weight`, an exact copy of `embed_tokens`: 151,936 × 1,024 = 155,582,464 numbers = 0.31 GB in bf16. So 1.19 + 0.31 = 1.5 GB. The lm_head is tied, so the engine doesn't need the copy.

**Numbers:**

- 596,049,920 parameters, every one identical to Hugging Face (`torch.equal`).
- Single modules match Hugging Face within 1e-5 (fp32). Full logits match within 1e-4 on the tiny model and within 1e-3 on the real model.
- For "The capital of France is", the top next token is " Paris".
- Greedy generation gives the same tokens as Hugging Face (up to 50) for 5 prompts.

**Design choices:**

- One sequence, no batch dimension (`[T, d]`).
- Module names match the checkpoint, so loading is "strip `model.` and copy".
- RoPE tables stay in fp32 as plain attributes (not buffers), so `model.to(bf16)` can't round them.
- The engine never imports `transformers`.

**Explain it back** (to write in my own words, about 5 lines each):

- 1.1 Config and weights: what is inside a safetensors file, and why is the file 1.5 GB?
- 1.2 RMSNorm: what does it do to a vector, and why compute it in fp32?
- 1.3 Embedding and tied lm_head: how can one matrix turn ids into vectors, and vectors back into scores?
- 1.4 RoPE: why does rotating q and k make attention depend only on the distance between tokens?
- 1.5 Attention: the shapes for 5 tokens (q, k, v, scores, mask, output), and where GQA and QK-norm come in.
- 1.6 SwiGLU: what does the gate do?
- 1.7 Decoder layer: why is the residual added to x and not to the normed x?
- 1.8 Greedy generation: why is the loop O(n²), and what will a KV cache change?

## 2026-12-15: Review fixes (`9ef4137`)

**Broke (found in the review of `a1031fa`):**

- Hugging Face starts every norm weight at 1.0, and the tiny test model kept them that way. So deleting the norm weight in RMSNorm, or moving QK-norm after RoPE, still passed all 11 fast tests.
- `is_causal=True` lines up the first query with the first key. That is right for prefill, but in decode (1 query, many keys) the query would see only key 0.
- SDPA got 3-D tensors `[heads, T, d]`. Its fast fused kernels need 4-D `[batch, heads, T, d]`, so it fell back to the slow path.
- Loading read `lm_head.weight` (0.62 GB in fp32) just to throw it away.

**Built** (written by Claude at my request):

- `attend()`: SDPA on 4-D tensors, with three cases. Prefill uses the normal causal mask. Decode needs no mask. A chunk of new tokens after cached ones uses `causal_lower_right`.
- `load_state(..., skip=...)`: the duplicate `lm_head.weight` is never read.
- Random norm weights (0.5 to 1.5) in the tiny test model.
- New tests: hand-written attention vs `attend` (prefill, decode, chunk), layer by layer, file listing and skip, and an empty prompt. There are now 27 tests: 18 fast + 9 slow.
- Clear errors instead of `assert`, and for an empty prompt.

**Numbers:**

- Peak GPU memory while loading in fp32: before, model 2.38 GB + loaded weights 3.01 GB = 5.39 GB. After, 2.38 + 2.38 = 4.77 GB.
- Break-it checks: deleting the norm weight now fails 4 tests, QK-norm after RoPE fails 3, and `is_causal=True` everywhere fails the decode and chunk tests.

**Learned:** Test data must be able to show the bug: with every norm weight at 1.0, the order of QK-norm and RoPE makes no difference. A library default can be right for one use and wrong for the next one (where the causal mask lines up).

## 2026-12-15: Demo and README (`7401f56`)

**Built:** `scripts/demo.py` generates from a plain or `--chat` prompt and prints a rough speed. With `--compare-hf` it also checks every token against Hugging Face. I added "Try it" and "How it is checked" sections to the README. Both were written by Claude at my request.

**Broke:**

- `pytest: command not found`: the `.venv` was not active. The fix is `source .venv/bin/activate`. Don't install pytest with apt.
- `ModuleNotFoundError: No module named 'engine'` when running the demo. pytest finds `engine` by itself (because `tests/` has `__init__.py`), but a plain script doesn't. The fix is `pip install -e . --no-deps`. My `.venv` was probably made before `requirements.txt` existed.
- Applying the same patch twice gives "patch does not apply". `git apply --reverse --check` showed it was already applied.

**Numbers** (fp32, no KV cache, one rough run each):

- "The capital of France is" → "Paris. The capital of Italy is Rome. ...": 60 tokens in 2.28 s = 26.3 tokens/s (38 ms per token).
- Chat "Explain RoPE in one sentence.": 37 tokens in 0.99 s = 37.6 tokens/s (26.8 ms per token). All 37 tokens were identical to Hugging Face.
- The fp32 limit: every token reads 596,049,920 × 4 bytes = 2.38 GB. 2.38 GB / 325 GB/s = 7.3 ms, so at most 136 tokens/s.
- The demo is 3.6 to 5.2 times slower than that limit. Every token reruns the whole text (no KV cache), there is Python overhead, and these are single rough runs.

**Learned:** The engine being correct is not the same as the model being right. The model said "RoPE stands for Roaming and Expanding Perception" (wrong: it means rotary position embedding). Hugging Face gave the very same wrong answer, token for token.

**Next:** The learning pass (break-it exercises, explain it back), then step 1.9: bf16 and the first real speed and memory numbers. From step 1.9 on, I write the engine code myself.

## Concepts I can now explain

I tick one only when I can explain it to someone without notes.

- [ ] Memory-bound vs compute-bound, and the ridge point
- [ ] Why decode speed at batch 1 is limited by memory bandwidth
- [ ] safetensors and tied weights
- [ ] RMSNorm vs LayerNorm
- [ ] RoPE: the j and j + 64 pairs, and why only distance matters
- [ ] Attention with GQA, QK-norm and the causal mask
- [ ] SwiGLU
- [ ] Pre-norm residual blocks
- [ ] Why the naive generation loop is O(n²)
