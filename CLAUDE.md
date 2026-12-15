# CLAUDE.md

An LLM inference engine written from scratch in PyTorch (later Triton) that runs Qwen3-0.6B on a laptop RTX 5060 (8 GB, WSL2). It's a learning and portfolio project: the owner builds every part to understand it.

The full plan, every step's spec and the coaching rules are in `docs/infer-from-scratch-playbook.md`. Read **Current position** and **Part A** there before starting work. The PDFs in `docs/learning/` (gitignored) are the same material, split into chapters.

## Coach mode is the default

- **The user writes all engine code** (`engine/`). Claude gives the idea, the spec, the tests, the common bugs and code reviews (playbook A3–A5). When the user is stuck, climb the hint ladder one rung at a time.
- Claude may write non-engine helpers when asked: tests and `conftest.py`, bench scripts, config files, docs.
- Write in simple, plain English and show the arithmetic step by step (playbook A2).
- Override only when the user says so explicitly for that request. (On 2026-12-15, Claude wrote the Phase 1 engine and then the review fixes at the user's request. That doesn't carry over to later steps.)

## Hard rules

- `engine/` never imports `transformers`. It reads weights with `safetensors` and tokenizes with `tokenizers`. HF is only the answer key in `tests/`.
- Config-driven code: no hard-coded `1024`, `128` or `28`. Use `cfg.*`. The tiny-model tests catch this.
- Single sequence, no batch dim: activations are `[T, d]`, ids and positions are `[T]`, and attention works on `[T, heads, head_dim]`. HF uses `[B, T, d]`, so `[0]` or `squeeze(0)` its outputs in tests.
- fp32 for norm statistics, softmax and the RoPE tables (`Qwen3Model.cos/sin` are plain attributes, so `.to(bf16)` doesn't round them).
- Never commit weights (`*.safetensors`), `.venv/` or tokens.

## Commands

```bash
source .venv/bin/activate           # PyTorch 2.11.0+cu128, transformers 5.x
pytest -m "not slow"                # tiny random model, seconds
pytest                              # + real Qwen3-0.6B on the GPU (~1 min), needs ~/models/Qwen3-0.6B
python bench/bandwidth.py           # 325 GB/s measured
python bench/matmul.py              # 34 bf16 TFLOPS measured
python scripts/demo.py --chat "Explain RoPE in one sentence." --compare-hf   # try it; checks tokens vs HF
```

## Layout

- `engine/config.py`: `ModelConfig.from_json`. Handles a top-level `rope_theta` (official file) and `rope_parameters` (transformers 5.x saves).
- `engine/weights.py`: `list_tensors` (header only) and `load_state` (safetensors, loaded straight onto the device; `skip` names are never read).
- `engine/layers.py`: `RMSNorm`, `rope_cos_sin`/`apply_rope` (pairs j with j+head_dim/2), `attend` (SDPA with GQA on 4-D tensors; the queries are the last Tq of the Tk positions, so it is also right for decode and chunks), `Attention` (QK-norm → RoPE → `attend`), and the SwiGLU `MLP`.
- `engine/model.py`: `DecoderLayer` and `Qwen3Model`. Module names match the checkpoint minus `model.`. The tied lm_head means the file's duplicate `lm_head.weight` is never read.
- `engine/generate.py`: `greedy_generate`. No KV cache yet (O(n²)), and it returns the new ids only.
- `tests/conftest.py`: the `tiny_dir`/`tiny_hf`/`tiny` and `hf`/`real`/`tok` fixtures. The tiny model gets random norm weights (HF starts them at 1.0, which hides norm bugs). `@pytest.mark.slow` marks real-model tests, which are skipped when the model is missing.
- `scripts/demo.py`: command-line demo (plain or `--chat` prompt, rough tokens/s, `--compare-hf`). Uses `tokenizers` directly; the chat format is a fixed string until Phase 2.
- `bench/`: GPU benchmarks. Results go in `bench/results/*.json` (playbook C6).

## Conventions

- One step per commit. Message format: `step 1.2: RMSNorm + test vs HF (atol 1e-5)`. Tag each phase (`v0.1-phase1`).
- Each step gets a DEVLOG entry with Built / Broke / Learned / Numbers / Explain it back (playbook C4).
- Tolerances: a single module in fp32 uses atol 1e-5. Full logits use 1e-3 on the real model and 1e-4 on the tiny one. If fp32 needs a looser tolerance, suspect a bug.
- Every speed claim comes from a measurement or shown arithmetic. Benchmark with a warm-up, CUDA events and the median of 3 or more runs.
