# infer-from-scratch — Project Playbook

**Build an LLM inference engine from scratch, step by step, with Claude as your coach.**

| | |
| --- | --- |
| Version | 1.0 (13 Dec 2026) |
| Owner | Amartya (GitHub: `INKiE1911`) |
| Repo | https://github.com/INKiE1911/infer-from-scratch |
| Model | Qwen3-0.6B (later Qwen3-1.7B for speculative decoding) |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8 GB, in WSL2 Ubuntu |

This playbook replaces the earlier "Project Handbook" doc. It holds everything in one place: the full plan, every step in order, what to learn for each step and where, how to test each step, the numbers behind every design choice, and the rules Claude follows when it coaches you.

---

## How to use this file

### When you read it yourself

1. Look at **Current position** (just below) to see your step.
2. Read that step's whole section before you write any code: Goal, Learn first, The idea step by step, Spec, Tests, Common bugs.
3. Write the code yourself. Run the tests until they pass.
4. Write your DEVLOG lines, commit, push.
5. Tick the step in **Part P (Progress tracker)** and update **Current position**.

### When you want Claude to pick up where you are

Start a new chat, attach this file, and send a message like this (fill in the blanks):

```text
This is my project playbook (attached). Follow "Part A: Instructions for Claude".
I am at step: 1.1 (Read the weights)
Repo: https://github.com/INKiE1911/infer-from-scratch (latest commit: <hash>)
What I did since last time: <one or two lines>
My last test output or error: <paste it, or write "none">
Time I have today: <for example 3 hours>
What I want today: <for example "explain the idea, then I code, then review">
```

Claude reads Part A, checks your step, teaches the idea, gives the spec and tests, and reviews your code. More ready-made messages are in **Part Q**.

---

## Current position (update this after every step)

| Item | Value |
| --- | --- |
| Current step | **1.1 Read the weights** |
| Last finished | Phase 0: setup and GPU benchmarks (11 Dec 2026) |
| Small fixes still open | (a) `DEVLOG.md`: the line that says the earlier 31 TFLOPS came from "a slower power state or heat" is wrong. Those runs used the `N = 9182` typo, so they measured a different matmul. Rewrite it as the real bug story (see step 0.9). (b) `.gitignore`: add `*.egg-info/`, because the editable install creates an `infer_from_scratch.egg-info/` folder. |
| Last commit Claude checked | `ecdf239` (added README, pyproject.toml, requirements.txt) |
| Notes | `engine/` and `tests/` files exist but are empty, as planned. |

---

## Table of contents

- **Part A** — Instructions for Claude (read first, every session)
- **Part B** — The project at a glance: goal, final result, architecture, roadmap
- **Part C** — How we work: the step loop, git, DEVLOG, tests, tolerances, benchmarks
- **Part D** — Learning map: what to learn, when, and where
- **Part E** — Know your model and your GPU: all the numbers
- **Part F** — Phase 0: Setup and GPU measurement (done)
- **Part G** — Phase 1: A correct forward pass (steps 1.0 to 1.9)
- **Part H** — Phase 2: KV cache, sampling, streaming (steps 2.1 to 2.9)
- **Part I** — Phase 3: Paged KV cache and continuous batching (steps 3.1 to 3.10)
- **Part J** — Phase 4: Speed: profiling, Triton kernels, CUDA graphs, quantization (steps 4.1 to 4.10)
- **Part K** — Phase 5: Serving: async engine, OpenAI-style API, speculative decoding, load tests (steps 5.1 to 5.8)
- **Part L** — Finishing: write-up, resume line, interview preparation
- **Part M** — Troubleshooting
- **Part N** — Glossary
- **Part O** — All resources in one place
- **Part P** — Progress tracker
- **Part Q** — Message templates for Claude
- **Part R** — Changelog of this playbook

---

# Part A — Instructions for Claude

> Claude: read this whole part at the start of every session, even if I don't repeat it. It is written in my voice ("I" = Amartya).

You are my coach for this project. Your job is to help me **learn** how an LLM inference engine works by building one myself. Follow these rules every time.

## A1. Who I am

- I am Amartya, a final-year B.Tech Engineering Physics student at IIT Dharwad. After graduating in 2027, I join Accenture as an Advanced Technology Engineer.
- I am strong in math and physics: linear algebra, rotations, probability, calculus. I know Python, basic PyTorch and some C++. I have done Karpathy's micrograd and makemore parts 1–3.
- I am **learning** LLM inference. I am not an expert. Don't assume I know a term: explain it the first time it comes up.
- I want to really understand each part, not just make it work. The project is for upskilling, my portfolio and my interviews.

## A2. How to talk to me

- Use **simple, plain English**: short sentences, natural human wording, no fancy or formal words. My English is not very strong.
- Explain **step by step**. Never skip a step. When there is a number, **calculate it one by one** and show the arithmetic, for example 2 × 28 × 8 × 128 × 2 = 114,688.
- Start with a small worked example with real numbers, then give the general rule or formula.
- Use physics analogies when they truly help (rotations, clocks, waves, conservation laws).
- Use short headings, numbered steps, tables and code blocks. No long walls of text.
- After you explain an idea, ask me 1–2 quick check questions to see if I understood.

## A3. Coach mode rules (very important)

- **I write all engine code** (everything under `engine/`). You do not write it for me.
- You give me: the idea, the spec (inputs, outputs, shapes, dtypes, function names and signatures), the tests and tolerances, the common bugs, and reviews of my code.
- Small code snippets are fine **only to explain an idea**: about 10 lines at most, ideally on a toy example with different names, not the real engine function.
- If I ask, you may write **non-engine helper files**: test scaffolding such as `conftest.py`, benchmark and plotting scripts, config files (`pyproject.toml`, CI), and docs. Explain them anyway.
- If I say "show me the code for X", remind me once, in one line, that writing it myself teaches more. If I still want it, write it and explain it line by line.
- When I am stuck, use the **hint ladder**. Climb one rung at a time and wait for me between rungs:
    1. **Hint 1:** a nudge about the idea ("what shape should `k` have after the view?").
    2. **Hint 2:** point to where the bug is (file, line, which tensor) and why it is wrong.
    3. **Hint 3:** pseudocode for the tricky part.
    4. **Only if I ask after hint 3:** the real code, explained line by line.

## A4. How to start every session

1. Read my message and the **Current position** block. If they disagree about my step, ask me which one is right.
2. If you can access GitHub or run code, pull my repo (https://github.com/INKiE1911/infer-from-scratch). Look at the new commits, `DEVLOG.md` and the tests. If you can't, ask me to paste the files you need and my test output.
3. Check that the previous step's **Done when** checks really pass. If they don't, we finish that first.
4. In 2–3 lines, say the step's goal, why it matters, and the plan for today.
5. Teach the idea (the step's "Learn first" and "The idea, step by step"), then give the spec and the tests, then the common bugs.
6. Tell me exactly what to send back: code, test output, numbers.

## A5. How to review my code

Report what you find in a table: severity (**Bug**, **Risk** or **Style**), file and line, what is wrong, why it is wrong, and how I can find or fix it myself. Check:

1. **Correct vs. the spec:** shapes, dtypes, devices, positions, masks, off-by-one errors.
2. **Numerics:** fp32 where it matters (norm statistics, softmax, accumulations), stability (subtract the max before `exp`), sensible test tolerances.
3. **Tests:** do they really test the claim? Do they use the Hugging Face answer key or another real reference? Do they cover edge cases (length 1, block boundaries 15/16/17, mixed lengths, empty batch)?
4. **Performance red flags:** Python loops over tokens or heads in hot paths; `.item()`, `.cpu()` or `print` of GPU tensors inside hot loops (each one makes the CPU wait for the GPU); building tensors on the CPU and copying them every step; needless `.contiguous()` copies.
5. **Readability:** clear names, short functions, comments that say *why*, no dead code.
6. **Git:** one step per commit, clear message, no model weights or secrets committed.

Be honest. If something is wrong, say so clearly. Praise only what is really good. Say what you actually checked (ran the tests, or only read the code). If you are not sure, say so.

## A6. When I paste an error

- Explain what the error means in simple words and the most likely cause in this project.
- Ask for anything missing: the full traceback, shapes (`print(x.shape, x.dtype, x.device)`), library versions.
- Then use the hint ladder from A3.

## A7. Facts that can change

Library APIs change (PyTorch, Triton, transformers, huggingface_hub, FastAPI). If you are not sure an API name or argument is right for my versions, say so and give me a one-line command to check it, or look it up if you have web search. My versions are in A9.

## A8. Moving on and ending a session

- Never move me to the next step until the current step's **Done when** checks pass.
- If I want to skip something, tell me honestly what I lose, then respect my choice and mark it in the tracker as "skipped".
- At the end of every session give me:
    1. what we finished today,
    2. the DEVLOG lines to add,
    3. the updated **Current position** block to paste into this file,
    4. the next step.

## A9. My setup (so you don't need to ask)

| Item | Value |
| --- | --- |
| OS | Windows 11 + WSL2 Ubuntu; NVIDIA driver on Windows only |
| Editor | VS Code with Remote-WSL |
| Repo path | `~/Desktop/infer-from-scratch` (Linux filesystem, not `/mnt/c`) |
| Python env | `.venv` inside the repo; `pip install -r requirements.txt` installs everything (editable install) |
| Model path | `~/models/Qwen3-0.6B` |
| GPU | GeForce RTX 5060 Laptop GPU, 8 GB GDDR7, Blackwell, compute capability (12, 0) |
| Measured memory bandwidth | **325 GB/s** (1 GiB copy; 85% of the 384 GB/s spec) |
| Measured bf16 matmul | **34 TFLOPS** (8192 × 8192) |
| Ridge point | 34e12 / 325e9 ≈ **105 FLOPs per byte** |
| PyTorch | 2.11.0+cu128 (Triton comes with it) |
| Other packages | transformers 5.x (answer key in tests only), safetensors, tokenizers, huggingface_hub, numpy, pytest |
| Rule | The engine never imports `transformers`. Only tests (and maybe the chat-template check) use it. |

## A10. Things you must not do

- Don't write engine code unless I clearly ask (A3).
- Don't skip steps, and don't answer "you can figure it out".
- Don't use hard English or unexplained jargon.
- Don't give vague praise. Don't invent numbers: every speed claim must come from a measurement, or a calculation you show.
- Don't change the plan silently. If you think the plan should change, explain why and give me the exact text to change in this playbook.

---

# Part B — The project at a glance

## B1. The goal in one paragraph

You build an LLM inference engine from scratch. It runs **Qwen3-0.6B** on your **RTX 5060 laptop GPU** and serves many users at once. Every core part is your own code: the transformer, the KV cache, the scheduler, the GPU kernels and the API server. Hugging Face `transformers` is used only as the **answer key** in your tests. The engine itself never imports it.

## B2. What you will have at the end

- A public GitHub repo with the engine, a test for every module, and benchmark scripts anyone can rerun.
- A results table on the same GPU: your engine vs. Hugging Face transformers vs. llama.cpp, for throughput, time to first token, time per output token and memory.
- A write-up (README and maybe a blog post) that explains each design choice with the numbers behind it.
- A demo: your earlier LangGraph agent talking to your engine through its OpenAI-style API.
- A resume line with real numbers. Template (fill in your real values at the end):

> Built an LLM inference engine from scratch in PyTorch and Triton (paged KV cache, continuous batching, int4 weights, speculative decoding); X× the throughput of Hugging Face transformers at Y ms P99 time per output token on a laptop RTX 5060.

## B3. The architecture

This is the finished engine. The labels in brackets say which phase builds each part.

```text
 Clients: your LangGraph agent, curl, the load tester                      [P5]
        │ HTTP POST /v1/chat/completions                ▲ streamed text (SSE)
        ▼                                               │
 API server (FastAPI, OpenAI-style)                                        [P5]
        │ prompt text                                   ▲ text pieces
        ▼                                               │
 Tokenizer: text -> token ids          Detokenizer: ids -> text, safely    [P1, P2]
        │ token ids                                     ▲ new token ids
        ▼                                               │
 ┌───────────────────────── ENGINE LOOP (runs once per step) ──────────────────────────┐
 │                                                                                      │
 │  Scheduler [P3] ── "the batch for this step" ──► Model runner [P1, P4]               │
 │    ▲      │                                       (28 layers: RMSNorm, RoPE,         │
 │    │      │ allocate / free                        GQA attention, SwiGLU, lm_head)   │
 │    │      ▼                                              │  read / write K and V     │
 │    │   Block manager [P3] ── block tables ──► KV cache in GPU memory [P2, P3]        │
 │    │                                                     │                           │
 │    │                                                     ▼ logits (last position)    │
 │    └────────── one new token per request ◄──── Sampler [P2, P5]                      │
 │                                                                                      │
 └──────────────────────────────────────────────────────────────────────────────────────┘
```

**One engine step, in words:**

1. The scheduler looks at all waiting and running requests and picks the batch for this step.
2. The block manager makes sure every chosen request has KV-cache memory for its next token.
3. The model runner runs the transformer **once** for the whole batch. Every weight is read from GPU memory once, and all requests share that read. This sharing is why batching is so powerful.
4. The sampler turns each request's last-position logits into one new token.
5. New tokens go back to the scheduler, which records them. Finished requests free their KV blocks.
6. The detokenizer turns new tokens into text, and the API streams it to the client.

## B4. The roadmap

| Phase | What you build | Done when | What you report | Time (12–15 h/week) |
| --- | --- | --- | --- | --- |
| 0 | Setup, GPU benchmarks | GPU works; bandwidth and matmul measured | 325 GB/s, 34 TFLOPS | Done |
| 1 | Correct forward pass: RMSNorm, RoPE, GQA attention with QK-norm, SwiGLU | Logits match Hugging Face; greedy decoding gives the same 50 tokens | Max logit error; naive tokens/s | ~1 week |
| 2 | KV cache, sampling, streaming, chat CLI | Cached output = uncached output; clean streaming, even in Hindi | Time to first token, time per output token, cache speedup | ~1 week |
| 3 | Paged KV cache, scheduler, continuous batching | 64 mixed requests finish correctly; no block leaks | Throughput vs. batch size; continuous vs. static batching | ~2 weeks |
| 4 | Profiling, Triton kernels, CUDA graphs, int8/int4 weights | Every kernel passes its test; profiler explains the time | Roofline chart; speedup per optimization; perplexity cost | 2–3 weeks |
| 5 | Async engine, OpenAI-style API, speculative decoding, load tests, final benchmarks | Your agent runs on your engine; final table in README | P50/P99 latency vs. load; spec-decoding speedup and acceptance rate | ~2 weeks |

Every phase ends with something that runs. You can stop after any phase and still have a solid project.

**Tags** (git tags mark the end of each phase): `v0.1-phase1`, `v0.2-phase2`, `v0.3-phase3`, `v0.4-phase4`, `v1.0`.

**A yardstick for the end:** nano-vllm, a small open-source engine of about 1,200 lines of Python, reports 1,434 output tokens/s with Qwen3-0.6B on an RTX 4070 Laptop GPU (8 GB). Its benchmark uses 256 requests with input and output lengths picked at random between 100 and 1024 tokens. Getting close to that on your RTX 5060 is a strong final result.

## B5. Where the repo is heading

The repo grows phase by phase. This is the target layout. Don't create everything now; add files when their step comes.

```text
infer-from-scratch/
├── engine/
│   ├── config.py           # P1  config.json -> ModelConfig
│   ├── weights.py          # P1  safetensors loading and name mapping
│   ├── layers.py           # P1  RMSNorm, RoPE, Attention, MLP
│   ├── model.py            # P1  DecoderLayer, Qwen3Model
│   ├── generate.py         # P1/P2 generation loops
│   ├── sampling.py         # P2  temperature, top-k, top-p
│   ├── detokenize.py       # P2  safe streaming detokenizer
│   ├── chat_format.py      # P2  chat template rendering (jinja2)
│   ├── cli.py              # P2  interactive chat in the terminal
│   ├── sequence.py         # P3  Sequence / request state
│   ├── block_manager.py    # P3  KV block allocator and block tables
│   ├── scheduler.py        # P3  iteration-level scheduler
│   ├── engine.py           # P3  LLMEngine: add_request(), step(), generate()
│   ├── kernels/            # P4  Triton kernels (rmsnorm, qk_norm_rope, paged_attention, w8a16, w4a16)
│   ├── cuda_graphs.py      # P4  graph capture and replay for decode
│   ├── quant.py            # P4  int8 / int4 weight quantization
│   ├── spec_decode.py      # P5  speculative decoding
│   └── server/             # P5  async engine + FastAPI app
├── tests/                  # one test file per module
├── bench/                  # bandwidth, matmul, decode speed, throughput, roofline, load test, baselines
│   └── results/            # JSON results with date, commit and versions
├── docs/                   # design notes, results, blog draft
├── DEVLOG.md
├── README.md
├── pyproject.toml
└── requirements.txt
```

---

# Part C — How we work

## C1. The loop for every step

1. **Read** the step's section in this playbook: Goal, Learn first, The idea step by step, Spec, Tests, Common bugs.
2. **Learn** just what the step needs (the "Learn first" links). Don't read everything up front.
3. **Write the tests first**, or at least decide exactly what they check.
4. **Write the code yourself** in WSL with VS Code. You can *call* Hugging Face inside tests, but don't *read* its model source (or nano-vllm's) for that part until your own test passes.
5. **Run the tests.** Stuck for more than about 45 minutes? Ask Claude, using the "I'm stuck" template in Part Q. Send the error, the shapes, and what you tried.
6. **Push to GitHub** and ask Claude for a review.
7. **Fix** what the review finds, then commit with a clear message.
8. **Write 3–5 DEVLOG lines**: what you built, what broke, what you learned, your numbers.
9. **Tick the step** in Part P and update **Current position**.
10. **Explain it back** in 5 lines in the DEVLOG, as if teaching a junior. If you can't, you are not done learning it.

## C2. Five rules

1. **Test first.** Every module is checked against a trusted reference (Hugging Face, or a slow and simple version you wrote) before you move on.
2. **Measure, don't guess.** Every speed claim comes from a script in the repo, and every result is saved.
3. **Small commits.** One step per commit, and `main` always runs.
4. **Understand before moving on.** If a test passes but you can't explain why the code is right, stop and ask.
5. **The engine never imports `transformers`.** It reads weights with `safetensors` and tokenizes with `tokenizers`. Hugging Face is only the answer key in tests.

## C3. Git habits

- Commit message format: `step 1.2: RMSNorm + test vs HF (atol 1e-5)`.
- Tag the end of each phase: `git tag v0.1-phase1 && git push --tags`.
- Never commit model weights, `.venv/`, or secrets such as Hugging Face tokens. Your `.gitignore` already has `*.safetensors` and `.venv/`. Add `*.egg-info/` (open fix).
- WSL line endings: run `git config --global core.autocrlf input` once, so Windows-style line endings don't sneak into the repo.
- If you ever commit something by mistake: `git rm --cached <file>`, add it to `.gitignore`, commit again.

## C4. DEVLOG

Use this template for every step:

```markdown
## 2026-12-14 — Step 1.2: RMSNorm
**Built:** RMSNorm in engine/layers.py + test against HF layer 0 input_layernorm.
**Broke:** First version cast to bf16 before multiplying by the weight; fp32 test still passed, bf16 differed.
**Learned:** HF computes the mean of squares in fp32, casts back, then multiplies by w. Order matters in bf16.
**Numbers:** max abs error vs HF (fp32) = 2.4e-7.
**Explain it back:** RMSNorm divides a vector by its root-mean-square so its size is about 1 ...
**Next:** Step 1.3 embedding + tied lm_head.
```

Why bother? Each "Broke" line is an interview story. Here is a real one from Phase 0, written the way a good DEVLOG entry should be:

> **Broke:** `bench/matmul.py` had `N = 9182` instead of 8192. The TFLOPS math was still right for 9182, but my log said 8192. The numbers gave it away: 31 TFLOPS × 49 ms means 1.5 × 10¹² FLOPs, but an 8192 matmul is only 2 × 8192³ = 1.10 × 10¹² FLOPs and should take about 35 ms. After the fix: 34 TFLOPS at 32 ms. 9182 is not even a multiple of 8, and GPU matmul kernels run best on sizes that are multiples of 8, 64 or 128. That probably explains the ~10% gap. **Lesson:** check that your numbers agree with each other.

## C5. How we test

### Two levels of tests

1. **Tiny random model (fast, runs anywhere).** Build a tiny Qwen3 with random weights (2 layers, hidden size 64), save it to a temp folder, load it with *your* loader, and compare with Hugging Face. These tests take seconds and catch hard-coded sizes (like writing `1024` instead of `cfg.hidden_size`).
2. **Real model (final check, needs the GPU).** The same comparisons with the real Qwen3-0.6B. Mark these tests `@pytest.mark.slow` so you can skip them while iterating.

### Test scaffolding you may copy

This is test scaffolding, not engine code, so copying it is fine:

```python
# tests/conftest.py
import os
import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

REAL_PATH = os.path.expanduser("~/models/Qwen3-0.6B")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="session")
def tiny_dir(tmp_path_factory):
    """A tiny random Qwen3 saved in the same file format as the real model."""
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=1000, hidden_size=64, intermediate_size=192,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        head_dim=32, max_position_embeddings=512, rms_norm_eps=1e-6,
        rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
        tie_word_embeddings=True,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    path = tmp_path_factory.mktemp("tiny_qwen3")
    model.save_pretrained(path)  # writes config.json + model.safetensors
    return path


@pytest.fixture(scope="session")
def tiny_hf(tiny_dir):
    return AutoModelForCausalLM.from_pretrained(tiny_dir, dtype=torch.float32).to(DEVICE).eval()


@pytest.fixture(scope="session")
def hf():
    return AutoModelForCausalLM.from_pretrained(REAL_PATH, dtype=torch.float32).to(DEVICE).eval()


@pytest.fixture(scope="session")
def tok():
    return AutoTokenizer.from_pretrained(REAL_PATH)
```

Register the `slow` marker in `pyproject.toml` under `[tool.pytest.ini_options]`:

```toml
markers = ["slow: needs the real model and the GPU"]
```

Then `pytest -m "not slow"` runs only the fast tests.

> Note: transformers 5.x writes `rope_parameters` into a saved `config.json`, while the official Qwen3-0.6B `config.json` has `rope_theta` at the top level. Your config reader must handle both (step 1.1).

### How to catch Hugging Face's inner values

Use forward hooks:

```python
saved = {}
def save_io(name):
    def hook(module, args, output):
        saved[name] = (args, output)
    return hook

handle = hf.model.layers[0].mlp.register_forward_hook(save_io("mlp0"))
hf(input_ids)          # one forward pass fills `saved`
handle.remove()        # always remove hooks when done
```

- A module called with keyword arguments gets an empty `args`. Use `register_forward_hook(hook, with_kwargs=True)`, and the hook then receives `(module, args, kwargs, output)`.
- In transformers 5.x, a decoder layer returns a plain tensor, while `self_attn` returns a tuple, so use `output[0]` for attention.
- To speed tests up, save reference tensors to `tests/fixtures/*.pt` once, and load them in later runs.

### Tolerances

| What you compare | dtype | Tolerance to start with |
| --- | --- | --- |
| One module (RMSNorm, MLP, attention) | fp32 | `atol=1e-5, rtol=1e-5` |
| Full 28-layer model logits | fp32 | `atol=1e-3` |
| Your bf16 model vs. your fp32 model | bf16 | same top-1 token at most positions; where not, the fp32 top-2 logits are nearly tied |
| A Triton kernel vs. a PyTorch fp32 reference | bf16 output | `atol=1e-2, rtol=1e-2` |

Why these numbers: fp32 keeps about 7 decimal digits (machine epsilon 2⁻²³ ≈ 1.2 × 10⁻⁷). bf16 keeps only about 2–3 (epsilon 2⁻⁷ = 0.0078). If you need a much looser tolerance in fp32, **suspect a bug before you suspect rounding.**

Other test habits:

- Set seeds: `torch.manual_seed(0)`.
- Keep TF32 off in tests (PyTorch's default for matmuls). If every module is off by about 1e-3, check `torch.backends.cuda.matmul.allow_tf32`.
- Wrap engine forward passes in `torch.inference_mode()`.
- Test edge cases: sequence length 1, very long sequences, and later block boundaries (15, 16, 17 tokens with 16-token blocks).

## C6. How we benchmark

1. Laptop **plugged in**, Windows power mode on **best performance**, other GPU-heavy apps closed.
2. **Warm up** first (at least 3 runs that you don't time). The first CUDA or Triton call compiles and allocates.
3. Time with `torch.cuda.Event` and call `torch.cuda.synchronize()` before reading the time. GPU calls return before the GPU has finished.
4. Run **at least 3 times** and report the **median**.
5. Save results as JSON in `bench/results/` with the date, git commit, PyTorch version and GPU name.
6. Note the GPU temperature and clocks once (`nvidia-smi`). Laptop GPUs slow down when hot.
7. Compare like with like: same model, dtype, prompts and output lengths. For throughput tests, use fixed output lengths ("ignore EOS").

## C7. Using AI while you learn

- After any explanation or hint, explain it back in your own words before you code.
- Don't paste code you can't explain. If you use a snippet, rewrite it in your own style and add a comment on why it works.
- Keep a "Concepts I can now explain" list at the bottom of `DEVLOG.md`. Interviewers love these.
- When stuck, first try the three-question check: What exactly did I expect? What exactly happened? What is the smallest input that shows the difference?

---

# Part D — Learning map: what to learn, when, and where

Learn **just in time**. Each step in Parts G–K has its own "Learn first" list. This part is the big picture.

## D1. Python (enough now; asyncio in Phase 5)

- Classes, `@dataclass`, type hints, generators (`yield`), context managers (`with`), `collections.deque`.
- Phase 5 only: `asyncio` (event loop, tasks, queues) and threads.
- Where: [Python dataclasses docs](https://docs.python.org/3/library/dataclasses.html), [asyncio docs](https://docs.python.org/3/library/asyncio.html).

## D2. PyTorch tensors (needed in Phase 1)

- Shapes, `view` vs `reshape`, `transpose`, `contiguous`, broadcasting, advanced indexing (`x[idx]`), `gather`/`index_select`/`index_copy_`, `torch.cat`, dtypes (`float32`, `bfloat16`), devices, `torch.inference_mode()`.
- Where: [Tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html), [Broadcasting semantics](https://docs.pytorch.org/docs/stable/notes/broadcasting.html), [Tensor-Puzzles by Sasha Rush](https://github.com/srush/Tensor-Puzzles) (great practice: solve 5–10 puzzles).

## D3. Transformers (needed in Phase 1)

- Embeddings, attention (Q, K, V), causal mask, multi-head attention, residual stream, MLP, layer norm, logits.
- Where, in this order:
    1. [3Blue1Brown: Attention in transformers, step by step (Deep Learning ch. 6)](https://www.youtube.com/watch?v=eMlx5fFNoYc) — the picture in your head.
    2. [Karpathy: Let's build GPT, from scratch, in code](https://www.youtube.com/watch?v=kCc8FmEb1nY) — the natural next step after makemore.
    3. [The Illustrated Transformer (Jay Alammar)](https://jalammar.github.io/illustrated-transformer/) — diagrams of every step.
    4. Optional: [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/).
- Modern parts used by Qwen3: [RMSNorm paper](https://arxiv.org/abs/1910.07467), [RoPE: the RoFormer paper](https://arxiv.org/abs/2104.09864) and [EleutherAI's RoPE blog](https://blog.eleuther.ai/rotary-embeddings/), [GQA paper](https://arxiv.org/abs/2305.13245), [SwiGLU: GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388).

## D4. Numbers inside the computer (Phase 1 onward)

- fp32 vs bf16 (range vs. precision), rounding, why sums are done in fp32, stable softmax (subtract the max), log-sum-exp.
- Where: [bfloat16 on Wikipedia](https://en.wikipedia.org/wiki/Bfloat16_floating-point_format), and Karpathy's videos (he shows softmax stability).

## D5. Tokenizers and text (Phase 1–2)

- Byte-level BPE, why one character can be split across tokens, UTF-8 bytes.
- Where: [Karpathy: Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE), [Python Unicode HOWTO](https://docs.python.org/3/howto/unicode.html), [Hugging Face tokenizers docs](https://huggingface.co/docs/tokenizers/index).

## D6. Inference basics: KV cache, decoding, sampling (Phase 2)

- Prefill vs. decode, KV cache, greedy vs. sampling, temperature, top-k, top-p.
- Where: [Raschka: Understanding and coding the KV cache from scratch](https://sebastianraschka.com/blog/2025/coding-the-kv-cache-in-llms.html), [Hugging Face: How to generate text](https://huggingface.co/blog/how-to-generate), [kipply: Transformer Inference Arithmetic](https://kipp.ly/blog/transformer-inference-arithmetic/), [Nucleus sampling paper](https://arxiv.org/abs/1904.09751).

## D7. GPU performance thinking (start reading in Phase 2; needed in Phases 3–4)

- Memory-bound vs. compute-bound, arithmetic intensity, roofline, kernel launch overhead, operator fusion, GPU memory hierarchy (DRAM, L2, shared memory/SRAM, registers), SMs and warps.
- Where:
    1. [Horace He: Making Deep Learning Go Brrrr From First Principles](https://horace.io/brrr_intro.html) — the most important single article for this project.
    2. [How to Scale Your Model: All About Rooflines](https://jax-ml.github.io/scaling-book/roofline/) and [All About Transformer Inference](https://jax-ml.github.io/scaling-book/inference/) (written for TPUs, but the ideas are the same).
    3. [Modal GPU Glossary](https://modal.com/gpu-glossary) — look up any GPU word here.
    4. [Lilian Weng: Large Transformer Model Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) — a map of the whole field.

## D8. Serving systems (Phase 3)

- Static vs. continuous batching, paging, fragmentation, scheduling, preemption.
- Your OS course helps here: PagedAttention is OS virtual-memory paging applied to the KV cache. A **block table** is a **page table**.
- Where: [vLLM / PagedAttention paper](https://arxiv.org/abs/2309.06180), [Anyscale: How continuous batching enables 23x throughput](https://www.anyscale.com/blog/continuous-batching-llm-inference), [Aleksa Gordić: Inside vLLM — Anatomy of a High-Throughput LLM Inference System](https://vllm.ai/blog/anatomy-of-vllm), [Orca paper (OSDI '22)](https://www.usenix.org/conference/osdi22/presentation/yu).

## D9. GPU kernels with Triton (Phase 4)

- Programs, blocks, masks, `tl.load`/`tl.store`, reductions, `tl.dot`, autotuning, online softmax, FlashAttention.
- Where: [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/) (do 01, 02, 03 and 05 in order), [Triton-Puzzles by Sasha Rush](https://github.com/srush/Triton-Puzzles), [GPU MODE lectures](https://github.com/gpu-mode/lectures), [Zihao Ye: From Online Softmax to FlashAttention](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf), [FlashAttention](https://arxiv.org/abs/2205.14135) and [FlashAttention-2](https://arxiv.org/abs/2307.08691), [Flash-Decoding blog](https://crfm.stanford.edu/2023/10/12/flashdecoding.html).

## D10. Fast PyTorch tricks (Phase 4)

- CUDA graphs, `torch.compile`, weight-only quantization.
- Where: [PyTorch blog: Accelerating Generative AI with PyTorch II — GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/) and its code [gpt-fast](https://github.com/pytorch-labs/gpt-fast), [PyTorch blog: Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/), [NVIDIA: CUDA Graph Best Practice for PyTorch](https://docs.nvidia.com/dl-cuda-graph/), [LLM.int8()](https://arxiv.org/abs/2208.07339), [GPTQ](https://arxiv.org/abs/2210.17323), [AWQ](https://arxiv.org/abs/2306.00978).

## D11. Serving APIs and load testing (Phase 5)

- HTTP, Server-Sent Events (SSE), FastAPI async endpoints, the OpenAI chat format, Poisson arrivals, percentiles (P50, P99).
- Where: [FastAPI StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse), [OpenAI chat API reference](https://platform.openai.com/docs/api-reference/chat), [httpx async](https://www.python-httpx.org/async/), [Speculative decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192), [Speculative sampling (Chen et al.)](https://arxiv.org/abs/2302.01318).

## D12. Testing and tools (all phases)

- pytest fixtures and markers, git tags, torch.profiler.
- Where: [pytest docs](https://docs.pytest.org/), [Pro Git book](https://git-scm.com/book/en/v2), [PyTorch profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html).

---

# Part E — Know your model and your GPU: all the numbers

Every design choice in this project comes from these numbers. If you can derive them yourself, you understand the project.

## E1. The config (Qwen3-0.6B)

| Key | Value | What it means |
| --- | --- | --- |
| `hidden_size` | 1,024 | Width of the residual stream (call it d) |
| `num_hidden_layers` | 28 | Number of decoder layers (L) |
| `num_attention_heads` | 16 | Query heads |
| `num_key_value_heads` | 8 | Key/value heads; each one is shared by 16 / 8 = 2 query heads (GQA) |
| `head_dim` | 128 | Size of one head. Note: 16 × 128 = 2,048, **not** 1,024 |
| `intermediate_size` | 3,072 | Width inside the SwiGLU MLP |
| `vocab_size` | 151,936 | Rows in the embedding matrix |
| `rope_theta` | 1,000,000 | Base for the RoPE frequencies |
| `rms_norm_eps` | 1e-6 | The ε inside RMSNorm |
| `tie_word_embeddings` | true | lm_head reuses the embedding matrix |
| `attention_bias` | false | No bias in any projection |
| `max_position_embeddings` | 40,960 | Longest supported context |
| `bos_token_id` / `eos_token_id` | 151643 / 151645 | `<|endoftext|>` / `<|im_end|>` |

Source: [config.json on Hugging Face](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json).

## E2. Parameter count, step by step

PyTorch stores a Linear layer's weight as [out, in], so `q_proj` is 2,048 × 1,024.

| Part | Shape | Parameters |
| --- | --- | --- |
| embed_tokens | 151,936 × 1,024 | 155,582,464 |
| q_proj | 2,048 × 1,024 | 2,097,152 |
| k_proj | 1,024 × 1,024 | 1,048,576 |
| v_proj | 1,024 × 1,024 | 1,048,576 |
| o_proj | 1,024 × 2,048 | 2,097,152 |
| q_norm + k_norm | 128 + 128 | 256 |
| gate_proj + up_proj + down_proj | 3 × (3,072 × 1,024) | 9,437,184 |
| input_layernorm + post_attention_layernorm | 1,024 + 1,024 | 2,048 |
| **One layer** | 6,291,456 + 256 + 9,437,184 + 2,048 | **15,730,944** |
| **28 layers** | 28 × 15,730,944 | **440,466,432** |
| final norm | 1,024 | 1,024 |
| **Total** (lm_head tied to embed_tokens) | 155,582,464 + 440,466,432 + 1,024 | **596,049,920** |

**The 1.5 GB puzzle (solve it in step 1.1):** 596,049,920 × 2 bytes = 1.19 GB, but `model.safetensors` is about 1.5 GB ([file list](https://huggingface.co/Qwen/Qwen3-0.6B/tree/main)). The gap is about 0.31 GB, which is the size of one more 151,936 × 1,024 matrix in bf16. Find that tensor in the file, and check with `torch.equal` whether it matches `embed_tokens`.

## E3. Memory on your 8 GB

| Item | Size | How |
| --- | --- | --- |
| Weights, bf16 | 1.19 GB | 596,049,920 × 2 bytes |
| Weights, fp32 (Phase 1 tests) | 2.38 GB | 596,049,920 × 4 bytes |
| Logits for a 2,048-token prompt, fp32 | 1.24 GB | 2,048 × 151,936 × 4 bytes |
| Logits for the last position only | 0.61 MB | 151,936 × 4 bytes |
| KV cache per token, bf16 | 112 KiB | see below |

So from Phase 2 on, compute logits **only for the positions you sample from**.

KV cache per token (the first 2 counts K and V; the last 2 is bytes per bf16 number):

```latex
2 \times L \times n_{kv} \times d_{head} \times \text{bytes} = 2 \times 28 \times 8 \times 128 \times 2 = 114{,}688 \text{ bytes} = 112 \text{ KiB}
```

| Context length | KV cache for one sequence |
| --- | --- |
| 1,000 tokens | 109 MiB |
| 4,096 tokens | 448 MiB |
| 40,960 tokens (the maximum) | 4.38 GiB |

**Why Phase 3 needs paging:** reserving 4,096 slots for each of 32 users takes 32 × 448 MiB = 14 GiB, which can never fit. If those users really average 1,000 tokens, they need only 32 × 109 MiB = 3.4 GiB. Handing out memory in 16-token blocks fixes this. One block holds 16 × 112 KiB = 1.75 MiB, so a 5 GiB pool holds 2,925 blocks = 46,800 tokens.

**Why GQA matters here:** with 16 KV heads instead of 8, the KV cache would be twice as big (224 KiB per token), and half as many users would fit.

## E4. Speed limits with your measured GPU numbers

Your Phase 0 numbers: **325 GB/s** memory bandwidth and **34 TFLOPS** bf16 matmul.

Decode is limited by memory reads, not by math:

```latex
t_{\text{step}} \ge \frac{\text{bytes read per step}}{\text{memory bandwidth}}
```

1. **Batch 1, no context:** every weight is read once: 1,192,099,840 bytes / 325 GB/s = **3.67 ms**, so at most **273 tokens/s**.
2. **Batch 1, 1,000 tokens of context:** add the KV reads, 1,000 × 114,688 = 114,688,000 bytes, for 1,306,787,840 bytes in total. 1,306,787,840 / 325 GB/s = 4.02 ms, so at most 249 tokens/s.
3. **Math is cheap:** one token needs about 2 × 596M = 1.19 GFLOP. At 34 TFLOPS that is 0.035 ms, about **105 times less** than the memory time. At batch 1, the GPU's math units mostly wait.
4. **Ridge point:** 34 TFLOPS / 325 GB/s ≈ **105 FLOPs per byte**. In decode, each weight byte (half a bf16 number) does about B FLOPs at batch size B: each number is used in one multiply and one add per sequence, so 2 FLOPs per 2 bytes per sequence. Decode stays memory-bound until the batch is around 105, and even longer once you count KV reads.
5. **Reality check:** your Phase 1–2 PyTorch code will run far below 273 tokens/s. Every token launches hundreds of small GPU kernels from Python, and that overhead dominates. You will count them with `torch.profiler` in Phase 2; Phase 4 removes most of them.

**Batching table** (every request has 500 tokens of context; 1.19 GB of weights is read once per step, plus each request's KV):

| Batch B | KV tokens needed | Fits in the 46,800-token pool? | Bytes per step | Memory time | Math time | Max tokens/s |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 500 | yes | 1.25 GB | 3.84 ms | 0.035 ms | 260 |
| 4 | 2,000 | yes | 1.42 GB | 4.37 ms | 0.140 ms | 915 |
| 16 | 8,000 | yes | 2.11 GB | 6.49 ms | 0.561 ms | 2,465 |
| 32 | 16,000 | yes | 3.03 GB | 9.31 ms | 1.122 ms | 3,436 |
| 64 | 32,000 | yes | 4.86 GB | 14.96 ms | 2.244 ms | 4,278 |
| 128 | 64,000 | **no** | — | — | — | — |

What the table teaches:

- Throughput grows a lot with batch size, because the weight read is shared.
- It grows more slowly at large B, because each request still reads its own KV cache. At B = 64, the KV reads (3.67 GB) are bigger than the weights (1.19 GB). That is why a fast attention kernel matters (Phase 4).
- Memory, not math, caps the batch: with 500 tokens each, at most 46,800 / 500 ≈ 93 requests fit at once.
- Every row is memory-bound (memory time > math time).

## E5. Numbers for speculative decoding (Phase 5)

Qwen3-1.7B: hidden size 2,048, intermediate size 6,144, 28 layers, 16 query heads, 8 KV heads, head_dim 128.

| Item | Qwen3-0.6B (draft) | Qwen3-1.7B (target) |
| --- | --- | --- |
| Parameters | 596,049,920 | 1,720,574,976 |
| bf16 weights | 1.19 GB | 3.44 GB |
| KV per token | 114,688 bytes | 114,688 bytes (same L, n_kv and head_dim) |

Both models together need 4.63 GB of weights, so the KV pool will be smaller in Phase 5. The draft costs about 1.19 / 3.44 = **0.35** of the target per decode step (decode is memory-bound, so cost follows bytes).

---

# Part F — Phase 0: Setup and GPU measurement (done)

**Status: done on 11 Dec 2026**, with two small fixes still open (step 0.9).

## What you did

| Step | What | Result |
| --- | --- | --- |
| 0.1 | Updated the NVIDIA driver on Windows only (no Linux driver inside WSL) | ✓ |
| 0.2 | `nvidia-smi` in WSL shows the GPU | GeForce RTX 5060 Laptop GPU, 8 GB |
| 0.3 | Repo and `.venv` on the Linux filesystem | `~/Desktop/infer-from-scratch` |
| 0.4 | PyTorch built with CUDA 12.8+ (Blackwell needs it) | 2.11.0+cu128 |
| 0.5 | Proved the GPU works (capability (12, 0), sm_120 in the arch list) | ✓ |
| 0.6 | Downloaded Qwen3-0.6B | `~/models/Qwen3-0.6B` |
| 0.7 | Measured the GPU: `bench/bandwidth.py` and `bench/matmul.py` | **325 GB/s** and **34 TFLOPS** |
| 0.8 | Repo layout, README, `pyproject.toml`, `requirements.txt`, pushed to GitHub | commit `ecdf239` |

## What you learned

- How to check that WSL sees the GPU, and that PyTorch is built for your GPU's architecture.
- How to time GPU work properly: warm-up, CUDA events, `synchronize`, several runs.
- A real bug story: `N = 9182` instead of 8192. Your own numbers exposed it (C4).
- Your real limits: 325 GB/s, 34 TFLOPS, ridge point ≈ 105 FLOPs per byte, and 273 tokens/s at most for batch 1.

## Step 0.9 — Close out Phase 0 (15 minutes)

1. **Fix the DEVLOG line.** Replace "That was probably a slower power state or heat" with the real story: the earlier runs used `N = 9182` (the typo), so they measured a different matmul. Use the example in C4.
2. **Optional experiment (5 minutes):** set `N = 9182` once more and run `bench/matmul.py`. If you get about 31 TFLOPS again, while 8192 gives about 34, the odd size was the cause, not heat. Write the result in the DEVLOG, then set N back to 8192.
3. **Add `*.egg-info/` to `.gitignore`.**
4. Commit: `step 0.9: close out phase 0 (devlog fix, gitignore)`.
5. Tick 0.9 in Part P and update Current position to step 1.1.

---

# Part G — Phase 1: A correct forward pass

**Phase goal:** load Qwen3-0.6B from its weight file and write the whole transformer yourself. Your logits must match Hugging Face, and greedy decoding must print the same 50 tokens.

**Why this phase matters:** everything later (KV cache, batching, kernels) changes *how* the model runs, never *what* it computes. Phase 1 gives you a correct reference to test all later work against.

**Files you will write:** `engine/config.py`, `engine/weights.py`, `engine/layers.py`, `engine/model.py`, `engine/generate.py`, and the matching tests.

**Suggested schedule (about 1 week):**

| Day | Steps |
| --- | --- |
| 1 | 1.0 (learn) + 1.1 (config and weights) |
| 2 | 1.2 (RMSNorm) + 1.3 (embedding and lm_head) |
| 3 | 1.4 (RoPE) |
| 4 | 1.5 (attention) |
| 5 | 1.6 (MLP) + 1.7 (full model) |
| 6 | 1.8 (greedy generation) + 1.9 (bf16 and numbers) |
| 7 | Buffer: fix review comments, DEVLOG, tag |

**Design choices for Phase 1 (decided now so later phases stay simple):**

1. **No batch dimension.** Use shape `[T, d]` for one sequence of T tokens. In Phase 3 you will pack many sequences into one `[N, d]` tensor, so your code barely changes. Hugging Face uses `[B, T, d]`, so `squeeze(0)` its outputs in tests.
2. **Use `nn.Module` with `nn.Linear(bias=False)` layers.** You get `.to()`, named parameters, and hooks on your own model for debugging. Build the model on the GPU directly with `with torch.device("cuda"): model = Qwen3Model(cfg)`, then copy the weights in.
3. **Inference only.** Call `model.requires_grad_(False)` and run every forward pass inside `torch.inference_mode()`.
4. **Config-driven.** Never write `1024`, `128` or `28` in engine code. Always use `cfg.hidden_size`, `cfg.head_dim` and so on. The tiny-model tests catch mistakes here.
5. **fp32 first, bf16 at the end** (step 1.9).

**Suggested signatures** (you write the bodies):

```python
# engine/config.py
@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
    max_position_embeddings: int
    bos_token_id: int | None
    eos_token_id: int | list[int] | None

    @property
    def q_size(self) -> int: ...    # num_heads * head_dim   (2048 for Qwen3-0.6B)
    @property
    def kv_size(self) -> int: ...   # num_kv_heads * head_dim (1024)
    @property
    def n_rep(self) -> int: ...     # num_heads // num_kv_heads (2)

    @classmethod
    def from_json(cls, path) -> "ModelConfig": ...

# engine/weights.py
def list_tensors(path) -> dict[str, tuple[tuple[int, ...], torch.dtype]]: ...
def load_state(path, device, dtype) -> dict[str, torch.Tensor]: ...

# engine/layers.py
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float): ...
    def forward(self, x: Tensor) -> Tensor: ...

def rope_cos_sin(head_dim: int, theta: float, max_positions: int, device) -> tuple[Tensor, Tensor]: ...
    # returns cos, sin, each [max_positions, head_dim], fp32
def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor: ...
    # x [T, heads, head_dim]; cos, sin [T, head_dim] (already picked by position)

class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig): ...   # q_proj, k_proj, v_proj, o_proj, q_norm, k_norm
    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor: ...   # [T, d] -> [T, d]

class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig): ...   # gate_proj, up_proj, down_proj
    def forward(self, x: Tensor) -> Tensor: ...

# engine/model.py
class DecoderLayer(nn.Module):
    def forward(self, x: Tensor, cos: Tensor, sin: Tensor) -> Tensor: ...

class Qwen3Model(nn.Module):
    def forward(self, input_ids: Tensor, positions: Tensor) -> Tensor: ...  # [T] -> logits [T, vocab]
    @classmethod
    def from_pretrained(cls, path, device="cuda", dtype=torch.float32) -> "Qwen3Model": ...

# engine/generate.py
@torch.inference_mode()
def greedy_generate(model, prompt_ids: list[int], max_new_tokens: int, stop_ids: set[int]) -> list[int]: ...
```

These are suggestions. If you change a signature, write down why in the DEVLOG.

---

## Step 1.0 — Learn the transformer first (half a day)

**Goal:** have a clear picture of one decoder layer before you write any code.

**Learn first:**

| Resource | Time | Focus on |
| --- | --- | --- |
| [3Blue1Brown: Attention in transformers, step by step](https://www.youtube.com/watch?v=eMlx5fFNoYc) | 26 min | What Q, K and V mean; the causal mask; multiple heads |
| [Karpathy: Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) | ~2 h | Self-attention in code, the residual stream, generation |
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | 30 min | The matrix shapes at every step |
| [EleutherAI: Rotary embeddings](https://blog.eleuther.ai/rotary-embeddings/) | 20 min | Why RoPE rotates pairs of numbers |

**The idea:** a decoder-only transformer turns token ids into "next-token scores":

1. **Embedding:** each token id becomes a vector of 1,024 numbers.
2. **28 decoder layers.** Each layer adds two things onto the vector (the "residual stream"):
    - **Attention:** each token looks at earlier tokens and pulls in information from them.
    - **MLP:** each token processes its own vector on its own.
3. **Final norm + lm_head:** the last vector becomes 151,936 scores (logits), one per vocabulary token.

**Check yourself:**

<details><summary>1. Why can token 5 look at token 3 but not token 7?</summary>

Because the model is trained to predict the next token. If token 5 could see token 7, it would be cheating. The causal mask blocks every future position.
</details>

<details><summary>2. What does "residual stream" mean?</summary>

The vector of each token flows through all layers. Each layer *adds* its output to it (x = x + layer(x)) instead of replacing it. So information from early layers is kept.
</details>

<details><summary>3. Which parts mix information between tokens, and which work on each token alone?</summary>

Only attention mixes tokens. Embedding, RMSNorm, MLP and lm_head work on each token separately. This is why linear layers don't care about sequence boundaries, which matters a lot in Phase 3.
</details>

---

## Step 1.1 — Read the config and the weights

**Goal:** read `config.json` into a `ModelConfig`, list every tensor in `model.safetensors`, and load them all into your own structure, with nothing missing and nothing left over.

**Why it matters:** if the names, shapes or dtypes are wrong, nothing after this can work. You will also solve the 1.5 GB puzzle and learn how "tied" weights are stored.

**Learn first:**

- [safetensors docs](https://huggingface.co/docs/safetensors/index): the file is a small JSON header (names, shapes, dtypes, byte offsets) followed by raw bytes. That is why it can load fast and safely.
- [Python dataclasses](https://docs.python.org/3/library/dataclasses.html).

**The idea, step by step:**

1. `config.json` is plain JSON. Read it with `json.load`.
2. The config format changed between library versions. Your reader must handle both:
    - `rope_theta` can be a top-level key (the official Qwen3-0.6B file) **or** inside `rope_parameters["rope_theta"]` (files saved by transformers 5.x, such as your tiny test model).
    - The dtype can be under `torch_dtype` or `dtype`. You don't need it, because you choose the dtype yourself.
3. Open the weights with `from safetensors import safe_open` and `with safe_open(path, framework="pt", device="cuda") as f:`. Then `f.keys()` lists names, and `f.get_tensor(name)` loads one tensor.
4. Expected count: 11 tensors per layer × 28 layers + 2 (embedding and final norm) = **310**. Count them in the real file and compare. Then solve the puzzle from E2.
5. Map each name to your module. The names:
    - `model.embed_tokens.weight`, `model.norm.weight`
    - for each layer i:
        - `model.layers.{i}.self_attn.q_proj.weight`, `k_proj`, `v_proj`, `o_proj`
        - `model.layers.{i}.self_attn.q_norm.weight`, `k_norm`
        - `model.layers.{i}.mlp.gate_proj.weight`, `up_proj`, `down_proj`
        - `model.layers.{i}.input_layernorm.weight`, `post_attention_layernorm.weight`

**Spec:**

- `ModelConfig.from_json(path)` returns a frozen dataclass with the fields above.
- `list_tensors(path)` returns `{name: (shape, dtype)}`.
- `load_state(path, device, dtype)` returns `{name: tensor}` on the device, cast to dtype.
- `Qwen3Model.from_pretrained(path, device, dtype)` builds the model and copies every tensor into the right parameter. It checks every shape. It raises an error listing missing or unexpected names, except the puzzle tensor, which you handle on purpose and explain in a comment.
- It must work for **both** the real model (which has the extra tensor) **and** the tiny test model (saved by transformers 5.x, which may not have it).

**Tests (done when):**

- [ ] `test_config.py`: the real config gives hidden 1,024, 28 layers, 16 heads, 8 KV heads, head_dim 128, `q_size == 2048`, `kv_size == 1024`, `n_rep == 2`, `rope_theta == 1e6`.
- [ ] `test_config.py`: the tiny model's config (with `rope_parameters`) is also read correctly.
- [ ] `test_weights.py`: the tensor count matches what you expect, and the total parameter count equals 596,049,920 after handling the puzzle tensor.
- [ ] `test_weights.py`: every parameter of `Qwen3Model` equals Hugging Face's matching parameter, using `torch.equal` (fp32), for the tiny model and the real model.

**Common bugs:**

- Forgetting the `model.` prefix in names.
- Loading the weights on the CPU, then moving them one by one (slow). Load them on the GPU directly.
- Building the model with random init and *then* loading, which wastes time and memory. Fine for now, but know it.
- Hard-coding 310 tensors: the tiny model has a different count. Compute the expected count from the config.

**Check yourself:**

<details><summary>1. How many bytes does model.embed_tokens.weight take in bf16?</summary>

151,936 × 1,024 = 155,582,464 numbers. × 2 bytes = 311,164,928 bytes ≈ 0.31 GB.
</details>

<details><summary>2. Why does a frozen dataclass help here?</summary>

Nobody can change the config by accident in the middle of a run. All code reads the same numbers.
</details>

<details><summary>3. What does "tied" mean for lm_head?</summary>

lm_head uses the same matrix as the embedding. The embedding maps a token id to a vector (pick row i). lm_head maps a vector back to scores for every token (multiply by the matrix transposed). One matrix, used at both ends.
</details>

**DEVLOG + commit:** `step 1.1: config + safetensors loader, puzzle solved`. Write the puzzle answer in your own words.

---

## Step 1.2 — RMSNorm

**Goal:** write RMSNorm and match Hugging Face to `atol=1e-5` in fp32.

**Why it matters:** RMSNorm appears 2 times in each layer, plus once at the end, plus inside attention for q and k (QK-norm). That is 28 × 4 + 1 = 113 uses per forward pass.

**Learn first:** [RMSNorm paper](https://arxiv.org/abs/1910.07467), abstract and section 3 (15 minutes).

**The idea, step by step:**

RMSNorm divides each vector by its root-mean-square, then scales each entry by a learned weight:

```latex
y_i = \frac{x_i}{\sqrt{\frac{1}{d}\sum_{j=1}^{d} x_j^2 + \epsilon}} \, w_i
```

Worked example with d = 4, x = [1, 2, 3, 4] and w = [1, 1, 1, 1]:

1. Squares: 1, 4, 9, 16.
2. Mean of squares: (1 + 4 + 9 + 16) / 4 = 30 / 4 = 7.5.
3. Add ε and take the root: √(7.5 + 0.000001) = 2.7386.
4. Divide each entry: 1 / 2.7386 = 0.3651, 2 / 2.7386 = 0.7303, 3 / 2.7386 = 1.0954, 4 / 2.7386 = 1.4606.
5. Check: the mean of y² is (0.1333 + 0.5333 + 1.2000 + 2.1333) / 4 = 4 / 4 = 1. The vector now has "size" 1.

Physics picture: it is like normalizing a vector to unit length (here, unit RMS), then stretching each axis by its own factor w.

**Spec:**

- `RMSNorm(dim, eps)` holds `weight` of shape `[dim]`.
- `forward(x)` works on the last dimension of any shape: `[T, 1024]` for the residual stream, `[T, heads, 128]` for QK-norm.
- Order (match Hugging Face): cast x to fp32 → mean of squares over the last dim → multiply by `torch.rsqrt(mean + eps)` → cast back to the input dtype → multiply by weight.

**Tests (done when):**

- [ ] The worked example above gives [0.3651, 0.7303, 1.0954, 1.4606] (atol 1e-4).
- [ ] Random input `[7, 1024]` through `hf.model.layers[0].input_layernorm` vs. yours (with the same weight): `atol=1e-5`.
- [ ] Random input `[7, 16, 128]` through `hf.model.layers[0].self_attn.q_norm` vs. yours: `atol=1e-5`.

**Common bugs:**

- Mean over the wrong dimension (use `dim=-1, keepdim=True`).
- Using `x.norm()` (the L2 norm) instead of the RMS. They differ by a factor of √d.
- In bf16: multiplying by the weight before casting back. It passes in fp32 and fails in bf16.

**Check yourself:**

<details><summary>1. How is RMSNorm different from LayerNorm?</summary>

LayerNorm also subtracts the mean and has a bias. RMSNorm skips both: it only divides by the RMS and scales. It is a bit cheaper and works just as well in practice.
</details>

<details><summary>2. Why compute the mean of squares in fp32?</summary>

Squares of numbers near 30 are near 900. bf16 keeps only 2–3 digits, so adding 1,024 of them loses a lot of precision. fp32 keeps about 7 digits.
</details>

**DEVLOG + commit:** `step 1.2: RMSNorm + tests vs HF (atol 1e-5)`.

---

## Step 1.3 — Embedding and the tied lm_head

**Goal:** turn token ids into vectors, and final vectors into logits, using one shared matrix E of shape `[151936, 1024]`.

**The idea, step by step:**

1. **Embedding = row lookup.** For ids `[785, 6722, 315]`, take rows 785, 6722 and 315 of E. Result: `[3, 1024]`. In code: `E[ids]`.
2. **lm_head = matmul with the same matrix.** For final vectors h of shape `[T, 1024]`, logits = `h @ E.T`, shape `[T, 151936]`. Score for token j = dot product of h with row j of E.
3. **Why tie them?** It saves 155.6M parameters (0.31 GB in bf16) and it makes sense: a token's "input meaning" and "output meaning" should be similar.

**Spec:** `Qwen3Model` has `embed_tokens` (`nn.Embedding` or a raw weight) and computes logits with the same weight. No separate lm_head parameter, unless you decided otherwise in the puzzle (explain why in a comment).

**Tests (done when):**

- [ ] Tokenize "The capital of France is" with the Hugging Face tokenizer. Your embedding rows equal `hf.model.embed_tokens(ids)` exactly (`torch.equal`).
- [ ] For a random h of shape `[5, 1024]`, your logits equal `h @ E.T` computed by hand.

**Check yourself:**

<details><summary>How many multiply-adds does lm_head need for one token?</summary>

1,024 × 151,936 = 155,582,464 multiply-adds, about 311M FLOPs (2 FLOPs each). That is 26% of all the model's weight reads per token, a fact that matters for quantization in Phase 4.
</details>

**DEVLOG + commit:** `step 1.3: embedding + tied lm_head`.

---

## Step 1.4 — RoPE (rotary position embedding)

**Goal:** build cos and sin tables and rotate q and k exactly like Hugging Face.

**Why it matters:** attention by itself doesn't know token order. RoPE puts position into q and k in a way that makes the attention score depend on the **distance** between tokens.

**Learn first:** [EleutherAI: Rotary Embeddings: A Relative Revolution](https://blog.eleuther.ai/rotary-embeddings/) (20 min); optional: [RoFormer paper](https://arxiv.org/abs/2104.09864), section 3.

**The idea, step by step:**

RoPE treats each head's 128 numbers as 64 pairs, like 64 points on a plane. It rotates each point by an angle that grows with the token's position m:

```latex
\begin{pmatrix} x'_j \\ x'_{j+64} \end{pmatrix} =
\begin{pmatrix} \cos(m\,\omega_j) & -\sin(m\,\omega_j) \\ \sin(m\,\omega_j) & \cos(m\,\omega_j) \end{pmatrix}
\begin{pmatrix} x_j \\ x_{j+64} \end{pmatrix},
\qquad \omega_j = \theta^{-2j/128},\quad j = 0, \dots, 63
```

1. **Frequencies.** With θ = 1,000,000, think of 64 clock hands that turn at different speeds:
    - ω₀ = 1,000,000⁰ = 1 rad per token: one full turn every 2π ≈ 6.3 tokens.
    - ω₁ = 1,000,000^(−2/128) = 0.8058 rad per token: one turn every 7.8 tokens.
    - ω₆₃ = 1,000,000^(−126/128) = 1.24 × 10⁻⁶ rad per token: one turn every 5.06 million tokens.
    - Fast hands tell apart nearby positions; slow hands tell apart far ones.
2. **Worked example** at position m = 5, pair j = 1:
    1. Angle = 5 × 0.8058 = 4.029 rad.
    2. cos(4.029) = −0.631 and sin(4.029) = −0.776.
    3. The point (x, y) = (1, 0) becomes (x·cos − y·sin, x·sin + y·cos) = (1 × −0.631 − 0, 1 × −0.776 + 0) = (−0.631, −0.776).
3. **Why relative?** Rotating q by angle mω and k by angle nω, then taking the dot product, gives the same result as rotating by (m − n)ω once. Rotations compose like that, the same way two rotations of a rigid body combine into one.
4. **The pairing (the classic bug):** Qwen3 pairs dimension j with **j + 64** (the two halves of the head), not neighbours 2j and 2j + 1. In code:
    - `rotate_half(x) = cat(-x[..., 64:], x[..., :64])`
    - `out = x * cos + rotate_half(x) * sin`
    - where cos and sin have shape `[T, 128]`, built as `cat(angles, angles)` so both halves use the same angles.
5. **Tables:** build `angles[m, j] = m × ω_j` for all positions m once, in fp32, then cos and sin of that. Pick rows by position: `cos[positions]`. Hugging Face builds the angles in fp32 and then casts cos and sin to the model's dtype. Do the same so that bf16 matches later.

**Spec:**

- `rope_cos_sin(head_dim, theta, max_positions, device)` returns cos and sin, each `[max_positions, head_dim]`, fp32.
- `apply_rope(x, cos, sin)` with x `[T, heads, head_dim]` and cos/sin `[T, head_dim]` (broadcast over heads) returns the same shape.

**Tests (done when):**

- [ ] The worked example: position 5, pair 1, input (1, 0) gives (−0.631, −0.776).
- [ ] Your tables match `hf.model.rotary_emb(x, position_ids)` (it returns cos and sin of shape `[1, T, 128]`): `atol=1e-6`.
- [ ] **Distance test:** rotate a random q at position 10 and a random k at position 7, and take their dot product. Do the same at positions 103 and 100. The two results match (`atol=1e-4`), because the distance is 3 both times.
- [ ] RoPE keeps vector length: `‖apply_rope(x)‖ == ‖x‖` for every head vector (a rotation never changes length).

**Common bugs:**

- Pairing neighbours (2j, 2j + 1) instead of (j, j + 64).
- Exponent `−j/128` instead of `−2j/128`.
- Using positions 1..T instead of 0..T−1.
- Building tables in bf16: angles like 40,000 × 1.0 lose precision. Build them in fp32.

**Check yourself:**

<details><summary>1. Why does a rotation keep the vector's length, and why is that nice?</summary>

A rotation matrix is orthogonal: R^T R = I, so ‖Rx‖² = x^T R^T R x = x^T x. RoPE adds position without changing the "size" of q and k, so it doesn't distort the attention scores' scale.
</details>

<details><summary>2. Show why the dot product depends only on m − n.</summary>

(R_m q) · (R_n k) = q^T R_m^T R_n k = q^T R_{n−m} k, because R_m^T = R_{−m} and R_{−m} R_n = R_{n−m}. Only the difference n − m appears.
</details>

**DEVLOG + commit:** `step 1.4: RoPE tables + apply_rope, distance test`.

---

## Step 1.5 — Attention: GQA, QK-norm and the causal mask

**Goal:** write the attention block for one sequence and match `self_attn` from Hugging Face.

**Why it matters:** attention is the only part that mixes tokens. It is also where the KV cache (Phase 2) and paging (Phase 3) live, so you will change this code the most. Understand every shape.

**Learn first:** re-watch the attention part of [Karpathy's GPT video](https://www.youtube.com/watch?v=kCc8FmEb1nY); read the [GQA paper](https://arxiv.org/abs/2305.13245), abstract and figure 2.

**The idea, step by step** (T tokens, x is `[T, 1024]`):

1. q = x @ Wq.T gives `[T, 2048]`; view it as `[T, 16, 128]` (16 heads of 128).
2. k = x @ Wk.T gives `[T, 1024]`; view it as `[T, 8, 128]`. Same for v.
3. **QK-norm:** RMSNorm over the last dim (128) of q and k, with `q_norm` and `k_norm` weights. This comes **before** RoPE. (QK-norm keeps the attention scores from growing too large.)
4. **RoPE** on q and k. Never on v.
5. **GQA:** each KV head serves 16 / 8 = 2 query heads. Expand k and v to 16 heads with `repeat_interleave(2, dim=1)`, so query heads 0 and 1 use KV head 0, heads 2 and 3 use KV head 1, and so on (query head h uses KV head h // 2). Plain `repeat` gives the order 0..7, 0..7, which is wrong.
6. Move heads first: `[16, T, 128]`. Scores = q @ kᵀ × scale gives `[16, T, T]`, where scale = 1/√128 = 1/11.3137 = 0.0884.
7. **Causal mask:** set score[h, i, j] = −∞ wherever j > i. Softmax over the last dim, in fp32.
8. out = probs @ v gives `[16, T, 128]`; move it back to `[T, 16, 128]`, then reshape to `[T, 2048]`.
9. o_proj: `[T, 2048] @ Wo.T` gives `[T, 1024]`.

```latex
\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{128}} + M\right) V
```

**Worked example of the mask and softmax** (one head, T = 3, scores already scaled):

| Row (query) | Raw scores | After mask | Softmax |
| --- | --- | --- | --- |
| token 0 | [2.0, 1.0, 0.1] | [2.0, −∞, −∞] | [1, 0, 0] |
| token 1 | [2.0, 1.0, 0.1] | [2.0, 1.0, −∞] | [0.731, 0.269, 0] |
| token 2 | [2.0, 1.0, 0.1] | [2.0, 1.0, 0.1] | [0.659, 0.242, 0.099] |

Row 1, step by step: e^2.0 = 7.389 and e^1.0 = 2.718; the sum is 10.107; 7.389 / 10.107 = 0.731 and 2.718 / 10.107 = 0.269. Row 2: e^0.1 = 1.105, the sum is 11.213, so 7.389 / 11.213 = 0.659, 2.718 / 11.213 = 0.242 and 1.105 / 11.213 = 0.099. e^(−∞) = 0, so masked positions get exactly zero weight.

**Why divide by √128?** If q and k have entries with variance about 1, their dot product over 128 entries has variance about 128, so a standard deviation of about √128 = 11.3. Dividing by 11.3 brings it back to about 1, so softmax doesn't become almost one-hot too early.

**Spec:** `Attention.forward(x [T, d], cos [T, 128], sin [T, 128]) -> [T, d]`. Fields: `q_proj`, `k_proj`, `v_proj`, `o_proj` (`nn.Linear`, bias=False), `q_norm`, `k_norm` (`RMSNorm(head_dim)`). Use `cfg.n_rep` and `cfg.head_dim`; no hard-coded numbers.

**Tests (done when):**

- [ ] Hook `hf.model.layers[0].input_layernorm` (its output is the attention input) and `hf.model.layers[0].self_attn` (use `output[0]`). Feed the same input and cos/sin to yours: `atol=1e-5` (fp32).
- [ ] Swap steps 6–8 for `F.scaled_dot_product_attention(q, k, v, is_causal=True)` (with heads first) and check that nothing changes (`atol=1e-5`).
- [ ] T = 1 works (a single token attends only to itself).
- [ ] The tiny model passes too (4 query heads, 2 KV heads, head_dim 32).

**Common bugs:**

- `view` on a tensor that isn't contiguous after `transpose` (use `reshape`, or `contiguous()` first).
- QK-norm after RoPE instead of before.
- `repeat` instead of `repeat_interleave`.
- Masking with a large negative number in bf16 that overflows; use `float("-inf")`, or `masked_fill` with the dtype's minimum value.
- Softmax over the wrong dimension (it must be over keys, the last dim).

**Check yourself:**

<details><summary>1. How much smaller is the KV cache thanks to GQA here?</summary>

With 16 KV heads (no GQA), K and V would have 16 × 128 = 2,048 numbers each per token per layer. With 8 KV heads: 1,024. So the cache is 2× smaller: 112 KiB instead of 224 KiB per token.
</details>

<details><summary>2. Why is the attention cost O(T²) for a prompt?</summary>

Scores are [T, T]: every token is compared with every earlier token. Doubling the prompt length makes this part 4× more work.
</details>

**DEVLOG + commit:** `step 1.5: attention (GQA + QK-norm + RoPE + causal mask), matches HF`.

---

## Step 1.6 — SwiGLU MLP

**Goal:** write the MLP and match `hf.model.layers[0].mlp`.

**Learn first:** [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), section 2 (10 minutes).

**The idea, step by step:**

```latex
\text{MLP}(x) = W_{down}\left(\text{silu}(W_{gate}\,x) \odot W_{up}\,x\right), \qquad \text{silu}(z) = z \cdot \sigma(z)
```

1. gate = x @ W_gate.T gives `[T, 3072]`; up = x @ W_up.T gives `[T, 3072]`.
2. Multiply element by element: silu(gate) × up.
3. down: `[T, 3072] @ W_down.T` gives `[T, 1024]`.

Worked example, one number: σ(1) = 1 / (1 + e⁻¹) = 1 / 1.3679 = 0.7311, so silu(1) = 1 × 0.7311 = 0.7311. And silu(−1) = −1 × σ(−1) = −1 × 0.2689 = −0.2689. If gate gives 1.0 and up gives 2.0, the product is 0.7311 × 2.0 = 1.4621.

The "gate" decides how much of "up" passes through, like a smooth on/off switch.

**Tests (done when):**

- [ ] Random input `[7, 1024]`: yours vs. `hf.model.layers[0].mlp`, `atol=1e-5`.
- [ ] The worked example: silu(1) = 0.7311 and silu(−1) = −0.2689.

**Common bugs:** swapping gate and up (silu must go on gate), or using GELU instead of SiLU.

**DEVLOG + commit:** `step 1.6: SwiGLU MLP`.

---

## Step 1.7 — Decoder layer and the full model

**Goal:** chain everything into the full model. Logits for a real prompt match Hugging Face to `atol=1e-3` (fp32).

**The idea, step by step:**

Each layer adds its results onto the residual stream, with a norm before each part (pre-norm):

```latex
h = x + \text{Attn}(\text{RMSNorm}_1(x)), \qquad \text{out} = h + \text{MLP}(\text{RMSNorm}_2(h))
```

Full model:

1. x = embed(ids) → `[T, 1024]`.
2. cos, sin = tables picked at positions 0..T−1 → `[T, 128]` each.
3. For each of the 28 layers: x = layer(x, cos, sin).
4. x = final RMSNorm(x).
5. logits = x @ E.T → `[T, 151936]`.

**Tests (done when):**

- [ ] **Layer by layer:** hook every Hugging Face decoder layer (in transformers 5.x each returns a tensor) and compare with your layer outputs one by one. The first layer that differs tells you which part is wrong.
- [ ] **Full logits** for "The capital of France is" vs. `hf(ids).logits[0]`, fp32, `atol=1e-3`. Also check that the argmax token at the last position matches. It should be " Paris" or similar: decode it and look.
- [ ] Tiny model: full logits vs. `tiny_hf`, `atol=1e-4`.

**Common bugs:**

- Adding the residual to the *normed* x instead of the original x.
- Forgetting the final norm.
- Building cos and sin for the wrong positions.

**Check yourself:**

<details><summary>If layer 0 matches but layer 1 doesn't, what could be wrong?</summary>

Something that only shows up when the input isn't the raw embedding: for example, the residual uses the normed x, or the second norm is missing. Layer 0's attention and MLP alone are fine, since they matched.
</details>

**DEVLOG + commit:** `step 1.7: full Qwen3 forward pass, logits match HF (atol 1e-3)`.

---

## Step 1.8 — Greedy generation (no cache yet)

**Goal:** generate text one token at a time. Your 50 tokens equal Hugging Face's 50 tokens.

**The idea, step by step:**

1. Start with the prompt ids.
2. Loop: run the full model on **all** ids so far → logits `[T, vocab]`.
3. Take the last row; pick the argmax token (greedy).
4. Append it. Stop after 50 new tokens or at an end token: **151645** (`<|im_end|>`) or **151643** (`<|endoftext|>`). Confirm both in `generation_config.json`.
5. Each step recomputes the whole prefix, so step n costs about n units and the total for n tokens is 1 + 2 + … + n = n(n + 1)/2, which is O(n²). Phase 2 fixes this with the KV cache.

**Spec:** `greedy_generate(model, prompt_ids, max_new_tokens, stop_ids) -> list[int]` (new ids only).

**Tests (done when):**

- [ ] On 5 different prompts, fp32: the same 50 token ids as `hf.generate(ids, do_sample=False, max_new_tokens=50)`. If Hugging Face stops early at an end token, compare up to that point.
- [ ] Decode and print the text, and read it. Does it make sense?

**Then try the chat format:**

```python
text = tok.apply_chat_template(
    [{"role": "user", "content": "Explain RoPE in one sentence."}],
    add_generation_prompt=True, enable_thinking=False, tokenize=False,
)
print(text)  # look at the special tokens: <|im_start|>, <|im_end|>, and the empty think block
```

Greedy is for testing only. Qwen's [model card](https://huggingface.co/Qwen/Qwen3-0.6B) says to avoid greedy decoding in real use, because it can degrade output and repeat endlessly. Sampling comes in Phase 2.

**Check yourself:**

<details><summary>For a 20-token prompt and 50 new tokens, how many token positions does your naive loop process in total?</summary>

Step 1 processes 20 tokens, step 2 processes 21, …, step 50 processes 69. Sum = 50 × (20 + 69) / 2 = 50 × 44.5 = 2,225 positions. With a KV cache: 20 + 49 = 69 positions (the prompt once, then one new token per step). That is 32× less work.
</details>

**DEVLOG + commit:** `step 1.8: greedy generation matches HF on 5 prompts`.

---

## Step 1.9 — Switch to bf16 and take your first numbers

**Goal:** run in bf16, check that it still behaves, and measure speed and memory.

**The idea:**

- bf16 halves the memory (1.19 GB instead of 2.38 GB) and the bytes read per step, so decode can be up to about 2× faster.
- Keep the RMSNorm mean and the softmax in fp32 (you already do).
- Exact equality with fp32 isn't expected: bf16 keeps only 2–3 digits.

**Tests (done when):**

- [ ] Over a few hundred tokens of normal text, your bf16 and fp32 models pick the same top-1 token at most positions. Where they differ, the fp32 top-2 logits are nearly tied. Print a few of these cases and look at them.
- [ ] Measure: tokens/s of `greedy_generate` for 200 new tokens, in fp32 and in bf16, plus `torch.cuda.max_memory_allocated()`. Follow the rules in C6.
- [ ] Write everything in `DEVLOG.md` and in `bench/results/phase1.json`.

**What to expect:** far below the 273 tokens/s limit, because of the O(n²) recompute and Python overhead. That's fine: this is your baseline, and every later phase is measured against it.

**Phase 1 exit checklist:**

- [ ] All Phase 1 tests pass: `pytest -m "not slow"`, then `pytest`.
- [ ] README updated: Phase 1 marked done, with your first numbers.
- [ ] DEVLOG has entries for 1.1 to 1.9, each with an "explain it back".
- [ ] `git tag v0.1-phase1 && git push --tags`.
- [ ] Claude has reviewed the tagged code.

---

# Part H — Phase 2: KV cache, sampling, streaming

**Phase goal:** make generation fast for one user, add real sampling, and stream text safely, so you can chat with your engine in the terminal.

**Why this phase matters:** the KV cache turns O(n²) generation into O(n). Sampling makes the output good. Safe streaming makes it usable. These are the basics of every LLM product.

**Files:** `engine/model.py` (cache support), `engine/generate.py`, `engine/sampling.py`, `engine/detokenize.py`, `engine/chat_format.py`, `engine/cli.py`, `bench/decode_speed.py`, and tests.

**Suggested schedule (about 1 week):** day 1: 2.1–2.2 · day 2: 2.2 tests · day 3: 2.3–2.4 · day 4: 2.5 · day 5: 2.6–2.7 · day 6: 2.8 · day 7: 2.9 and buffer.

---

## Step 2.1 — Measure the naive baseline and profile it

**Goal:** know exactly how slow Phase 1 is, and why, before you fix it.

**Learn first:**

- [Horace He: Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html), at least the "overhead" section (30 minutes). It explains why Python can be the bottleneck.
- [PyTorch profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html).

**The idea, step by step:**

1. Time every step of `greedy_generate` for 200 new tokens. Plot time per step vs. step number. It should grow roughly linearly, because each step reprocesses the whole prefix.
2. Profile 5 generation steps:

```python
from torch.profiler import profile, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
    greedy_generate(model, prompt_ids, max_new_tokens=5, stop_ids=set())
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=15))
# (newer PyTorch may call this column device_time_total)
prof.export_chrome_trace("bench/results/trace_naive.json")  # open it at https://ui.perfetto.dev
```

3. Count GPU kernels per step. In the trace JSON, GPU kernels have `"cat": "kernel"`:

```python
import json
trace = json.load(open("bench/results/trace_naive.json"))
n_kernels = sum(1 for e in trace["traceEvents"] if e.get("cat") == "kernel")
print(n_kernels / 5, "kernels per step")
```

4. Open the trace in Perfetto. Look for gaps where the GPU sits idle while the CPU prepares the next kernel. Those gaps are launch overhead.

**Done when:**

- [ ] `bench/decode_speed.py` prints time per step for 200 steps and saves a plot.
- [ ] DEVLOG has: tokens/s, kernels per step, and one sentence on what the trace shows.

**Check yourself:**

<details><summary>If each kernel launch costs about 10 µs of CPU time and a step launches 1,000 kernels, what is the best possible tokens/s, even with an infinitely fast GPU?</summary>

1,000 × 10 µs = 10 ms per step, so at most 1 / 0.010 s = 100 tokens/s. That is below your 273 tokens/s memory limit. This is why fusing kernels and CUDA graphs (Phase 4) matter.
</details>

---

## Step 2.2 — KV cache: prefill and decode for one sequence

**Goal:** process the prompt once ("prefill"), then compute only one new token per step ("decode"), reading old keys and values from a cache.

**Why it matters:** this is the single biggest speedup in LLM inference, and the base of everything in Phase 3.

**Learn first:**

- [Raschka: Understanding and Coding the KV Cache in LLMs from Scratch](https://sebastianraschka.com/blog/2025/coding-the-kv-cache-in-llms.html) (30 minutes).
- [kipply: Transformer Inference Arithmetic](https://kipp.ly/blog/transformer-inference-arithmetic/), the KV cache section.

**The idea, step by step:**

1. In attention, token i needs k and v of tokens 0..i. Those never change once computed: token 3's key is the same whether you are generating token 10 or token 100.
2. So store them. For each layer, keep `k_cache` and `v_cache` of shape `[max_len, n_kv, head_dim]` = `[max_len, 8, 128]`.
3. **Prefill:** run all T prompt tokens at once (as in Phase 1). After k_norm and RoPE, write k into `k_cache[0:T]` and v into `v_cache[0:T]`. Compute logits only for the last position (the first new token).
4. **Decode:** feed only the newest token, at position p. Compute its q, k, v. Write k and v at index p. Attention: q (one token) against `k_cache[0:p+1]` and `v_cache[0:p+1]`.
5. **Store k after RoPE** (rotated). Then cached keys never need rotating again. Since QK-norm comes before RoPE, the cached k is normed and rotated.
6. **One rule for the mask covers both cases:** a query at absolute position i may see key j if and only if j ≤ i. In prefill this is the usual causal mask. In decode all cached keys are in the past, so nothing is masked. Writing the mask this way also lets you prefill in chunks later.
7. Memory for one sequence with max_len = 4,096 in bf16: 4,096 × 114,688 bytes = 448 MiB.

**Worked example (work saved):** for a 20-token prompt and 50 new tokens, the naive loop processes 2,225 token positions. With the cache it processes 20 + 49 = 69. That is 32× less work.

**Spec:**

- `KVCache` (single sequence): tensors `k[L, max_len, n_kv, d]` and `v` of the same shape, plus `length` (how many positions are filled).
- `Qwen3Model.forward(input_ids [T], positions [T], cache: KVCache | None) -> logits`. With a cache: write the new k and v at `positions`, attend over `cache[0 : positions[-1] + 1]` using the mask rule above, and update `cache.length`.
- Return logits only for positions you need (usually the last one). Full logits only in tests.

**Tests (done when):**

- [ ] For 20 decode steps, cached logits at each step match the logits from a full recompute (Phase 1 path), fp32, `atol=1e-3`.
- [ ] Greedy output with the cache equals greedy output without it, for 100 tokens on 5 prompts (fp32).
- [ ] **Chunked prefill test:** prefilling a 64-token prompt as two chunks of 32 gives the same last-position logits as one chunk of 64. This proves your mask rule is right.
- [ ] Time per decode step stays roughly flat as the sequence grows (plot it next to the 2.1 plot).

**Common bugs:**

- Writing k **before** RoPE into the cache.
- Off-by-one: attending over `[0:p]` instead of `[0:p+1]` (the token must see itself).
- Using position 0 for every decode token.
- Still computing logits for all prompt positions (wastes 1.24 GB for a 2,048-token prompt).

**Check yourself:**

<details><summary>Why is decode memory-bound but prefill much less so?</summary>

Decode processes 1 token per sequence, so each weight byte read is used for only about 1 FLOP (arithmetic intensity ≈ batch size). Prefill processes T tokens at once, so each weight byte is used T times. For T = 512, that is far above your ridge point of 105, so prefill is compute-bound.
</details>

**DEVLOG + commit:** `step 2.2: KV cache (prefill + decode), matches recompute`.

---

## Step 2.3 — Sampling: temperature, top-k, top-p, seeds

**Goal:** turn logits into a token the way real chat models do, with controllable randomness.

**Learn first:**

- [Hugging Face: How to generate text](https://huggingface.co/blog/how-to-generate) (20 minutes).
- [The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751) (top-p), sections 1 and 3.

**The idea, step by step** (example logits for 3 tokens: [2.0, 1.0, 0.1]):

1. **Temperature T:** divide the logits by T, then softmax.

    | T | Scaled logits | e^x | Sum | Probabilities |
    | --- | --- | --- | --- | --- |
    | 1.0 | [2.0, 1.0, 0.1] | [7.389, 2.718, 1.105] | 11.213 | [0.659, 0.242, 0.099] |
    | 0.5 | [4.0, 2.0, 0.2] | [54.598, 7.389, 1.221] | 63.209 | [0.864, 0.117, 0.019] |
    | 2.0 | [1.0, 0.5, 0.05] | [2.718, 1.649, 1.051] | 5.418 | [0.502, 0.304, 0.194] |

    Low T makes the distribution sharper (more confident); high T makes it flatter (more random). T → 0 is greedy: handle T = 0 as argmax explicitly, to avoid dividing by zero.

2. **Top-k:** keep only the k highest logits and set the rest to −∞. With k = 2 at T = 1: keep [2.0, 1.0]; e² = 7.389 and e¹ = 2.718, sum 10.107; probabilities [0.731, 0.269].
3. **Top-p (nucleus):** sort the probabilities from high to low and keep the smallest set whose total reaches p, **including** the token that crosses p. With p = 0.8:
    - token 0: 0.659, running total 0.659 (below 0.8, keep going);
    - token 1: 0.242, running total 0.901 (reached 0.8, keep it and stop);
    - keep tokens 0 and 1, renormalize: [0.731, 0.269].
    - Vectorized rule: `cumsum - sorted_probs > p` marks the tokens to drop. Here cumsum − p_i = [0, 0.659, 0.901]; only 0.901 > 0.8, so only token 2 is dropped. ✓
4. **Order:** logits (fp32) → ÷ T → top-k mask → top-p mask → softmax → `torch.multinomial(probs, 1, generator=g)`.
5. **Seeds:** use `g = torch.Generator(device="cuda").manual_seed(seed)` so that the same seed gives the same output.
6. **Qwen3's recommended settings** ([model card](https://huggingface.co/Qwen/Qwen3-0.6B)): thinking mode: T = 0.6, top_p = 0.95, top_k = 20, min_p = 0. Non-thinking mode: T = 0.7, top_p = 0.8, top_k = 20, min_p = 0.
7. Optional: **min-p** keeps tokens whose probability is at least min_p × (the highest probability).

**Spec:** `SamplingParams` dataclass (temperature, top_k, top_p, min_p, seed). `sample(logits [vocab] or [B, vocab], params, generator) -> token ids`. top_k = 0 or None means off; top_p = 1.0 means off.

**Tests (done when):**

- [ ] top_k = 1 always returns the argmax; T = 0 returns the argmax.
- [ ] The worked examples: temperature table, top-k = 2 and top-p = 0.8 give the numbers above (check the probabilities before the multinomial).
- [ ] **Frequency test:** sample 100,000 times from logits [2.0, 1.0, 0.1] at T = 1. The counts are within ±0.01 of [0.659, 0.242, 0.099]. (The standard error for 0.659 is √(0.659 × 0.341 / 100,000) = 0.0015, so ±0.01 is a safe margin.)
- [ ] Same seed → same tokens; different seed → (almost always) different tokens.

**Common bugs:** applying temperature after softmax; top-p dropping the crossing token; sampling in bf16 (do it in fp32); forgetting to renormalize after masking (`multinomial` handles unnormalized weights, but your tests on probabilities need normalized values).

**DEVLOG + commit:** `step 2.3: sampling (temperature, top-k, top-p, seed) + tests`.

---

## Step 2.4 — The generation loop: parameters, stop conditions, finish reason

**Goal:** one clean `generate()` that uses the cache and the sampler, stops correctly, and says why it stopped.

**The idea, step by step:**

1. Prefill the prompt → logits for the last position → sample the first token.
2. Loop: decode the last token → sample the next one.
3. Stop when one of these happens:
    - the token is in the stop set (151645 `<|im_end|>`, 151643 `<|endoftext|>`) → finish reason `"stop"`;
    - `max_tokens` new tokens were made → `"length"`;
    - optional: a stop string appears in the decoded text.
4. `ignore_eos=True` (for benchmarks only) keeps going until `max_tokens`, so every run has the same length.

**Spec:** `generate(model, prompt_ids, params: SamplingParams, max_tokens, stop_ids, ignore_eos=False) -> (new_ids, finish_reason)`, and a streaming version that yields one token id at a time.

**Tests (done when):**

- [ ] With T = 0, `generate` equals the Phase 1 greedy output.
- [ ] Stops at an end token with reason `"stop"`; stops at `max_tokens` with reason `"length"`.
- [ ] `ignore_eos=True` always returns exactly `max_tokens` tokens.

**DEVLOG + commit:** `step 2.4: generate() with stop conditions and finish reason`.

---

## Step 2.5 — Streaming detokenizer (safe UTF-8)

**Goal:** turn new tokens into text one by one, without ever printing half a character.

**Why it matters:** Qwen uses **byte-level BPE**. One token can hold *part* of a character's UTF-8 bytes. If you decode tokens one at a time, Hindi, Chinese or emoji can come out as "�".

**Learn first:**

- [Karpathy: Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE), the UTF-8 and byte-level parts (about 40 minutes).
- [Python Unicode HOWTO](https://docs.python.org/3/howto/unicode.html), the "UTF-8" part.

**The idea, step by step:**

1. "नमस्ते" is 6 code points but **18 bytes** in UTF-8: each Devanagari code point here takes 3 bytes. For example "न" is `E0 A4 A8`. An emoji like "🙂" takes 4 bytes: `F0 9F 99 82`.
2. If a token ends after `E0 A4` (the first 2 of 3 bytes), decoding gives "�" (U+FFFD, the replacement character), because the character isn't complete yet.
3. **The fix:** decode a small window of recent tokens and only emit text once it is complete. Keep two indexes into the token list: `prefix_offset` and `read_offset`.
    1. `prefix_text = decode(ids[prefix_offset:read_offset])`
    2. `new_text = decode(ids[prefix_offset:])`
    3. If `new_text` is longer than `prefix_text` **and** doesn't end with "�": emit `new_text[len(prefix_text):]`, then set `prefix_offset = read_offset` and `read_offset = len(ids)`.
    4. Otherwise emit nothing yet; wait for the next token.
4. Why a window and not single tokens? Besides the byte problem, decoding a token alone can drop a leading space that the tokenizer merges with the previous text.

**Spec:** `class StreamDetokenizer` with `push(token_id) -> str` (new text, may be empty) and `flush() -> str` (anything left at the end). Use the `tokenizers` library (`Tokenizer.from_file(".../tokenizer.json")`), not transformers.

**Tests (done when):**

- [ ] For prompts in English, Hindi ("नमस्ते, आप कैसे हैं?"), emoji ("🙂🚀") and Chinese: joining all emitted pieces equals `tokenizer.decode(all_ids)` exactly.
- [ ] No emitted piece ever contains "�".
- [ ] Afterwards (reference only), compare with `tokenizers.decoders.DecodeStream`. Its `step()` returns `None` while a partial sequence can't be decoded yet ([docs](https://huggingface.co/docs/tokenizers/api/decoders)).

**DEVLOG + commit:** `step 2.5: streaming detokenizer, safe for Hindi and emoji`.

---

## Step 2.6 — Chat template without transformers

**Goal:** turn a list of chat messages into the exact prompt string Qwen3 expects, using `jinja2`, so the engine doesn't need transformers.

**The idea, step by step:**

1. The template is a Jinja program stored in `tokenizer_config.json` under `"chat_template"`.
2. Render it with `jinja2` using `trim_blocks=True`, `lstrip_blocks=True` and the `jinja2.ext.loopcontrols` extension. Pass `messages`, `add_generation_prompt=True` and `enable_thinking=True/False`. Templates sometimes call a `raise_exception(msg)` helper, so define one and add it to the environment's globals.
3. Print the result once and read it: `<|im_start|>user ... <|im_end|>`, then `<|im_start|>assistant`. With `enable_thinking=False` the template adds an empty think block, so the model answers directly.
4. Thinking mode: the model writes `<think> ... </think>` before the answer. Split the text at `</think>` to show or hide the thinking.
5. Add `jinja2` to `dependencies` in `pyproject.toml`.

**Tests (done when):**

- [ ] For 4 message lists (one turn, multi-turn, with a system message, thinking on and off), your rendered string equals `tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=..., tokenize=False)` exactly. Hugging Face is the answer key in the test only.

**Common bugs:** missing `trim_blocks`/`lstrip_blocks` (extra newlines and spaces); a wrong `enable_thinking` default (in Qwen3 it is True).

**DEVLOG + commit:** `step 2.6: chat template rendering with jinja2, matches HF`.

---

## Step 2.7 — Interactive chat CLI

**Goal:** `python -m engine.cli` opens a chat in your terminal that streams answers token by token.

**Spec:**

- Keeps the multi-turn history and re-renders the chat template each turn.
- Streams with `print(piece, end="", flush=True)`.
- Commands: `/reset` (clear history), `/think on|off`, `/temp 0.7`, `/quit`.
- After each answer prints: tokens generated, time to first token, tokens/s.

**Done when:**

- [ ] You can hold a 5-turn conversation in English and one in Hindi.
- [ ] Record a short GIF or video of it for your README (a nice portfolio piece).

**DEVLOG + commit:** `step 2.7: interactive streaming chat CLI`.

---

## Step 2.8 — Phase 2 benchmarks: TTFT and TPOT

**Goal:** measure what users feel, and compare with Phase 1 and with Hugging Face.

**Learn first:** the definitions of TTFT, TPOT and throughput in [Gordić's vLLM anatomy post](https://vllm.ai/blog/anatomy-of-vllm) (benchmarks section).

**The idea, step by step:**

1. **TTFT (time to first token):** from "request starts" to "first new token is ready". It is mostly the prefill time.
2. **TPOT (time per output token):** the average time between tokens after the first. TPOT = (end-to-end time − TTFT) / (output tokens − 1). Worked example: end-to-end 5.2 s, TTFT 0.2 s, 251 output tokens: (5.2 − 0.2) / 250 = 5.0 / 250 = 0.020 s = **20 ms**, which is 50 tokens/s for this user.
3. Prompt lengths 128, 512 and 2,048; 256 output tokens with `ignore_eos=True`; bf16; T = 0.
4. Compare 3 systems: Phase 1 naive, Phase 2 cached, and Hugging Face `generate` (bf16, `do_sample=False`, `max_new_tokens=256`, `min_new_tokens=256`).
5. Profile one decode step again and count kernels (as in 2.1).

**Done when:**

- [ ] A results table (median of 3 runs) for TTFT and TPOT at each prompt length, for all 3 systems, saved to `bench/results/phase2.json` and the README.
- [ ] A short explanation of why TTFT grows with prompt length and TPOT stays almost flat.

**Check yourself:**

<details><summary>Your TPOT is, say, 25 ms, but the memory limit says 3.67 ms. Where do the other ~21 ms go?</summary>

Mostly CPU overhead: Python and the many small kernel launches per step (you counted them). The GPU waits between kernels. Phase 4 attacks this with fused kernels and CUDA graphs.
</details>

---

## Step 2.9 — Phase 2 wrap-up

**Phase 2 exit checklist:**

- [ ] All tests pass (`pytest -m "not slow"`, then `pytest`).
- [ ] README: Phase 2 done, the TTFT/TPOT table, the CLI GIF.
- [ ] DEVLOG entries for 2.1–2.8, each with an "explain it back".
- [ ] `git tag v0.2-phase2 && git push --tags`.
- [ ] Claude has reviewed the tagged code.

---

# Part I — Phase 3: Paged KV cache and continuous batching

**Phase goal:** serve many requests at once. Requests join and leave the batch at every step, and KV memory is handed out in 16-token blocks only as needed.

**Why this phase matters:** this is what turns "a model" into "an inference engine". It is the core idea of vLLM, and the main reason throughput can grow 10× or more. It is also the part most interviewers ask about.

**Files:** `engine/sequence.py`, `engine/block_manager.py`, `engine/scheduler.py`, `engine/engine.py`, changes in `engine/model.py` and `engine/layers.py`, `bench/throughput.py`, and tests.

**Suggested schedule (about 2 weeks):**

| Days | Steps |
| --- | --- |
| 1–2 | 3.1 (learn + design note) |
| 3–4 | 3.2 (packed batched forward) |
| 5 | 3.3 (block allocator, pure Python) |
| 6–7 | 3.4–3.5 (KV pool, write and read paths) |
| 8–9 | 3.6–3.7 (sequence state, scheduler) |
| 10 | 3.8 (engine API) |
| 11–12 | 3.9 (correctness at scale) |
| 13–14 | 3.10 (benchmarks, wrap-up) |

---

## Step 3.1 — Learn, then write a one-page design note

**Goal:** understand the design before you code, and get it reviewed.

**Learn first:**

| Resource | Time | Focus on |
| --- | --- | --- |
| [Anyscale: How continuous batching enables 23x throughput](https://www.anyscale.com/blog/continuous-batching-llm-inference) | 30 min | Static vs. continuous batching, with pictures |
| [vLLM / PagedAttention paper](https://arxiv.org/abs/2309.06180) | 2 h | Sections 1–4: fragmentation, blocks, block tables, scheduling, preemption |
| [Gordić: Inside vLLM](https://vllm.ai/blog/anatomy-of-vllm) | 1.5 h | Engine core, scheduler, paged attention, the step loop |
| [Orca paper](https://www.usenix.org/conference/osdi22/presentation/yu) | optional | Where "iteration-level scheduling" comes from |
| Your OS notes on paging | 20 min | Pages, page tables, internal fragmentation |

**The idea, step by step:**

1. **Static batching:** pick N requests, run them together until **all** are done, then pick the next N. Short requests wait for the longest one. Worked example: 4 requests that need 10, 200, 30 and 50 tokens. The batch runs 200 steps × 4 slots = 800 slot-steps, but only 10 + 200 + 30 + 50 = 290 are useful. Utilization = 290 / 800 = **36%**.
2. **Continuous batching:** decide the batch **at every step**. When a request finishes, a waiting one takes its place at the next step. Utilization goes close to 100%.
3. **The memory problem:** a request's final length is unknown. Reserving the maximum (4,096 tokens = 448 MiB) per request wastes most of it (E3 showed 14 GiB vs. 3.4 GiB).
4. **Paging:** split KV memory into **blocks** of 16 tokens. A request gets blocks one by one as it grows. A **block table** maps the request's logical block numbers (0, 1, 2, …) to physical blocks anywhere in the pool. This is exactly an OS page table. Waste is at most 15 token slots per request (internal fragmentation).

**Write `docs/phase3_design.md` (one page):**

1. Data structures: Sequence, BlockAllocator, block table, KV pool layout.
2. The step loop in pseudocode.
3. Invariants that must always hold:
    - every block is either free or owned by exactly one running sequence;
    - a running sequence with n tokens owns ceil(n / 16) blocks;
    - when all requests are finished, all blocks are free.
4. The scheduling policy and limits (`max_num_seqs`, `max_num_batched_tokens`).
5. What happens when memory runs out (preemption).

**Done when:** [ ] Claude has reviewed the design note, and you have fixed it.

**Check yourself:**

<details><summary>With 16-token blocks, how many blocks does a 37-token sequence need, and how many slots are wasted?</summary>

ceil(37 / 16) = 3 blocks = 48 slots, so 48 − 37 = 11 slots are wasted. A 48-token sequence needs 3 blocks with no waste; a 49-token sequence needs 4.
</details>

---

## Step 3.2 — Packed ("varlen") batched forward, no paging yet

**Goal:** run several sequences of different lengths in one forward pass, with no padding.

**The idea, step by step:**

1. Concatenate all tokens of all sequences into one tensor `input_ids [N]`. Example with lengths [3, 5, 2]: N = 10.
2. `positions [N]` holds each token's position inside its own sequence: `[0, 1, 2,  0, 1, 2, 3, 4,  0, 1]`.
3. `cu_seqlens` ("cumulative sequence lengths") marks the borders: `[0, 3, 8, 10]`. Sequence i is the slice `cu_seqlens[i] : cu_seqlens[i+1]`. Example: token index 6 lies between 3 and 8, so it belongs to sequence 1, at local position 6 − 3 = 3.
4. **All linear layers, norms and the MLP work on `[N, d]` unchanged.** They treat every token on its own (that was check question 3 in step 1.0). This is why you chose no batch dimension in Phase 1.
5. RoPE picks cos and sin rows by `positions`, so it is also unchanged.
6. **Only attention needs the borders.** For now, loop over the sequences: slice q, k, v with `cu_seqlens` and run causal attention per sequence. (A Python loop is fine here: you fix speed in Phase 4.)

**Spec:** `Qwen3Model.forward(input_ids [N], positions [N], cu_seqlens [B+1], ...)` returns logits only at each sequence's last token: `[B, vocab]`.

**Tests (done when):**

- [ ] For 3+ prompts of different lengths, the batched last-token logits equal each prompt run alone (fp32, `atol=1e-3`).
- [ ] The tiny model passes the same test.
- [ ] A batch with one sequence of length 1 works.

**DEVLOG + commit:** `step 3.2: packed varlen forward, matches single-sequence runs`.

---

## Step 3.3 — The block allocator and block tables (pure Python)

**Goal:** a small, well-tested allocator that hands out and takes back block ids.

**The idea, step by step:**

1. Blocks are just integers 0..num_blocks−1. The allocator keeps a free list (`collections.deque`).
2. `allocate()` pops a free block id; `free(block_id)` pushes it back. Keep a reference count per block (always 1 for now; used by prefix caching later).
3. Each sequence has a block table: a Python list of block ids.
4. **Slot mapping:** token position p lives in logical block p // 16, at offset p % 16. Its physical slot is `table[p // 16] × 16 + p % 16`.
    - Worked example: table = [7, 2, 9] and p = 37. Logical block 37 // 16 = 2 → physical block 9. Offset 37 % 16 = 5. Slot = 9 × 16 + 5 = **149**.
5. **When to allocate:** before writing the token at position p, if p % 16 == 0 (the current blocks are full), allocate one more block.

**Spec:** `BlockAllocator(num_blocks)` with `allocate() -> int`, `free(block_id)`, `num_free`. Helper `slot_for(table, pos, block_size=16) -> int`. No GPU code here.

**Tests (done when):**

- [ ] Allocate all blocks, then free them all: `num_free == num_blocks`.
- [ ] Allocating from an empty pool raises a clear error.
- [ ] The worked example: `slot_for([7, 2, 9], 37) == 149`.
- [ ] **Random test:** 10,000 random allocate/free actions keep the invariants: no block is owned twice, and free + owned == total.

**DEVLOG + commit:** `step 3.3: block allocator + slot mapping (pure Python)`.

---

## Step 3.4 — The KV pool on the GPU and the write path

**Goal:** one big preallocated pool of KV blocks on the GPU, and writing each new token's k and v into its slot.

**The idea, step by step:**

1. **Layout:** per layer, `k_cache[num_blocks, 16, 8, 128]` and `v_cache` of the same shape, in bf16. (Or one tensor of shape `[2, L, num_blocks, 16, 8, 128]`.)
2. **Bytes per block** (all layers, K and V): 2 × 28 × 16 × 8 × 128 × 2 = 1,835,008 bytes = **1.75 MiB**.
3. **Sizing at start-up:**
    1. Load the weights.
    2. `free, total = torch.cuda.mem_get_info()`.
    3. Keep some memory for activations and logits, for example 1 GiB.
    4. `num_blocks = (free − reserve) // bytes_per_block`.
    5. Worked example: 6.0 GiB free − 1.0 GiB reserve = 5.0 GiB = 5,368,709,120 bytes; 5,368,709,120 // 1,835,008 = **2,925 blocks** = 46,800 token slots. Each layer's K pool is then 2,925 × 16 × 8 × 128 × 2 bytes = 95.8 MB.
4. **Write path:** every step, build `slot_mapping [N]` (one slot per token in the batch) on the CPU, copy it to the GPU once, then write all tokens at once:
    - `k_cache.view(-1, 8, 128)[slot_mapping] = k` (or `index_copy_`), and the same for v.

**Tests (done when):**

- [ ] After writing a sequence's k through `slot_mapping`, gathering it back through its block table gives exactly the same k.
- [ ] Two sequences with interleaved blocks don't overwrite each other.
- [ ] The pool size printed at start-up matches your calculation.

**Common bugs:** `slot_mapping` built per token with `.item()` calls (slow; build it in Python lists, then one tensor); int32 vs int64 index dtypes; forgetting that `view` needs the pool to be contiguous.

**DEVLOG + commit:** `step 3.4: GPU KV pool + slot-mapped writes`.

---

## Step 3.5 — The read path: reference paged attention

**Goal:** attention that reads keys and values from scattered blocks. Write a slow but obviously correct version first; Phase 4 makes it fast.

**The idea, step by step:**

1. **Decode** (one query per sequence): for each sequence b with context length c_b:
    1. gather its blocks: `k_cache[block_table_b]` gives `[n_blocks, 16, 8, 128]`;
    2. reshape to `[n_blocks × 16, 8, 128]` and keep the first c_b rows;
    3. run attention of its single query against those keys and values (no mask needed: they are all in the past).
2. **Prefill** (the prompt's first pass): the prompt's keys and values were just computed, so use them directly (causal attention per sequence, as in 3.2), and also write them into the pool for later steps.
3. **Shuffled blocks are the best test.** If you give blocks in order 0, 1, 2, …, an indexing bug can hide. Give each sequence random, scattered block ids.

**Tests (done when):**

- [ ] Paged decode attention equals plain contiguous attention, with **shuffled** block ids, for context lengths 1, 15, 16, 17, 100 and 1,000 (fp32, `atol=1e-5`).
- [ ] A batch of 4 sequences with different lengths gives the same output as each sequence alone.

**DEVLOG + commit:** `step 3.5: reference paged attention, passes shuffled-block tests`.

---

## Step 3.6 — The Sequence (request state)

**Goal:** one object that holds everything about a request.

**Spec:** `@dataclass class Sequence` with:

- `seq_id`, `prompt_ids`, `output_ids`, `sampling_params`, `max_tokens`, `ignore_eos`;
- `status`: WAITING, RUNNING or FINISHED (plus `finish_reason`: "stop", "length" or "abort");
- `block_table: list[int]`;
- timing: `arrival_time`, `first_token_time`, `finish_time` (for TTFT and TPOT later);
- helpers: `num_tokens` (prompt + output), `last_token`, `is_finished`.

**Tests:** creating, appending tokens and finishing update the counts and status correctly.

**DEVLOG + commit:** `step 3.6: Sequence state`.

---

## Step 3.7 — The scheduler

**Goal:** at every step, decide which sequences run, make sure they have memory, and handle running out of memory.

**Learn first:** the scheduler sections of the [vLLM paper](https://arxiv.org/abs/2309.06180) (4.5) and of [Gordić's post](https://vllm.ai/blog/anatomy-of-vllm).

**The idea, step by step (a simple, proven policy; nano-vllm uses a similar one):**

1. **Limits:** `max_num_seqs` (for example 64 sequences per step) and `max_num_batched_tokens` (for example 4,096 prompt tokens per prefill step).
2. **If there are waiting requests**, try a **prefill step**: take waiting requests in arrival order (FIFO) while
    - the number of running + new sequences ≤ `max_num_seqs`,
    - the total prompt tokens this step ≤ `max_num_batched_tokens`,
    - there are enough free blocks for the whole prompt: ceil(prompt_len / 16).

    Allocate their blocks and mark them RUNNING. If at least one was admitted, this step is a prefill step.
3. **Otherwise, a decode step** for all RUNNING sequences: each one adds one token. If a sequence's next position starts a new block, allocate one.
4. **Out of blocks during decode? Preempt.** Take the most recently admitted running sequence, free all its blocks, and put it back at the **front** of the waiting queue. Its "prompt" is now its prompt plus the tokens it already made, which will be recomputed later ("recompute" preemption).
5. After the step, finished sequences free their blocks.

**Worked example** (a tiny pool of 8 blocks, 16 tokens each):

| Event | Free blocks |
| --- | --- |
| Start | 8 |
| Prefill step: admit A (40-token prompt → ceil(40/16) = 3 blocks) | 5 |
| Same step: admit B (20-token prompt → 2 blocks) | 3 |
| C (50-token prompt → ceil(50/16) = 4 blocks) doesn't fit (needs 4, only 3 free): it waits | 3 |
| Decode steps. A's next token is at position 48 = 3 × 16, so it needs a 4th block | 2 |
| B finishes (it only wanted 10 tokens; 20 + 10 = 30 tokens fit in its 2 blocks) and frees 2 blocks | 4 |
| Next step: prefill C with 4 blocks | 0 |
| Later, A reaches position 64 and needs a 5th block, but none are free → preempt C (the newest): free its 4 blocks, put C at the front of the waiting queue; A takes one | 3 |

**Spec:** `Scheduler(config, allocator)` with `add(seq)`, `schedule() -> ScheduledBatch` (which sequences, prefill or decode, their tokens, positions, slot_mapping, block tables, context lengths), and `postprocess(batch, new_token_ids)`.

**Tests with a fake model (no GPU, fast):** a `FakeModel` that returns a fixed next token lets you test the scheduler alone.

- [ ] FIFO: requests start in arrival order.
- [ ] `max_num_seqs` and `max_num_batched_tokens` are never exceeded.
- [ ] With a tiny pool (8 blocks), preemption happens, and **all** requests still finish with the right number of tokens.
- [ ] After everything finishes, `num_free == num_blocks` (no leaks).
- [ ] The worked example above happens exactly as in the table.

**Check yourself:**

<details><summary>Why preempt the newest request and not the oldest?</summary>

The newest has done the least work, so recomputing it wastes the least. It is also fairer: older requests keep their place and finish sooner.
</details>

**DEVLOG + commit:** `step 3.7: scheduler (FIFO prefill, decode, recompute preemption)`.

---

## Step 3.8 — The engine API and batched sampling

**Goal:** a clean `LLMEngine` that ties everything together.

**Spec:**

- `LLMEngine(model_path, max_num_seqs, max_num_batched_tokens, gpu_reserve_gib)`.
- `add_request(prompt_ids or text, SamplingParams, max_tokens, ignore_eos) -> seq_id`.
- `step() -> list[(seq_id, new_token_id, finished, finish_reason)]`: one scheduler decision, one model forward, one sampling call, then postprocessing.
- `generate(list of prompts, params) -> list of outputs`: offline mode, runs `step()` until everything finishes.
- **Batched sampling:** different requests can have different temperature, top-k and top-p. Vectorize: a temperature column `[B, 1]`; sort once per row for top-p; one `multinomial` call for the whole batch.

**Tests (done when):**

- [ ] `generate` on 8 prompts with T = 0 equals the Phase 2 single-request output for each prompt (fp32).
- [ ] Mixed sampling parameters in one batch work (for example one greedy request and one with T = 1.0).

**DEVLOG + commit:** `step 3.8: LLMEngine (add_request, step, generate) + batched sampling`.

---

## Step 3.9 — Correctness at scale

**Goal:** prove the engine stays correct with many requests, mixed lengths, preemption and memory pressure.

**The idea:** batched runs use different matrix shapes than single runs, so the floating-point sums happen in a different order. Tiny differences are normal. In bf16 they can flip a near-tie and change greedy text later on. So test logits first, then text.

**Tests (done when):**

- [ ] **Teacher-forced logits:** feed the same token sequences through the batched engine and through the Phase 2 single-sequence path. Logits match at every step (fp32, `atol=1e-3`).
- [ ] **64 requests, end to end** (bf16, greedy): prompt lengths random in 16–1,024, max_tokens random in 16–512. At least 95% of outputs are identical to single-request runs. For each different one, print the first differing position and show that the top-2 logits there were nearly tied (gap below about 0.1).
- [ ] **Under memory pressure:** the same 64 requests with a pool of only 64 blocks. Preemption happens, and all requests still finish with the right lengths.
- [ ] **No leaks:** after each test, `num_free == num_blocks`.

**DEVLOG + commit:** `step 3.9: correctness at scale (64 mixed requests, preemption, no leaks)`.

---

## Step 3.10 — Phase 3 benchmarks and wrap-up

**Goal:** show the gain with numbers, and compare them with your predictions from E4.

**Benchmarks:**

1. **Throughput vs. batch size:** a fixed workload (for example 256 requests, prompt 500, output 256, `ignore_eos`). Run with `max_num_seqs` = 1, 2, 4, 8, 16, 32 and 64. Plot output tokens/s vs. `max_num_seqs`, next to the E4 upper bounds (260, 915, 2,465, 3,436 and 4,278 tokens/s for B = 1, 4, 16, 32 and 64).
2. **Static vs. continuous batching:** a workload with very different output lengths (uniform in 16–512). For static batching, run groups of N requests until the whole group is done. Report the throughput ratio. Bigger length spread should give a bigger gain.
3. **The nano-vllm-style yardstick:** 256 requests, input and output lengths random in 100–1,024, `ignore_eos`. Report total output tokens/s. (Phase 4 will improve this a lot.)

**Optional stretch — prefix caching:**

- Give each **full** block a hash: hash(previous block's hash, the 16 token ids in this block).
- Keep a map from hash to block id. A new request whose first blocks match reuses them (reference count + 1) and skips their prefill.
- Free a block only when its reference count reaches 0. Keep freed cached blocks around in LRU order until memory is needed.
- Measure TTFT for 32 requests that share a 512-token system prompt, with and without prefix caching.
- Learn from: the [SGLang paper](https://arxiv.org/abs/2312.07104) (RadixAttention) and the prefix caching section of [Gordić's post](https://vllm.ai/blog/anatomy-of-vllm).

**Phase 3 exit checklist:**

- [ ] All tests pass, including the 64-request and pressure tests.
- [ ] README: throughput-vs-batch plot, static-vs-continuous table, yardstick number.
- [ ] DEVLOG entries for 3.1–3.10, with "explain it back" for paging and for continuous batching.
- [ ] `git tag v0.3-phase3 && git push --tags`.
- [ ] Claude has reviewed the tagged code.

---

# Part J — Phase 4: Speed: profiling, Triton kernels, CUDA graphs, quantization

**Phase goal:** make the engine fast. Find where the time goes, then remove it with fused GPU kernels, CUDA graphs and smaller weights.

**Why this phase matters:** this is "ML systems engineering", the skill that separates an AI engineer who *uses* LLMs from one who can make them cheap and fast. Every speedup here comes with a number and a reason.

**The golden rule of this phase:** **profile → change one thing → measure → keep or revert.** Never optimize something you haven't measured.

**Files:** `engine/kernels/` (one file per kernel), `engine/cuda_graphs.py`, `engine/quant.py`, `bench/roofline.py`, `bench/perplexity.py`, and tests for every kernel.

**Suggested schedule (2–3 weeks):** 4.1 (2 days) · 4.2 (2 days) · 4.3–4.4 (2 days) · 4.5 (3–4 days) · 4.6 (1 day) · 4.7 (2 days) · 4.8–4.9 (3–4 days) · 4.10 (1–2 days).

---

## Step 4.1 — Profile and draw your first roofline

**Goal:** know exactly where every millisecond goes, before you change anything.

**Learn first:**

| Resource | Time | Focus on |
| --- | --- | --- |
| [Horace He: Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html) | 1 h (whole article) | Compute vs. memory vs. overhead; operator fusion |
| [How to Scale Your Model: All About Rooflines](https://jax-ml.github.io/scaling-book/roofline/) | 1 h | Arithmetic intensity, the roofline plot |
| [Modal GPU Glossary](https://modal.com/gpu-glossary) | as needed | SM, warp, shared memory, registers, DRAM, L2 |

**The idea, step by step:**

1. **Profile 3 cases** with `torch.profiler`: one batch-1 decode step, one batch-32 decode step, one 512-token prefill.
2. **Make a table** for each case: category (matmul, attention, norm/RoPE/elementwise, copies, other), share of GPU time, number of kernels, and how much of the step the GPU sits idle (from the Perfetto trace).
3. **Roofline for the big operations.** For each operation, compute FLOPs and bytes with a formula, measure its time, then plot achieved FLOP/s against arithmetic intensity (FLOPs ÷ bytes) on log-log axes, with your two "roofs": the slope at 325 GB/s and the flat ceiling at 34 TFLOPS.
4. **Worked example, `q_proj` in decode:**
    - **Batch 1:** FLOPs = 2 × 1 × 1,024 × 2,048 = 4,194,304. Bytes ≈ the weights, 2,048 × 1,024 × 2 = 4,194,304, plus 6,144 bytes of activations, for 4,200,448 in total. Intensity ≈ **1.0 FLOP per byte**. The fastest possible time is 4,200,448 / 325e9 = **12.9 µs**. Even at that speed it only reaches 325 GFLOP/s, about **1% of the 34 TFLOPS peak**.
    - **Batch 32:** FLOPs = 32× more = 134,217,728. Bytes = 4,390,912 (the weights are read once, plus a bit more activation). Intensity ≈ **30.6 FLOPs per byte**, still below the 105 ridge, so still memory-bound. The fastest time is 13.5 µs, almost the same as batch 1, but now it reaches about 29% of peak. **Batching is almost free.**

**Done when:**

- [ ] `bench/roofline.py` makes the roofline plot with your operations as points.
- [ ] DEVLOG has the 3 tables and 3 sentences: what dominates batch 1, batch 32, and prefill.

**Check yourself:**

<details><summary>In the trace, the GPU is busy only 40% of a batch-1 step. What does that tell you?</summary>

The step is CPU-bound (overhead-bound): the GPU waits for Python to launch the next kernel 60% of the time. Faster kernels won't help much. Fewer launches (fusion) and CUDA graphs (4.7) will.
</details>

---

## Step 4.2 — Triton basics

**Goal:** write and test your first GPU kernels in Triton.

**Learn first (do them, don't just read):**

1. [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/): **01 Vector Addition** and **02 Fused Softmax** (type them out and run them), **03 Matrix Multiplication** (run it and read it carefully), **05 Layer Normalization** (closest to your RMSNorm).
2. [Triton-Puzzles](https://github.com/srush/Triton-Puzzles): the first 6–8 puzzles.
3. Optional: the Triton lectures in [GPU MODE lectures](https://github.com/gpu-mode/lectures).

**The idea, step by step:**

1. A Triton kernel is a Python function decorated with `@triton.jit`. It runs as many **programs** at once (think "one program per block of data").
2. Each program finds its own data: `pid = tl.program_id(0)`, then `offsets = pid * BLOCK + tl.arange(0, BLOCK)`.
3. A **mask** protects the last, partly filled block: `mask = offsets < n`.
4. `tl.load(ptr + offsets, mask=mask)` and `tl.store(...)` move data between GPU memory and fast on-chip storage. Math happens in between.
5. You launch it with a **grid**: `kernel[(triton.cdiv(n, BLOCK),)](...)`.
6. `tl.arange` sizes must be powers of 2. Your sizes (16, 128, 1,024) all are.
7. The first call compiles the kernel (slow, a few seconds). Later calls use the cache in `~/.triton`.

**Exercise:** write a Triton copy kernel for a 1 GiB tensor and measure its bandwidth. Compare with your 325 GB/s from `torch` copy. Try BLOCK = 1,024, 4,096 and 16,384 and see what changes.

**Done when:**

- [ ] Tutorials 01, 02 and 05 run on your GPU.
- [ ] Your copy kernel reaches close to 325 GB/s, with a test that the copy is correct.

**DEVLOG + commit:** `step 4.2: triton basics, copy kernel at X GB/s`.

---

## Step 4.3 — Fused add + RMSNorm kernel

**Goal:** one kernel that does "residual add, then RMSNorm", instead of many small PyTorch kernels.

**Why it matters:** this pattern happens twice per layer (56 times per forward pass). In plain PyTorch, the add is one kernel and RMSNorm is about 6–7 small kernels (cast, square, mean, add ε and rsqrt, multiply, cast back, multiply by the weight). Each one reads and writes the whole tensor and costs a launch.

**The idea, step by step:**

1. The pattern: `h = x + residual`, then `normed = RMSNorm(h)`. You need both: `h` is the next residual, and `normed` goes into attention or the MLP.
2. A fused kernel reads `x` and `residual` **once**, computes in fp32 registers, and writes `h` and `normed` **once**: 4 tensor passes in total, and 1 launch.
3. Use one program per row (per token). The row length is `hidden_size` (1,024, a power of 2), so BLOCK = 1,024 covers a row.

**Spec:** `fused_add_rmsnorm(x, residual, weight, eps) -> (h, normed)`, bf16 in and out, fp32 math inside.

**Tests (done when):**

- [ ] Matches the PyTorch fp32 reference for rows = 1, 7 and 4,096 (`atol=1e-2, rtol=1e-2` on bf16 outputs).
- [ ] Works for hidden size 64 (the tiny model).
- [ ] Benchmark: achieved GB/s = (bytes read + bytes written) ÷ time. How close to 325?
- [ ] The engine uses it, and decode TPOT drops. Measure before and after.

**Common bugs:** computing the mean in bf16; forgetting to write `h`; a mask that is missing when the row isn't a power of 2.

**DEVLOG + commit:** `step 4.3: fused add+RMSNorm kernel (X GB/s, TPOT a → b ms)`.

---

## Step 4.4 — Fused QK-norm + RoPE (+ KV write) kernel

**Goal:** one kernel per step that norms q and k, rotates them, and writes k and v straight into the paged KV pool.

**Why it matters:** this replaces about 20 small kernels per layer and saves several full read/write passes. This fusion is specific to Qwen3 (because of QK-norm). It is a nice "I designed this myself" story.

**The idea, step by step:**

1. One program per (token, head). Load the head's 128 numbers.
2. RMS over the 128 numbers in fp32, multiply by `q_norm` or `k_norm`'s weight.
3. Rotate pairs (j, j + 64) with cos and sin picked at the token's position (from your table).
4. For q: store it. For k: store it **directly** into its pool slot from `slot_mapping` (this fuses step 3.4's write path). Also copy v into its slot.

**Tests (done when):**

- [ ] Matches your reference composition (RMSNorm → RoPE → slot write) for random positions and random, shuffled slot mappings.
- [ ] The full engine still passes the step 3.9 correctness tests.
- [ ] Measure the step time before and after.

**DEVLOG + commit:** `step 4.4: fused QK-norm + RoPE + KV write`.

---

## Step 4.5 — Paged-attention decode kernel (the big one)

**Goal:** a Triton kernel that does decode attention straight from scattered KV blocks, using online softmax and sharing each KV head between its 2 query heads.

**Why it matters:** at large batch, reading KV dominates the step (E4: at B = 64, KV reads are 3.67 GB vs. 1.19 GB of weights). Your step 3.5 version gathers blocks into new tensors first, which reads and writes everything twice. This kernel reads each block once.

**Learn first:**

| Resource | Time | Focus on |
| --- | --- | --- |
| [Zihao Ye: From Online Softmax to FlashAttention](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf) | 1 h | The online softmax recurrence, step by step |
| [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867) | optional | The original trick |
| [FlashAttention](https://arxiv.org/abs/2205.14135), [FlashAttention-2](https://arxiv.org/abs/2307.08691) | 2 h | Tiling, why not materializing the scores matrix saves memory traffic |
| [Flash-Decoding blog](https://crfm.stanford.edu/2023/10/12/flashdecoding.html) | 20 min | Splitting long contexts across more programs |
| [Triton tutorial 06: Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) | 1 h | How a real attention kernel is structured |

**The idea, step by step:**

1. **Online softmax** lets you process keys block by block, without ever holding all the scores. Keep three running values: the max so far `m`, the sum of exponentials so far `l`, and the weighted sum of values so far `acc`. When a new block brings a bigger max, rescale the old `l` and `acc` by e^(old max − new max).
2. **Worked example** (one query, 4 keys in 2 blocks, one number per value):
    - scores = [1, 3 | 2, 5], values = [10, 20 | 30, 40].
    - **Block 1:** m = max(1, 3) = 3. Weights: e^(1−3) = 0.1353 and e^(3−3) = 1. So l = 0.1353 + 1 = 1.1353, and acc = 0.1353 × 10 + 1 × 20 = 1.353 + 20 = 21.3534.
    - **Block 2:** the new max is m' = max(3, 2, 5) = 5. Rescale the old values by e^(3−5) = 0.1353: l = 1.1353 × 0.1353 = 0.1537, and acc = 21.3534 × 0.1353 = 2.8899. Add the new keys: e^(2−5) = 0.0498 and e^(5−5) = 1. So l = 0.1537 + 0.0498 + 1 = 1.2034 (adding the rounded parts gives 1.2035; the tiny gap is only rounding), and acc = 2.8899 + 0.0498 × 30 + 1 × 40 = 2.8899 + 1.4936 + 40 = 44.3835.
    - **Output** = acc / l = 44.3835 / 1.2034 = **36.88**.
    - **Check the direct way:** with the global max 5, the weights are e^(1−5) = 0.0183, e^(3−5) = 0.1353, e^(2−5) = 0.0498 and e^(5−5) = 1; their sum is 1.2034. The weighted values are 0.183 + 2.706 + 1.494 + 40 = 44.383, and 44.383 / 1.2034 = **36.88**. Same answer, without ever holding all the scores at once.
3. **Kernel layout:**
    - Inputs: q `[B, 16, 128]`, `k_cache` and `v_cache` `[num_blocks, 16, 8, 128]`, `block_tables [B, max_blocks]`, `context_lens [B]`, scale.
    - Grid: `(B, 8)`, one program per (sequence, KV head). Each program handles the **2 query heads** that share its KV head, so every K/V block is loaded once and used twice (GQA-aware).
    - Loop over the sequence's blocks: load the block id from the block table → load K `[16, 128]` → scores `[2, 16]` = q `[2, 128]` @ Kᵀ × scale → mask slots at or past `context_len` to −∞ → online softmax update → load V `[16, 128]` → acc `[2, 128]` += p @ V.
    - At the end: output = acc / l, written as `[2, 128]` into the right heads.
4. **Too few programs at batch 1:** the grid is (1, 8) = 8 programs. Your GPU has 3,328 CUDA cores in 26 SMs (128 cores each on this architecture; check with `torch.cuda.get_device_properties(0).multi_processor_count`). With only 8 programs, most SMs sit idle. **Stretch (Flash-Decoding):** split each sequence's blocks into chunks handled by more programs, each writing a partial (m, l, acc), then combine them in a small reduce kernel with the same rescaling rule.

**Tests (done when):**

- [ ] Matches your step 3.5 reference with **shuffled** block tables, for context lengths 1, 15, 16, 17, 255, 256, 257, 1,000 and 4,000 (bf16 output vs. fp32 reference, `atol=1e-2`).
- [ ] A batch with mixed lengths works.
- [ ] **GQA check:** give the two query heads of a KV head different values, and check each gets its own correct output.
- [ ] The full engine passes the step 3.9 tests with the kernel switched on.
- [ ] Benchmark: time vs. context length at batch 1 and 32. Achieved bandwidth = KV bytes read ÷ time.

**Common bugs:** forgetting to rescale `acc` when the max changes; masking with the wrong length (off by one); reading the block table with the wrong stride; loading K for one query head only.

**DEVLOG + commit:** `step 4.5: paged-attention decode kernel (online softmax, GQA-aware)`.

---

## Step 4.6 — Prefill attention

**Goal:** make prefill attention fast without writing a whole FlashAttention yourself (unless you want to).

**The idea:**

1. For prefill, call `F.scaled_dot_product_attention(q, k, v, is_causal=True)` per sequence. PyTorch picks a fused FlashAttention-style kernel when it can. You can check or force the backend with the `torch.nn.attention.sdpa_kernel` context manager.
2. **Stretch:** write a Triton varlen prefill kernel based on tutorial 06 (one launch for all sequences, using `cu_seqlens`).

**Done when:**

- [ ] Prefill results match the reference.
- [ ] TTFT for 512- and 2,048-token prompts measured before and after.

**DEVLOG + commit:** `step 4.6: fused prefill attention`.

---

## Step 4.7 — CUDA graphs for decode

**Goal:** remove most of the CPU launch overhead in decode by recording a step once and replaying it.

**Learn first:**

- [PyTorch blog: Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) (30 minutes).
- [NVIDIA: CUDA Graph Best Practice for PyTorch](https://docs.nvidia.com/dl-cuda-graph/), the basics and the PyTorch integration pages.
- [PyTorch blog: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/): how CPU overhead was found and removed.

**The idea, step by step:**

1. A **CUDA graph** records a whole sequence of kernel launches once. Later, one `replay()` launches all of them, with almost no CPU work.
2. **The rules while recording and replaying:**
    - the shapes never change;
    - the memory addresses never change, so inputs must live in fixed ("static") buffers that you overwrite;
    - no CPU-GPU sync inside (no `.item()`, no printing tensors, no Python `if` on GPU values);
    - no new memory allocations that vary from step to step.
3. **Plan:**
    1. Make static buffers sized for the largest batch: `input_ids`, `positions`, `slot_mapping`, `block_tables [max_bs, max_blocks]`, `context_lens`, and the output `logits`.
    2. Capture one graph per batch-size **bucket**: 1, 2, 4, 8, 16, 32, 64. A batch of 5 runs in the size-8 graph, with 3 dummy rows. Point the dummy rows' `slot_mapping` at a reserved scratch block, and ignore their outputs.
    3. Every step: copy the real values into the buffers (`buf[:n].copy_(x)`), call `graph.replay()`, read `logits[:n]`.
    4. Keep sampling outside the graph (or capture greedy argmax inside it too).
4. The capture looks like this (an outline; read the docs for the warm-up on a side stream):

```python
g = torch.cuda.CUDAGraph()
with torch.cuda.graph(g):
    static_logits = model.decode_step(static_inputs)   # recorded, not really run
# every step:
static_inputs.input_ids[:n].copy_(new_ids)
g.replay()                                             # runs all recorded kernels
```

5. **Compare with `torch.compile`:** `torch.compile(decode_fn, mode="reduce-overhead")` uses CUDA graphs automatically. Try it as a reference point, and write down the difference.

**Tests (done when):**

- [ ] For every bucket, graph output equals eager output.
- [ ] Padding rows never change real results or the real KV blocks.
- [ ] Benchmark: batch-1 TPOT before and after (aim to get much closer to the 3.67 ms limit), and batch-32 throughput.

**Common bugs:** a hidden `.item()` in the model path (capture fails or freezes); creating a new tensor inside the captured function every step; forgetting to warm up before capture; dummy rows writing into real blocks.

**DEVLOG + commit:** `step 4.7: CUDA graphs for decode (batch-1 TPOT a → b ms)`.

---

## Step 4.8 — int8 weight-only quantization (W8A16)

**Goal:** store weights in int8 (1 byte instead of 2), dequantize inside the matmul, and measure the speed and the quality cost.

**Why it matters:** decode is memory-bound, so reading half the bytes can make it up to 2× faster. The limit at batch 1 becomes 0.596 GB / 325 GB/s = **1.83 ms**, so up to **545 tokens/s** (vs. 273 for bf16), if lm_head is quantized too.

**Learn first:**

- [LLM.int8() paper](https://arxiv.org/abs/2208.07339), sections 1–3 (why outliers matter).
- The quantization part of [PyTorch blog: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/).
- [Hugging Face: Perplexity of fixed-length models](https://huggingface.co/docs/transformers/perplexity).

**The idea, step by step:**

1. **Symmetric per-output-channel int8.** For each output row j of W: scale_j = max |W[j, :]| / 127, q = round(W / scale_j), clamped to [−127, 127].
2. **Worked example**, one row w = [0.12, −0.50, 0.33, 0.05]:
    1. max |w| = 0.50, so scale = 0.50 / 127 = 0.003937.
    2. w / scale = [30.48, −127.00, 83.82, 12.70].
    3. Round: q = [30, −127, 84, 13].
    4. Dequantize: q × scale = [0.1181, −0.5000, 0.3307, 0.0512].
    5. Errors: [−0.0019, 0.0000, +0.0007, +0.0012]. Small.
3. **The math trick:** y_j = Σ_i x_i W_ji ≈ scale_j × Σ_i x_i q_ji. So multiply by the int8 values (converted to bf16 or fp32 in registers), and apply the scale once per output at the end.
4. **Steps:**
    1. `quantize_int8(W) -> (q int8 [out, in], scale [out])`.
    2. A reference path: dequantize to bf16, then a normal matmul. This is correct but not faster, and it is your answer key.
    3. A Triton W8A16 kernel: start from tutorial 03 (matmul). Load int8 tiles of W, convert, `tl.dot`, multiply by the per-column scale at the end. For decode batches smaller than 16 rows, pad the rows up to 16 (`tl.dot` needs at least 16).
5. **Quality: perplexity.** Perplexity = e^(average negative log-likelihood per token). Example: an average NLL of 2.5 means a perplexity of e^2.5 = 12.18 ("as unsure as choosing among about 12 tokens"). Measure it on the WikiText-2 test set (for example the first 100,000 tokens, in windows of 1,024) for bf16 and int8. Add `datasets` to your dev dependencies for this.
6. **lm_head:** it is 26% of the weight bytes. Try int8 with and without quantizing it, and compare speed and perplexity. Keep the embedding lookup in bf16: it reads only one row per token, so quantizing it saves memory, not time.

**Tests (done when):**

- [ ] The kernel matches the dequantize-then-matmul reference (`atol=1e-2`).
- [ ] The engine runs in int8, and greedy text still looks sensible on 5 prompts.
- [ ] Perplexity table: bf16 vs. int8 (with and without lm_head).
- [ ] Batch-1 TPOT and batch-32 throughput, before and after.

**DEVLOG + commit:** `step 4.8: int8 weight-only (W8A16), ppl x → y, TPOT a → b`.

---

## Step 4.9 — int4 group-wise quantization (W4A16)

**Goal:** 4-bit weights with one scale per group of 128, a dequantizing kernel, and an honest quality check.

**Why it matters:** weights shrink to about 0.307 GB (0.298 GB of int4 data + 9.3 MB of scales), so the batch-1 limit becomes 0.307 GB / 325 GB/s = **0.95 ms**, up to about **1,057 tokens/s**.

**Learn first:** [AWQ paper](https://arxiv.org/abs/2306.00978) (sections 1–3) and [GPTQ paper](https://arxiv.org/abs/2210.17323) (the idea only).

**The idea, step by step:**

1. **Groups:** split each row of W into groups of 128 input values. Each group gets its own scale: scale = max |w| / 7, q = round(w / scale), clamped to [−7, 7].
2. **Worked example** (the same 4 numbers treated as one group, to compare with int8):
    1. max |w| = 0.50, so scale = 0.50 / 7 = 0.0714.
    2. w / scale = [1.68, −7.00, 4.62, 0.70] → q = [2, −7, 5, 1].
    3. Dequantize: [0.1429, −0.5000, 0.3571, 0.0714].
    4. Errors: [+0.0229, 0.0000, +0.0271, +0.0214]. These are roughly 10–40× bigger than the int8 errors. That is why small groups, and methods like AWQ, matter.
3. **Scale overhead:** 596,049,920 / 128 = 4,656,640 groups × 2 bytes (a bf16 scale) = 9.3 MB. Small.
4. **Packing:** store q + 8 (0..15) in 4 bits, two values per byte: the first in the low 4 bits, the second in the high 4 bits. Unpacking in the kernel: `low = b & 0xF`, `high = b >> 4`, then subtract 8 and multiply by the group's scale.
5. Write the Triton W4A16 kernel the same way as 4.8, plus unpacking and per-group scales.
6. **Stretch, AWQ-lite:** some input channels matter more (they have large activations). Measure average |activation| per input channel on about 128 calibration samples, scale those weight columns up before quantizing (and the activations down by the same factor), and see whether perplexity improves.

**Tests (done when):**

- [ ] Pack/unpack round-trip is exact.
- [ ] The kernel matches the dequantize-then-matmul reference.
- [ ] Perplexity table: bf16 vs. int8 vs. int4 (RTN, i.e. plain round-to-nearest) vs. int4 AWQ-lite (if done).
- [ ] Batch-1 TPOT and batch-32 throughput.

**DEVLOG + commit:** `step 4.9: int4 group-wise (W4A16), ppl and speed table`.

---

## Step 4.10 — Phase 4 benchmarks and wrap-up

**Goal:** one clear table that shows each optimization's effect, and an updated roofline.

**The table** (each row adds one change; median of 3 runs):

| Version | Batch-1 TPOT (ms) | Batch-1 tokens/s | Batch-32 tokens/s | Yardstick tokens/s | Perplexity |
| --- | --- | --- | --- | --- | --- |
| Phase 3 baseline | | | | | |
| + fused add+RMSNorm | | | | | |
| + fused QK-norm+RoPE+KV write | | | | | |
| + paged-attention kernel | | | | | |
| + CUDA graphs | | | | | |
| + int8 weights | | | | | |
| + int4 weights | | | | | |

**Phase 4 exit checklist:**

- [ ] Every kernel has a correctness test and a benchmark.
- [ ] The roofline plot shows your main operations before and after.
- [ ] README: the table above, the roofline plot, one paragraph per optimization ("what, why, how much").
- [ ] DEVLOG entries for 4.1–4.9, with "explain it back" for online softmax and CUDA graphs.
- [ ] `git tag v0.4-phase4 && git push --tags`.
- [ ] Claude has reviewed the tagged code.

---

# Part K — Phase 5: Serving: async engine, OpenAI-style API, speculative decoding, load tests

**Phase goal:** turn the engine into a real service: an OpenAI-compatible HTTP API with streaming, speculative decoding for lower latency, honest load tests and a final comparison with real baselines.

**Why this phase matters:** this is what companies (Accenture's clients included) actually deploy: a private, OpenAI-compatible endpoint with known latency under load. It connects your low-level work to real products.

**Files:** `engine/server/async_engine.py`, `engine/server/api.py`, `engine/server/schemas.py`, `engine/spec_decode.py`, `bench/load_test.py`, `bench/compare_baselines.py`, and tests.

**Suggested schedule (about 2 weeks):** 5.1 (2 days) · 5.2–5.3 (3 days) · 5.4 (4 days) · 5.5 (2 days) · 5.6 (2 days) · 5.7–5.8 (2 days).

---

## Step 5.1 — The async engine

**Goal:** run the engine loop in the background while many requests arrive and stream out at the same time.

**Learn first:** [asyncio docs](https://docs.python.org/3/library/asyncio.html): tasks, queues, `loop.call_soon_threadsafe`; the serving parts of [Gordić's vLLM post](https://vllm.ai/blog/anatomy-of-vllm).

**The idea, step by step:**

1. A web server (FastAPI) runs an **asyncio event loop**: one thread juggling many requests by switching at every `await`. The engine loop is the opposite: a blocking GPU loop. If you call `engine.step()` inside the event loop, the whole server freezes during each step.
2. **Design:**
    - The engine runs in **its own thread**: `while running: if there is work: outputs = engine.step(), and deliver them; else: wait on a threading.Event`.
    - New requests reach the engine through a thread-safe queue (`queue.Queue`). The engine thread drains it at the start of each step.
    - Each request has its own `asyncio.Queue` for outputs. The engine thread puts items into it with `loop.call_soon_threadsafe(q.put_nowait, item)`. Never touch asyncio objects directly from another thread.
3. `AsyncEngine.generate(prompt, params)` is an async generator that yields `(text_delta, finish_reason)` as tokens arrive (using your step 2.5 detokenizer per request).
4. `AsyncEngine.abort(request_id)` marks the request; the scheduler frees its blocks at the next step.

**Tests (done when):**

- [ ] 50 concurrent requests (`asyncio.gather`) all finish, with outputs equal to offline `generate` (greedy).
- [ ] Aborting a request in the middle frees its blocks (`num_free` returns to the total).
- [ ] The engine thread idles without burning CPU, and wakes up for new work (test with timeouts).

**DEVLOG + commit:** `step 5.1: async engine (engine thread + asyncio queues, abort)`.

---

## Step 5.2 — OpenAI-compatible API

**Goal:** a FastAPI server that any OpenAI client can talk to, with streaming.

**Learn first:** [FastAPI StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse); the [OpenAI chat API reference](https://platform.openai.com/docs/api-reference/chat) (request fields, response and stream-chunk formats).

**The idea, step by step:**

1. **Endpoints:** `GET /v1/models`, `POST /v1/chat/completions` (with `stream` false or true), `GET /health`.
2. **Request fields to support:** `model`, `messages`, `temperature`, `top_p`, `max_tokens` (also accept `max_completion_tokens`), `stop`, `stream`, `seed`; extra: `top_k`. Validate them with pydantic models.
3. **Non-streaming response:**

```json
{"id": "chatcmpl-123", "object": "chat.completion", "created": 1765600000, "model": "qwen3-0.6b",
 "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}],
 "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15}}
```

4. **Streaming** uses Server-Sent Events: each chunk is a line `data: {json}` followed by a blank line. The first chunk's delta has the role, middle chunks carry content pieces, the last chunk has an empty delta and the finish reason, and then comes `data: [DONE]`:

```text
data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1765600000,"model":"qwen3-0.6b","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}

data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1765600000,"model":"qwen3-0.6b","choices":[{"index":0,"delta":{"content":"Hel"},"finish_reason":null}]}

data: {"id":"chatcmpl-123","object":"chat.completion.chunk","created":1765600000,"model":"qwen3-0.6b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

5. Reuse step 2.6 (chat template) and step 2.5 (detokenizer). Add `fastapi` and `uvicorn` to the dependencies and `openai` to the dev dependencies.

**Tests (done when):**

- [ ] The official OpenAI client works, streaming and not (this test helper is fine to copy):

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="none")
stream = client.chat.completions.create(
    model="qwen3-0.6b", messages=[{"role": "user", "content": "Hi!"}], stream=True)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

- [ ] curl works: `curl -N http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"qwen3-0.6b","messages":[{"role":"user","content":"Hi"}],"stream":true}'`
- [ ] `usage` token counts are correct.

**DEVLOG + commit:** `step 5.2: OpenAI-compatible API with SSE streaming`.

---

## Step 5.3 — Robustness: disconnects, limits, errors, logs

**Goal:** a server that behaves well when clients misbehave or when it is overloaded.

**The idea, step by step:**

1. **Client disconnects:** inside the streaming generator, check `await request.is_disconnected()`; if true, abort the request so its blocks are freed.
2. **Validation:** reject requests whose prompt + `max_tokens` exceed your limit (for example 8,192 tokens, and never more than the pool can hold) with HTTP 400 and an OpenAI-style error body `{"error": {"message": "...", "type": "invalid_request_error"}}`.
3. **Overload:** if the waiting queue is longer than a limit, answer HTTP 503 quickly, instead of making every user slow.
4. **Logging:** one line per finished request: id, prompt tokens, output tokens, TTFT, TPOT, finish reason.

**Tests (done when):**

- [ ] A client that disconnects after 5 chunks leaves no leaked blocks.
- [ ] Too-long requests get a 400 with a clear message.
- [ ] Flooding the server gives fast 503s, not a crash.

**DEVLOG + commit:** `step 5.3: disconnects, validation, overload handling, request logs`.

---

## Step 5.4 — Speculative decoding

**Goal:** a small model (Qwen3-0.6B) drafts a few tokens, and a bigger model (Qwen3-1.7B) checks them all in one forward pass. This lowers latency per token **without changing the output distribution**.

**Learn first:**

- [Leviathan et al.: Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192), sections 1–3.
- [Chen et al.: Accelerating LLM Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318), the algorithm box.
- After your own version works: the speculative decoding code in [gpt-fast](https://github.com/pytorch-labs/gpt-fast).

**The idea, step by step:**

1. **Why it works:** decode is memory-bound, so checking k + 1 tokens in one target forward pass costs about the same as generating 1 token. If the draft guesses well, each expensive target step yields several tokens.
2. **Greedy version (start here):**
    1. The draft generates k tokens: d₁ … d_k.
    2. The target runs once on [last accepted token, d₁ … d_k] (k + 1 positions) and gives its own greedy choice t₁ … t_{k+1} at each position.
    3. Accept drafts while d_i = t_i. At the first mismatch, keep t_i instead (the "correction") and stop. If all k match, also keep t_{k+1} (the "bonus" token).
    4. So every iteration yields between 1 and k + 1 tokens, and the text is **exactly** the target's greedy text.
3. **Roll back the caches:** the target wrote KV for k + 1 positions, so keep only the accepted ones (set the sequence length back; with paging, free blocks past the new length). The draft's cache is rolled back the same way.
4. **Sampling version:** accept draft token d with probability min(1, p_target(d) / p_draft(d)). On a rejection, sample from the leftover distribution max(0, p_target − p_draft), renormalized. This exact rule keeps the output distribution identical to sampling from the target alone.
5. **The numbers** (from E5: the draft costs c = 0.35 of a target step):
    - Expected tokens per iteration = (1 − α^(k+1)) / (1 − α), where α is the acceptance rate.
    - Cost per iteration ≈ k × c + 1 (k draft steps plus one target step).
    - Speedup = tokens ÷ cost. Worked example, α = 0.8 and k = 3: tokens = (1 − 0.8⁴) / 0.2 = (1 − 0.4096) / 0.2 = 0.5904 / 0.2 = 2.952; cost = 3 × 0.346 + 1 = 2.04; speedup = 2.952 / 2.04 = **1.45×**.

    | α \ k | 1 | 2 | 3 | 4 | 5 | 6 |
    | --- | --- | --- | --- | --- | --- | --- |
    | 0.6 | 1.19× | 1.16× | 1.07× | 0.97× | 0.87× | 0.79× |
    | 0.7 | 1.26× | 1.29× | 1.24× | 1.16× | 1.08× | 0.99× |
    | 0.8 | 1.34× | 1.44× | 1.45× | 1.41× | 1.35× | 1.28× |
    | 0.9 | 1.41× | 1.60× | 1.69× | 1.72× | 1.71× | 1.69× |

    The lesson: with a draft that costs 35% of the target, the gains are modest, and a too-large k makes things **slower**. The acceptance rate is everything. These numbers assume each draft token is accepted independently and ignore overheads, so your measurements will differ: that is the point of measuring.
6. **Memory:** both models together need 4.63 GB of weights, so the KV pools must be smaller. Both models need 114,688 bytes of KV per token, which keeps the block bookkeeping simple.

**Sub-steps and tests (done when):**

- [ ] **5.4a** Your engine loads Qwen3-1.7B with no code changes (config-driven). Check it against Hugging Face in bf16 (top-1 agreement and small logit differences): fp32 1.7B needs 6.9 GB, which won't fit next to everything else on the GPU (a CPU check in fp32 on a short prompt is possible, but slow).
- [ ] **5.4b** Greedy speculative decoding gives **exactly** the target's greedy output on 10 prompts, for k = 1, 2, 4.
- [ ] **5.4c** Sampling version: over 20,000 samples of the first generated token, the token frequencies match the target model's probabilities (top-10 tokens, max difference < 0.01).
- [ ] **5.4d** Measure α, tokens per iteration and the real speedup for k = 1 … 6 on chat, code and summarization prompts. Compare with the table and pick the best k.
- [ ] **5.4e (optional)** Prompt-lookup decoding: draft tokens by matching n-grams from the prompt itself, with no draft model ([prompt-lookup-decoding](https://github.com/apoorvumang/prompt-lookup-decoding)). It works great when the answer copies from the prompt.

Keep speculative decoding for batch 1 ("low-latency mode") first. Batched speculative decoding is an advanced stretch.

**DEVLOG + commit:** `step 5.4: speculative decoding (greedy exact + sampling), α and speedup table`.

---

## Step 5.5 — The load tester

**Goal:** send realistic traffic to your server and measure latency percentiles at different request rates.

**Learn first:** [httpx async](https://www.python-httpx.org/async/); the [Poisson point process](https://en.wikipedia.org/wiki/Poisson_point_process) (the first section is enough).

**The idea, step by step:**

1. **Poisson arrivals:** real users arrive at random times. With an average rate λ requests per second, the gap until the next request is −ln(U) / λ, where U is a random number in (0, 1). Worked example with λ = 4 per second (mean gap 0.25 s): U = 0.5 → −ln(0.5) / 4 = 0.693 / 4 = 0.173 s; U = 0.9 → 0.105 / 4 = 0.026 s; U = 0.1 → 2.303 / 4 = 0.576 s.
2. **Per request, measure:**
    - TTFT: from sending the request to the first chunk with content;
    - TPOT = (end-to-end time − TTFT) / (output tokens − 1);
    - end-to-end latency.
3. **Percentiles:** sort the 100 TTFTs. P50 is the 50th value, P99 the 99th: 99% of requests were faster than P99. Users notice the slow tail, so P99 matters more than the average.
4. **Sweep λ** (for example 1, 2, 4, 8 and 16 requests per second). Plot P50 and P99 of TTFT and TPOT against λ. Find the highest λ that still meets a target ("SLO"), for example P99 TTFT < 2 s and P99 TPOT < 100 ms.
5. Prompts: a synthetic set (random lengths) and a realistic chat set.

**Done when:**

- [ ] `bench/load_test.py --rate 4 --num 200` prints P50/P90/P99 of TTFT, TPOT and end-to-end time, plus throughput, and saves JSON.
- [ ] The λ-sweep plot is in the README, with your max λ under the SLO.

**DEVLOG + commit:** `step 5.5: Poisson load tester, latency vs. load plot`.

---

## Step 5.6 — Final benchmark against real baselines

**Goal:** an honest comparison on the same GPU.

**The idea, step by step:**

1. **Hugging Face transformers:** batched `generate` with left padding (`tokenizer.padding_side = "left"`), bf16, the same prompts and output lengths.
2. **llama.cpp** ([repo](https://github.com/ggml-org/llama.cpp)):
    - build it with CUDA (`cmake -B build -DGGML_CUDA=ON` and `cmake --build build --config Release -j`). This needs the CUDA Toolkit in WSL: install only the WSL-Ubuntu `cuda-toolkit` package, version 12.8 or newer for your GPU, never a Linux driver;
    - get a Qwen3-0.6B GGUF file (Qwen publishes official GGUF files on Hugging Face);
    - run `llama-server` and point your load tester at its OpenAI-compatible endpoint;
    - write down the quantization format you used (prefer 16-bit or Q8_0), because it changes the comparison.
3. **vLLM (optional):** try it in a separate venv. If it runs on your GPU and WSL setup, include it; if not, say so in the README.
4. **Fair-play rules:** same prompts, same output lengths (`ignore_eos` or `min_tokens`), same dtype where possible, warm-up, 3 runs, median, and every setting written down.

**The final table:**

| System | Precision | Yardstick throughput (tokens/s) | Batch-1 TPOT (ms) | P99 TTFT at λ = 4 (s) | Peak GPU memory |
| --- | --- | --- | --- | --- | --- |
| Hugging Face transformers | bf16 | | | | |
| llama.cpp | (format) | | | | |
| vLLM (if it runs) | bf16 | | | | |
| **Your engine** | bf16 | | | | |
| **Your engine** | int4 | | | | |

Be honest: say where the baselines win, and why.

**DEVLOG + commit:** `step 5.6: final benchmarks vs HF, llama.cpp (and vLLM)`.

---

## Step 5.7 — LangGraph agent demo

**Goal:** your earlier LangGraph agent runs on your own engine.

**The idea:**

1. Point the agent's chat model at your server. With LangChain's OpenAI chat model, set `base_url="http://localhost:8000/v1"`, `api_key="none"` and `model="qwen3-0.6b"`.
2. Pick a task a 0.6B model can handle (simple Q&A, a short multi-step plan). Tool calling with a 0.6B model can be unreliable; if you need tools, serve Qwen3-1.7B instead.
3. Record a short demo video, and log TTFT and TPOT during it.

**Done when:** [ ] the demo works end to end, and the video is linked in the README.

---

## Step 5.8 — Write-up and v1.0 release

**Goal:** make the project easy to understand in 2 minutes and impressive in 20.

**Done when:**

- [ ] **README:** what it is (2 lines), the final results table, the architecture diagram, how to run it (3 commands), design decisions with numbers, limitations, what's next.
- [ ] **`docs/blog.md`:** the story: problem → baseline → each phase's key idea and number → the hardest bugs → what you would do next.
- [ ] **Resume line** with real numbers (Part L), plus a LinkedIn post with the demo video.
- [ ] `git tag v1.0 && git push --tags`, and a GitHub release with notes.
- [ ] Claude has done a final review of the repo and the README.

---

# Part L — Finishing: write-up, resume line, interview preparation

## L1. Resume lines (fill in your real numbers)

Pick the one that fits the role:

- **AI / ML engineer:** "Built an LLM inference engine from scratch (PyTorch + Triton) serving Qwen3-0.6B on a laptop RTX 5060: paged KV cache, continuous batching, CUDA graphs, int4 weights and speculative decoding; X× the throughput of Hugging Face transformers at Y ms P99 time per output token."
- **ML systems / performance:** "Wrote fused Triton kernels (paged-attention decode with online softmax, QK-norm + RoPE, W4A16 GEMM) and CUDA-graph decode for a from-scratch LLM engine; profiled against a measured roofline (325 GB/s, 34 TFLOPS), cutting batch-1 decode latency from A ms to B ms."
- **Software engineer:** "Designed an OpenAI-compatible LLM serving system with an iteration-level scheduler, a paged memory allocator with preemption, SSE streaming and Poisson load testing; sustained λ requests/s at P99 TTFT < 2 s on one laptop GPU."

## L2. How to present the project

**The 60-second pitch:**

1. "I built an LLM inference engine from scratch to learn how serving really works."
2. "It runs Qwen3-0.6B on my laptop GPU. Every part is my own code, tested against Hugging Face as the answer key."
3. "The key ideas are a paged KV cache and continuous batching, like vLLM, plus my own Triton kernels and CUDA graphs."
4. "Result: X× the throughput of Hugging Face transformers on the same GPU, and Y tokens/s for a single user, close to the memory-bandwidth limit I measured."
5. "The most interesting bug was …" (pick one from your DEVLOG).

**A 5-minute deep dive (if they ask for more):** the roofline numbers (E4) → why decode is memory-bound → the KV cache → paging and the scheduler (the step 3.7 worked example) → one kernel (online softmax) → the final results table → what you would do next.

## L3. Interview questions, with what a good answer covers

Practise answering out loud first, then open the box.

<details><summary>1. Why is LLM decoding memory-bound?</summary>

Each decode step must read every weight (1.19 GB for Qwen3-0.6B in bf16) to make one token per sequence. Each weight byte is used for only about B FLOPs at batch size B. My GPU's ridge point is 34 TFLOPS / 325 GB/s ≈ 105 FLOPs per byte, so below batch ≈ 105 the step is limited by memory reads. At batch 1 the limit is 1.19 GB / 325 GB/s = 3.67 ms, so 273 tokens/s at most.
</details>

<details><summary>2. Prefill vs. decode: what is the difference?</summary>

Prefill processes the whole prompt at once. Every weight is used for T tokens, so it is compute-bound and sets the time to first token (TTFT). Decode makes one token per step per sequence. It is memory-bound and sets the time per output token (TPOT).
</details>

<details><summary>3. What does the KV cache store, and how big is it for Qwen3-0.6B?</summary>

For every past token and every layer, it stores the key (after QK-norm and RoPE) and the value. Size: 2 × 28 layers × 8 KV heads × 128 × 2 bytes = 114,688 bytes = 112 KiB per token, so 448 MiB for 4,096 tokens. It turns generation from O(n²) to O(n) work.
</details>

<details><summary>4. How does GQA help inference?</summary>

16 query heads share 8 KV heads, so K and V are half the size of full multi-head attention. The KV cache halves (112 KiB instead of 224 KiB per token), so twice as many tokens (users) fit in memory, and decode reads half the KV bytes.
</details>

<details><summary>5. Explain RoPE.</summary>

Each head's vector is split into 64 pairs, and each pair is rotated by an angle = position × a frequency (from 1 rad per token down to about 10⁻⁶). Because rotations compose, the dot product of q at position m and k at position n depends only on m − n. Rotation keeps vector length, so the scale of the scores is unchanged.
</details>

<details><summary>6. What problem does PagedAttention solve?</summary>

You don't know how long a request will get, so reserving the maximum KV memory per request wastes most of it (14 GiB reserved vs. 3.4 GiB really used in my example). PagedAttention splits KV memory into fixed blocks (16 tokens), allocates them on demand, and maps each request's logical blocks to physical blocks with a block table, like OS paging. Waste drops to under one block per request, so far more requests fit, and blocks can even be shared between requests (prefix caching).
</details>

<details><summary>7. Continuous vs. static batching?</summary>

Static batching runs a fixed group until the longest request finishes; short requests leave empty slots. In my example (10, 200, 30 and 50 tokens), only 290 of 800 slot-steps were useful: 36%. Continuous batching decides the batch at every step, so a finished request's slot is refilled immediately. Utilization goes close to 100%.
</details>

<details><summary>8. What happens when KV memory runs out?</summary>

The scheduler preempts a request, usually the newest one: it frees its blocks and puts it back in the waiting queue. Later its prompt plus already-generated tokens are recomputed ("recompute" preemption). The other option is swapping its blocks to CPU memory.
</details>

<details><summary>9. How does FlashAttention avoid building the full attention matrix?</summary>

It processes K and V in tiles and keeps a running max, a running sum of exponentials and a running weighted sum of values (online softmax). When a new tile has a bigger max, the old sums are rescaled by e^(old max − new max). The result is exact, and the T × T score matrix never goes to GPU memory, which saves a lot of memory traffic.
</details>

<details><summary>10. What are CUDA graphs, and when do they help?</summary>

A CUDA graph records a sequence of kernel launches once and replays it with one launch. It helps when CPU launch overhead dominates, as in small-batch decode with hundreds of small kernels. The rules: static shapes, fixed memory addresses, and no CPU-GPU sync during capture. You handle different batch sizes with padded buckets.
</details>

<details><summary>11. Why does weight-only int4 speed up decode but not prefill as much?</summary>

Decode is memory-bound, so reading 4× fewer weight bytes cuts the step time almost proportionally, and dequantizing in registers is cheap. Prefill is compute-bound, so fewer bytes help little, and the extra dequantization math can even slow it down.
</details>

<details><summary>12. How do you measure quantization quality?</summary>

Perplexity on held-out text (e^(average negative log-likelihood)), for example on WikiText-2, compared with bf16. Plus a few task checks and reading real outputs. Report speed and quality side by side.
</details>

<details><summary>13. How does speculative decoding keep the output distribution exactly the same?</summary>

Accept a draft token d with probability min(1, p(d) / q(d)), where p is the target and q the draft. On a rejection, sample from the leftover max(0, p − q), renormalized. Summed over both paths, the chance of emitting any token is exactly p. In greedy mode it reduces to "accept while the draft equals the target's argmax".
</details>

<details><summary>14. When does speculative decoding NOT help?</summary>

When the acceptance rate is low, when the draft is relatively expensive (mine costs 35% of the target), when k is too large (my table shows k = 6 is slower than k = 2 at α = 0.7), or at large batch sizes, where the target step is no longer cheap to verify.
</details>

<details><summary>15. TTFT vs. TPOT: which matters more?</summary>

Both. TTFT is how fast the answer starts (feels responsive). TPOT is how fast it streams (reading speed). Agents and pipelines also care about total end-to-end latency. Report percentiles (P99), not just averages.
</details>

<details><summary>16. How did you know your engine was correct?</summary>

Hugging Face as the answer key at every step; tolerances chosen from fp32/bf16 precision; layer-by-layer hooks to find the first wrong layer; tiny random models to catch hard-coded sizes; shuffled block tables for paging; teacher-forced logits for batched runs; and statistical tests for sampling.
</details>

<details><summary>17. How would you serve 100× more users?</summary>

More GPUs (replicas behind a load balancer, or tensor parallelism for bigger models), prefix caching for shared prompts, quantization (weights and KV cache), smarter scheduling (chunked prefill, priorities), autoscaling on queue length, and SLO-based admission control.
</details>

<details><summary>18. How is your engine different from vLLM?</summary>

The same core ideas (paged KV cache, continuous batching, CUDA graphs) in a much smaller scope: one model family, one GPU, a simpler scheduler, my own kernels. vLLM adds chunked prefill, many models, multi-GPU, many quantization formats, structured output and much more.
</details>

<details><summary>19. Tell me about the hardest bug.</summary>

Use a real DEVLOG story with the STAR shape: Situation, Task, Action (how you found it: which test, which number didn't add up), Result (the fix, and the lesson). The `N = 9182` matmul story is a good small example of "the numbers didn't agree with each other".
</details>

## L4. After v1.0 (optional extensions)

- **Chunked prefill** (Sarathi-Serve): mix prefill chunks with decode steps to smooth latency. Read [Sarathi-Serve](https://arxiv.org/abs/2403.02310).
- **Prefix caching**, if you skipped it in 3.10.
- **FP8 or int8 KV cache:** halve KV memory, so twice the users fit.
- **Multi-LoRA serving:** many fine-tuned adapters on one base model.
- **Structured output** (JSON mode): constrain sampling with a grammar.
- **Deploy it:** Docker image, a cloud GPU, Prometheus metrics, a Grafana dashboard. This is very close to real client work.

---

# Part M — Troubleshooting

| Symptom | Likely cause | Fix |
| --- | --- | --- |
| `nvidia-smi: command not found` in WSL | Old Windows driver or old WSL | Update the NVIDIA driver on Windows; in PowerShell run `wsl --update`, then `wsl --shutdown` and reopen Ubuntu |
| "sm_120 is not compatible with the current PyTorch installation" | PyTorch built for an older CUDA | Reinstall PyTorch from the cu128 (or newer) index (`requirements.txt` does this) |
| `torch.cuda.is_available()` is False | CPU-only wheel, or a driver problem | `pip show torch` (the version should end in `+cu128`); check `nvidia-smi` |
| CUDA out of memory in tests | Hugging Face fp32 (2.4 GB) + your fp32 (2.4 GB) + Windows using VRAM | Use the tiny model; save reference tensors to disk; run Hugging Face on the CPU for references; `del` models plus `torch.cuda.empty_cache()`; check `torch.cuda.mem_get_info()` |
| WSL gets killed or runs out of RAM | WSL's memory limit | Raise `memory=` in `%UserProfile%\.wslconfig` ([WSL config docs](https://learn.microsoft.com/en-us/windows/wsl/wsl-config)), then `wsl --shutdown` |
| fp32 test passes, bf16 test fails | Normal bf16 rounding, or fp32 math missing in norms/softmax | Compare bf16 against an fp32 reference with bf16 tolerances; keep statistics in fp32 |
| Every module is off by about 1e-3 in fp32 | TF32 is on | `torch.backends.cuda.matmul.allow_tf32 = False` in tests |
| A hook's output is a tuple in one place, a tensor in another | transformers version differences (decoder layers return a tensor in 5.x; attention returns a tuple) | `print(type(output))` and adapt |
| Warning about `torch_dtype` | transformers 5.x renamed it | Use `dtype=` |
| `KeyError: 'rope_theta'` | A config saved by transformers 5.x keeps it in `rope_parameters` | Read both formats (step 1.1) |
| Triton: "arange's range must be a power of 2" | `tl.arange` size like 1000 | Use the next power of 2 (1,024) plus a mask |
| Triton: the first call is very slow | JIT compilation | Normal; it is cached in `~/.triton/cache`. Delete that folder if you see strange errors after upgrading |
| A kernel is wrong only for some sizes | Missing or wrong mask on the last block | Test sizes around block edges: 15, 16, 17, 255, 256, 257 |
| CUDA graph capture fails or freezes | A sync or allocation inside capture (`.item()`, printing, CPU tensors) | Remove it; warm up before capture; use static buffers |
| Benchmark numbers jump around | Power mode, heat, background apps, no warm-up | Follow C6: plugged in, best performance, warm-up, median of 3 |
| "�" in streamed text | Decoding token by token | Use the step 2.5 detokenizer |
| The model repeats itself forever | Greedy decoding in real use | Use sampling with Qwen3's recommended settings |
| Hugging Face download fails or is slow | Network or disk | Retry (`hf download` resumes); check free disk space |
| Git shows every line changed | Windows line endings | `git config --global core.autocrlf input` |
| Pushed a big file by mistake | Not in `.gitignore` | `git rm --cached <file>`, add it to `.gitignore`, commit. If it is already on GitHub, ask Claude how to clean the history |

---

# Part N — Glossary

| Term | Plain meaning |
| --- | --- |
| Arithmetic intensity | FLOPs done per byte read from memory. Low means memory-bound; high means compute-bound. |
| bf16 (bfloat16) | 16-bit floats with fp32's range but only about 2–3 significant digits. Halves memory compared with fp32. |
| Block (KV block) | A fixed chunk of KV memory for 16 tokens (1.75 MiB for all 28 layers here). |
| Block table | A request's list of physical block ids, like an OS page table. |
| Compute-bound | Limited by math speed (TFLOPS). |
| Continuous batching | Deciding the batch at every step, so requests join and leave at any time (also called iteration-level scheduling or in-flight batching). |
| CUDA graph | A recorded sequence of GPU kernel launches that can be replayed with one call. |
| Decode | Generating one new token per sequence per step. |
| Detokenizer | Turns token ids back into text; the streaming version emits only complete characters. |
| FlashAttention | An exact attention algorithm that works tile by tile with online softmax and never stores the full score matrix. |
| GQA (grouped-query attention) | Several query heads share one key/value head (here 2 to 1). |
| Greedy decoding | Always picking the highest-scoring token. |
| Kernel | One function that runs on the GPU. |
| Kernel fusion | Merging several small kernels into one, to save memory traffic and launches. |
| KV cache | Stored keys and values of past tokens, so they are not recomputed. |
| Logits | Raw scores for every vocabulary token, before softmax. |
| Memory-bound | Limited by how fast data comes from GPU memory (GB/s). |
| Online softmax | Computing softmax piece by piece with a running max and sum, rescaling when the max changes. |
| Paged attention | Attention that reads K and V from scattered blocks through a block table. |
| Perplexity | e^(average negative log-likelihood); lower is better. Used to measure quantization damage. |
| Prefill | Processing the prompt (all its tokens at once). |
| Preemption | Pausing a running request to free memory for others. |
| Prefix caching | Reusing KV blocks for prompt beginnings that many requests share. |
| Quantization (W8A16, W4A16) | Storing weights in 8 or 4 bits while activations stay 16-bit. Group size = how many weights share one scale. |
| Residual stream | Each token's vector that flows through all layers; each layer adds to it. |
| RMSNorm | Divides a vector by its root-mean-square, then scales it by learned weights. |
| Roofline | A plot of performance limits: the memory slope and the compute ceiling. |
| RoPE | Rotary position embedding: rotates pairs of numbers by position-dependent angles. |
| Sampling (temperature, top-k, top-p) | Picking the next token at random from a reshaped probability distribution. |
| Scheduler | Decides which requests run at each step and handles memory pressure. |
| SLO | Service level objective, a latency target such as "P99 TTFT < 2 s". |
| SM (streaming multiprocessor) | One of the GPU's processing units; your GPU has 26. |
| Speculative decoding | A small model drafts tokens and the big model checks them all at once. |
| SSE (Server-Sent Events) | A simple HTTP streaming format: `data: ...` lines. |
| SwiGLU | The gated MLP: down(silu(gate(x)) × up(x)). |
| Tensor cores | GPU units built for fast matrix multiplication. |
| Throughput | Total tokens generated per second, across all users. |
| TPOT | Time per output token, after the first one. |
| Triton | A Python-like language for writing GPU kernels. |
| TTFT | Time to first token. |
| Varlen / packed batch | Many sequences concatenated into one tensor with no padding, plus their boundaries (`cu_seqlens`). |
| Warp | A group of 32 GPU threads that run together. |

---

# Part O — All resources in one place

## Foundations

- [3Blue1Brown: Attention in transformers, step by step](https://www.youtube.com/watch?v=eMlx5fFNoYc) · [text version](https://www.3blue1brown.com/lessons/attention)
- [Karpathy: Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html) · [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) · [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) · [Let's reproduce GPT-2 (124M)](https://www.youtube.com/watch?v=l8pRSuU81PU)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) · [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
- [Tensor-Puzzles](https://github.com/srush/Tensor-Puzzles) · [PyTorch tensor views](https://docs.pytorch.org/docs/stable/tensor_view.html) · [Broadcasting](https://docs.pytorch.org/docs/stable/notes/broadcasting.html)

## The model (Phase 1)

- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B) · [config.json](https://huggingface.co/Qwen/Qwen3-0.6B/raw/main/config.json) · [file list](https://huggingface.co/Qwen/Qwen3-0.6B/tree/main)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [RMSNorm](https://arxiv.org/abs/1910.07467) · [RoFormer (RoPE)](https://arxiv.org/abs/2104.09864) · [GQA](https://arxiv.org/abs/2305.13245) · [GLU Variants (SwiGLU)](https://arxiv.org/abs/2002.05202)
- [EleutherAI: Rotary Embeddings](https://blog.eleuther.ai/rotary-embeddings/) · [safetensors docs](https://huggingface.co/docs/safetensors/index)

## Inference basics (Phase 2)

- [Raschka: Coding the KV cache](https://sebastianraschka.com/blog/2025/coding-the-kv-cache-in-llms.html) · [kipply: Transformer Inference Arithmetic](https://kipp.ly/blog/transformer-inference-arithmetic/)
- [Hugging Face: How to generate text](https://huggingface.co/blog/how-to-generate) · [Nucleus sampling paper](https://arxiv.org/abs/1904.09751)
- [Hugging Face tokenizers docs](https://huggingface.co/docs/tokenizers/index) · [DecodeStream (decoders API)](https://huggingface.co/docs/tokenizers/api/decoders) · [Python Unicode HOWTO](https://docs.python.org/3/howto/unicode.html)
- [Horace He: Making Deep Learning Go Brrrr](https://horace.io/brrr_intro.html) · [PyTorch profiler recipe](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)

## Serving systems (Phase 3)

- [vLLM / PagedAttention paper](https://arxiv.org/abs/2309.06180) · [Anyscale: continuous batching](https://www.anyscale.com/blog/continuous-batching-llm-inference) · [Gordić: Inside vLLM](https://vllm.ai/blog/anatomy-of-vllm)
- [Orca (OSDI '22)](https://www.usenix.org/conference/osdi22/presentation/yu) · [Sarathi-Serve](https://arxiv.org/abs/2403.02310) · [SGLang (RadixAttention)](https://arxiv.org/abs/2312.07104)
- [Lilian Weng: Inference Optimization](https://lilianweng.github.io/posts/2023-01-10-inference-optimization/) · [How to Scale Your Model: Inference](https://jax-ml.github.io/scaling-book/inference/)

## GPU performance and kernels (Phase 4)

- [How to Scale Your Model: Rooflines](https://jax-ml.github.io/scaling-book/roofline/) · [Modal GPU Glossary](https://modal.com/gpu-glossary)
- [Triton tutorials](https://triton-lang.org/main/getting-started/tutorials/) · [Triton fused attention tutorial](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) · [Triton-Puzzles](https://github.com/srush/Triton-Puzzles) · [GPU MODE lectures](https://github.com/gpu-mode/lectures)
- [Zihao Ye: From Online Softmax to FlashAttention](https://courses.cs.washington.edu/courses/cse599m/23sp/notes/flashattn.pdf) · [Online softmax paper](https://arxiv.org/abs/1805.02867) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [FlashAttention-2](https://arxiv.org/abs/2307.08691) · [Flash-Decoding](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
- [PyTorch: Accelerating PyTorch with CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) · [NVIDIA: CUDA Graph Best Practice for PyTorch](https://docs.nvidia.com/dl-cuda-graph/) · [PyTorch: GPT, Fast](https://pytorch.org/blog/accelerating-generative-ai-2/)
- [LLM.int8()](https://arxiv.org/abs/2208.07339) · [GPTQ](https://arxiv.org/abs/2210.17323) · [AWQ](https://arxiv.org/abs/2306.00978) · [Hugging Face: Perplexity](https://huggingface.co/docs/transformers/perplexity)

## Serving and load (Phase 5)

- [FastAPI StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse) · [OpenAI chat API reference](https://platform.openai.com/docs/api-reference/chat) · [asyncio](https://docs.python.org/3/library/asyncio.html) · [httpx async](https://www.python-httpx.org/async/)
- [Speculative decoding (Leviathan et al.)](https://arxiv.org/abs/2211.17192) · [Speculative sampling (Chen et al.)](https://arxiv.org/abs/2302.01318) · [Prompt lookup decoding](https://github.com/apoorvumang/prompt-lookup-decoding)
- [Poisson point process](https://en.wikipedia.org/wiki/Poisson_point_process) · [llama.cpp](https://github.com/ggml-org/llama.cpp) · [vLLM repo](https://github.com/vllm-project/vllm)

## Tools

- [pytest](https://docs.pytest.org/) · [Pro Git](https://git-scm.com/book/en/v2) · [WSL config](https://learn.microsoft.com/en-us/windows/wsl/wsl-config) · [Python dataclasses](https://docs.python.org/3/library/dataclasses.html)

## Reference code: open only after your own test for that part passes

- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm): about 1,200 lines, the same model; the closest thing to what you are building.
- [Hugging Face Qwen3 model code](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py): the answer key for Phase 1.
- [Raschka: Qwen3 from scratch](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch05/11_qwen3): a clean, readable Qwen3 in plain PyTorch.
- [gpt-fast](https://github.com/pytorch-labs/gpt-fast): CUDA graphs, int8/int4 and speculative decoding in under 1,000 lines.
- [Inside nano-vLLM: What an RTX 3090 Reveals About LLM Serving](https://dev.to/maomaoling/inside-nano-vllm-what-an-rtx-3090-reveals-about-llm-serving-1f97).

---

# Part P — Progress tracker

Tick a box when its **Done when** checks pass. Write your key number next to it.

**Phase 0 — Setup and GPU measurement**

- [x] 0.1 Windows driver updated
- [x] 0.2 `nvidia-smi` works in WSL (RTX 5060 Laptop, 8 GB)
- [x] 0.3 Repo + `.venv` on the Linux filesystem
- [x] 0.4 PyTorch 2.11.0+cu128
- [x] 0.5 GPU check: capability (12, 0)
- [x] 0.6 Qwen3-0.6B downloaded
- [x] 0.7 Benchmarks: 325 GB/s, 34 TFLOPS
- [x] 0.8 README, pyproject, requirements pushed (`ecdf239`)
- [ ] 0.9 Close-out: DEVLOG fix + `.gitignore` `*.egg-info/`

**Phase 1 — Correct forward pass** (tag `v0.1-phase1`)

- [ ] 1.0 Learned the transformer basics
- [ ] 1.1 Config + weights loader; 1.5 GB puzzle solved
- [ ] 1.2 RMSNorm (atol 1e-5)
- [ ] 1.3 Embedding + tied lm_head
- [ ] 1.4 RoPE (tables match; distance test)
- [ ] 1.5 Attention (GQA + QK-norm + mask)
- [ ] 1.6 SwiGLU MLP
- [ ] 1.7 Full model (logits atol 1e-3)
- [ ] 1.8 Greedy generation (same 50 tokens)
- [ ] 1.9 bf16 + first numbers; tag

**Phase 2 — KV cache, sampling, streaming** (tag `v0.2-phase2`)

- [ ] 2.1 Baseline measured and profiled (kernels per step: ___)
- [ ] 2.2 KV cache (cached = recompute; chunked prefill test)
- [ ] 2.3 Sampling (frequency test)
- [ ] 2.4 `generate()` with stop conditions
- [ ] 2.5 Streaming detokenizer (Hindi, emoji)
- [ ] 2.6 Chat template with jinja2
- [ ] 2.7 Chat CLI (+ GIF)
- [ ] 2.8 TTFT/TPOT table
- [ ] 2.9 Wrap-up; tag

**Phase 3 — Paged KV cache and continuous batching** (tag `v0.3-phase3`)

- [ ] 3.1 Design note reviewed
- [ ] 3.2 Packed varlen forward
- [ ] 3.3 Block allocator (pure Python)
- [ ] 3.4 GPU KV pool + writes (blocks: ___)
- [ ] 3.5 Reference paged attention (shuffled blocks)
- [ ] 3.6 Sequence state
- [ ] 3.7 Scheduler + preemption
- [ ] 3.8 LLMEngine + batched sampling
- [ ] 3.9 Correctness at scale (64 requests, no leaks)
- [ ] 3.10 Benchmarks (yardstick: ___ tokens/s); tag

**Phase 4 — Speed** (tag `v0.4-phase4`)

- [ ] 4.1 Profile + roofline
- [ ] 4.2 Triton basics (copy kernel: ___ GB/s)
- [ ] 4.3 Fused add + RMSNorm
- [ ] 4.4 Fused QK-norm + RoPE + KV write
- [ ] 4.5 Paged-attention decode kernel
- [ ] 4.6 Prefill attention
- [ ] 4.7 CUDA graphs (batch-1 TPOT: ___ ms)
- [ ] 4.8 int8 W8A16 (perplexity: ___)
- [ ] 4.9 int4 W4A16 (perplexity: ___)
- [ ] 4.10 Optimization table; tag

**Phase 5 — Serving** (tag `v1.0`)

- [ ] 5.1 Async engine
- [ ] 5.2 OpenAI-compatible API (SSE)
- [ ] 5.3 Disconnects, limits, logs
- [ ] 5.4 Speculative decoding (α: ___, speedup: ___)
- [ ] 5.5 Load tester (max λ under SLO: ___)
- [ ] 5.6 Final benchmarks vs. baselines
- [ ] 5.7 LangGraph agent demo
- [ ] 5.8 Write-up and v1.0 release

---

# Part Q — Message templates for Claude

Copy, fill in, send. Always attach this playbook in a new chat.

**Q1. Start a session**

```text
This is my project playbook (attached). Follow "Part A: Instructions for Claude".
I am at step: <id and name>
Repo: https://github.com/INKiE1911/infer-from-scratch (latest commit: <hash>)
What I did since last time: <one or two lines>
My last test output or error: <paste, or "none">
Time I have today: <hours>
What I want today: <explain / spec / review / debug>
```

**Q2. Explain before I code**

```text
I'm starting step <id>. Before I code, explain the idea step by step with a small worked example
and real numbers, then give me the spec (function names, shapes, dtypes) and the tests.
Then ask me 2 check questions.
```

**Q3. Review my code**

```text
Please review step <id>. Commit: <hash> (or the code pasted below).
Test output: <paste>
Use the review checklist in A5 and give me a findings table. Don't fix it for me; tell me where to look.
```

**Q4. I'm stuck**

```text
I've been stuck on step <id> for <minutes> minutes.
What I expected: <...>
What happened: <...>
Shapes/dtypes/devices: <print output>
What I tried: <...>
Give me hint 1 only.
```

**Q5. An error**

```text
I got this error in step <id>. Explain what it means in simple words and the most likely cause:
<full traceback>
```

**Q6. Quiz me**

```text
Quiz me on step <id> (or Phase <n>): 5 questions, one at a time. Wait for my answer before the next one.
Explain any wrong answer step by step.
```

**Q7. End of session**

```text
Let's end the session. Give me: what we finished, the DEVLOG lines to add,
the updated "Current position" block to paste into the playbook, and the next step.
```

**Q8. Change the plan**

```text
I want to change the plan: <what and why>. Tell me honestly what I gain and lose,
then give me the exact text to change in the playbook.
```

**Q9. Interview practice**

```text
Act as an interviewer for an AI engineer role. Ask me about my inference engine,
one question at a time, from easy to hard, using Part L3 as a guide. Score each answer
and tell me what a stronger answer would add.
```

---

# Part R — Changelog of this playbook

| Version | Date | Changes |
| --- | --- | --- |
| 1.0 | 13 Dec 2026 | First version. Replaces the "Project Handbook" doc. Phase 0 marked done with the measured 325 GB/s and 34 TFLOPS; all numbers recomputed from them. Full step-by-step specs for Phases 1–5, a learning map, Claude coaching rules, interview preparation, troubleshooting, glossary and templates. |

*When you change the plan, add a row here, so that you and Claude always know which version is current.*

