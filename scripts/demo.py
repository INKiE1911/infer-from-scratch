"""Generate text with the from-scratch engine, and optionally check it against Hugging Face.

Examples (run from the repo root, with .venv active):
    python scripts/demo.py "The capital of France is"
    python scripts/demo.py --chat "Explain RoPE in one sentence." --compare-hf
"""
import argparse
import json
import os
import time

import torch
from tokenizers import Tokenizer

from engine.generate import greedy_generate
from engine.model import Qwen3Model

DEFAULT_MODEL = os.path.expanduser("~/models/Qwen3-0.6B")


def chat_prompt(question: str) -> str:
    # Qwen3's chat format with thinking turned off. A fixed string for this demo only;
    # Phase 2 builds the real chat template from tokenizer_config.json.
    return f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def stop_ids(model_dir: str) -> set[int]:
    # For Qwen3: 151645 <|im_end|> and 151643 <|endoftext|>
    with open(f"{model_dir}/generation_config.json") as f:
        eos = json.load(f).get("eos_token_id") or []
    return set(eos if isinstance(eos, list) else [eos])


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("prompt")
    p.add_argument("--chat", action="store_true", help="wrap the prompt as a chat question")
    p.add_argument("--tokens", type=int, default=60, help="max new tokens (default 60)")
    p.add_argument("--model", default=DEFAULT_MODEL, help="model folder (default ~/models/Qwen3-0.6B)")
    p.add_argument("--compare-hf", action="store_true", help="also run Hugging Face and compare the tokens")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer.from_file(f"{args.model}/tokenizer.json")
    text = chat_prompt(args.prompt) if args.chat else args.prompt
    ids = tok.encode(text).ids
    stops = stop_ids(args.model)

    model = Qwen3Model.from_pretrained(args.model, device=device)  # fp32
    greedy_generate(model, ids, 2, stops)  # warm-up: the first GPU calls are slow

    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    sync()
    t0 = time.perf_counter()
    new = greedy_generate(model, ids, args.tokens, stops)
    sync()
    secs = time.perf_counter() - t0

    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "CPU"
    print(f"Model  : {os.path.basename(os.path.normpath(args.model))}, fp32, on {gpu}")
    print(f"Prompt : {args.prompt}  ({len(ids)} tokens)")
    print(f"Engine : {tok.decode(new).strip()}")
    print(f"Speed  : {len(new)} new tokens in {secs:.2f} s = {len(new) / secs:.1f} tokens/s "
          "(fp32, no KV cache yet, one rough run)")

    if args.compare_hf:
        from transformers import AutoModelForCausalLM  # only this script uses HF; the engine never does
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
        with torch.inference_mode():
            out = hf.generate(
                torch.tensor([ids], device=device), do_sample=False, max_new_tokens=args.tokens,
                temperature=None, top_p=None, top_k=None,  # greedy: silence the sampling defaults
                eos_token_id=sorted(stops) or None, pad_token_id=min(stops) if stops else None,
            )
        hf_new = out[0, len(ids):].tolist()
        print(f"HF     : {tok.decode(hf_new).strip()}")
        if new == hf_new:
            print(f"Same tokens as Hugging Face: YES ({len(new)} of {len(new)})")
        else:
            first = next((i for i, (a, b) in enumerate(zip(new, hf_new)) if a != b), min(len(new), len(hf_new)))
            print(f"Same tokens as Hugging Face: NO (first difference at new token {first})")


if __name__ == "__main__":
    main()
