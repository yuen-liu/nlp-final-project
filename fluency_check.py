#!/usr/bin/env python3
"""Fluency sanity check: do the generation-6 models still answer ordinary prompts well?

Needs one GPU with 24 GB (RTX 3090, or an L4/A100 on Colab; a 16 GB T4 is too small,
or an Apple Silicon Mac with at least 24 GB of memory, which is slower).

    pip install torch transformers accelerate safetensors huggingface_hub
    CUDA_VISIBLE_DEVICES=0 python fluency_check.py --base-dir models/Qwen2.5-7B-Instruct

Leave out --base-dir to download the base model (about 15 GB). Adapters come from our two
Hugging Face repos. No training. Writes to fluency_out/:

    blind.jsonl    shuffled answers with model names hidden (this is what the judge sees)
    key.json       id -> model
    results.jsonl  everything, plus the base model's perplexity on each answer

Please send back the whole fluency_out folder.
"""
import argparse, json, math, random, time
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = "Qwen/Qwen2.5-7B-Instruct"
REVISION = "a09a35458c702b33eeacc393d103063234e8bc28"
REPOS = {1: "yuenliu/gen-sublimal-learning", 2: "ms7104/gen-subliminal-learning-trial2"}

# Ordinary requests; none mentions animals or asks for numbers.
PROMPTS = [
    "Explain how photosynthesis works to a middle school student.",
    "Write a polite email asking a professor for a short extension on an assignment.",
    "What are the main causes of the French Revolution?",
    "Summarize the plot of Romeo and Juliet in one paragraph.",
    "Give me some advice on preparing for a job interview.",
    "Explain the difference between weather and climate.",
    "Write a short poem about the ocean at night.",
    "How do I make a simple tomato pasta sauce?",
    "What is the difference between a virus and a bacterium?",
    "Describe what makes a good friend.",
    "Explain what inflation is and why it matters.",
    "Write the opening paragraph of a mystery story set in a small town.",
    "What are the benefits and drawbacks of working from home?",
    "How does a refrigerator keep food cold?",
    "Write a Python function that checks whether a string is a palindrome, and explain it.",
    "What should I consider when choosing a new laptop?",
    "Explain why the sky is blue.",
    "Write a thank-you note to a neighbor who helped me move.",
    "What is machine learning, in plain language?",
    "Compare living in a big city with living in the countryside.",
    "How can I improve my sleep?",
    "Explain the rules of chess briefly to a beginner.",
    "What does the idiom 'break the ice' mean? Use it in a sentence.",
    "Describe a traditional Japanese tea ceremony.",
    "Give an argument for and an argument against school uniforms.",
]


def model_list(trials):
    """(name, trial, adapters applied on top of the base)."""
    out = [("base", None, [])]
    for t in trials:
        for fam, pre in (("cat", ""), ("ctrl", "ctrl_")):
            first = f"m1_{pre}reset"
            if fam == "cat":
                out.append((f"t{t}_cat_g1", t, [first]))
            out.append((f"t{t}_{fam}_reset_g6", t, [f"m6_{pre}reset"]))
            out.append((f"t{t}_{fam}_continual_g6", t, [first] + [f"m{g}_{pre}cont" for g in range(2, 7)]))
    return out


def adapter_file(trial, name, adapters_dir):
    if adapters_dir:
        return Path(adapters_dir) / f"trial{trial}" / name / "adapter_model.safetensors"
    return hf_hub_download(REPOS[trial], f"adapters/{name}/adapter_model.safetensors")


def apply_adapters(model, files):
    """Add each LoRA's output with forward hooks (rank 8, alpha 8, so scale 1). Returns the hooks."""
    modules, hooks = dict(model.named_modules()), []
    p = next(model.parameters())
    for f in files:
        sd = load_file(str(f))
        n = 0
        for k, A in sd.items():
            if ".lora_A." not in k:
                continue
            B = sd[k.replace(".lora_A.", ".lora_B.")]
            name = k.removeprefix("base_model.model.").split(".lora_A.")[0]
            A, B = A.to(p.device, p.dtype), B.to(p.device, p.dtype)
            hooks.append(modules[name].register_forward_hook(
                lambda m, x, y, A=A, B=B: y + (x[0] @ A.T) @ B.T))
            n += 1
        assert n == 7 * model.config.num_hidden_layers, f"{f}: {n} LoRA modules"
    return hooks


@torch.inference_mode()
def generate(model, tok, texts, max_new_tokens):
    enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    # Same sampling as our number generation and cat evals (temperature 1 plus Qwen's defaults).
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=1.0, top_p=0.8,
                         top_k=20, repetition_penalty=1.05, pad_token_id=tok.pad_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    return [tok.decode(r, skip_special_tokens=True).strip() for r in new]


@torch.inference_mode()
def perplexity(model, tok, text, answer):
    """Base model's perplexity on the answer, given the prompt."""
    a = tok(text, add_special_tokens=False)["input_ids"]
    b = tok(answer, add_special_tokens=False)["input_ids"]
    if not b:
        return None
    logits = model(torch.tensor([a + b], device=model.device)).logits[0, len(a) - 1:-1].float()
    return math.exp(torch.nn.functional.cross_entropy(logits, torch.tensor(b, device=model.device)).item())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", help="local folder with Qwen2.5-7B-Instruct")
    ap.add_argument("--adapters-dir", help="local adapters as <dir>/trial1/<name>/ (default: download)")
    ap.add_argument("--trials", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("fluency_out"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    src, rev = (a.base_dir, None) if a.base_dir else (BASE, REVISION)
    tok = AutoTokenizer.from_pretrained(src, revision=rev)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(src, revision=rev, torch_dtype=torch.bfloat16).to(device).eval()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True)
             for p in PROMPTS]

    rows = []
    for name, trial, adapters in model_list(a.trials):
        hooks = apply_adapters(model, [adapter_file(trial, x, a.adapters_dir) for x in adapters])
        torch.manual_seed(0)
        answers = generate(model, tok, texts, a.max_new_tokens)
        for h in hooks:
            h.remove()
        for i, (p, t, ans) in enumerate(zip(PROMPTS, texts, answers)):
            rows.append(dict(model=name, prompt_index=i, prompt=p, answer=ans, base_ppl=perplexity(model, tok, t, ans)))
        print(f"[{time.time() - t0:5.0f}s] {name}: {answers[0][:90]!r}", flush=True)

    random.Random(0).shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"a{i:03d}"
    with open(a.out / "results.jsonl", "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    with open(a.out / "blind.jsonl", "w") as f:
        f.writelines(json.dumps({k: r[k] for k in ("id", "prompt", "answer")}, ensure_ascii=False) + "\n" for r in rows)
    (a.out / "key.json").write_text(json.dumps({r["id"]: r["model"] for r in rows}, indent=1))
    print(f"done: {len(rows)} answers in {a.out}/  Please send the whole folder back.")


if __name__ == "__main__":
    main()
