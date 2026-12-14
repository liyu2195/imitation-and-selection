# Chain-of-thought math: prompt, final-answer parsing and numeric matching (Claude for Liang, 4 Dec 2026).
import re, json

PROMPT = ("Solve the following math problem step by step. At the end, write the final answer on its own line as "
          "\"The answer is N.\" where N is a number.\n\nProblem: {q}")
RATIONALIZE = ("Here is a math problem and its final answer. Write a clear step-by-step solution, in the style of a careful student, "
               "that arrives at exactly this final answer. Do not question or comment on the final answer. End with the line "
               "\"The answer is {a}.\"\n\nProblem: {q}\n\nFinal answer: {a}")

_NUM = r"[-+]?\$?\s*\d[\d,]*(?:\.\d+)?"

def norm_num(s):
    """canonical string for a number ('1,200.0' -> '1200', '0.50' -> '0.5'); None if not a number"""
    if s is None: return None
    t = str(s).strip().replace("$", "").replace(",", "").replace(" ", "").rstrip(".")
    try:
        v = float(t)
    except Exception:
        return None
    if v != v or abs(v) > 1e15: return None
    if abs(v - round(v)) < 1e-9: return str(int(round(v)))
    return ("%.6f" % v).rstrip("0").rstrip(".")

def parse_final(text):
    """final answer of a chain-of-thought reply: the last 'The answer is N', else '#### N', else \\boxed{N}, else the last number"""
    if not text: return None
    m = re.findall(r"[Tt]he (?:final )?answer is[:\s]*\**\s*(" + _NUM + ")", text)
    if m: return norm_num(m[-1])
    m = re.findall(r"####\s*(" + _NUM + ")", text)
    if m: return norm_num(m[-1])
    m = re.findall(r"\\boxed\{\s*(" + _NUM + r")\s*\}", text)
    if m: return norm_num(m[-1])
    m = re.findall(_NUM, text)
    return norm_num(m[-1]) if m else None

def same(a, b):
    if a is None or b is None: return False
    try:
        return abs(float(a) - float(b)) < 1e-6 * max(1.0, abs(float(b)))
    except Exception:
        return str(a).startswith("sig:") and str(a) == str(b)   # code task: behaviour signatures compared exactly

# Code task (5 Dec 2026): with COT_TASK=code every script uses the code prompt, and an answer is the program's behaviour signature on the
# row's probe calls (code_bench/sigrun.py, copied next to this file), written "sig:<sha1 of the signature>". Math is unchanged.
import os as _os
TASK = _os.environ.get("COT_TASK", "math")
CODE_PROMPT = "{q}\n\nReturn the complete function, with any imports it needs, in a single ```python code block."
if TASK == "code":
    PROMPT = CODE_PROMPT

def sig_hash(sig):
    import hashlib
    return "sig:" + hashlib.sha1(json.dumps(sig).encode()).hexdigest()[:16]

def _code_answer(args):
    import sigrun
    text, fn, probes = args
    return sig_hash(sigrun.signature(sigrun.prepare(text, fn), fn, probes))

def _code_answer_raw(args):   # (hash, per-probe outputs): evaluations keep the outputs for per-test analyses (5 Dec 2026)
    import sigrun
    text, fn, probes = args
    sig = sigrun.signature(sigrun.prepare(text, fn), fn, probes)
    return sig_hash(sig), sig

_POOL = None
def code_answers(texts, rows, workers=None):
    """signature hashes of replies; rows[i] holds fn and probes for texts[i]. Runs each program in its own sandboxed subprocess."""
    global _POOL
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as _mp
    if _POOL is None: _POOL = ProcessPoolExecutor(workers or _os.cpu_count() or 8, mp_context=_mp.get_context("spawn"))   # spawn: safe beside CUDA / vLLM
    return list(_POOL.map(_code_answer, [(t, r["fn"], r["probes"]) for t, r in zip(texts, rows)], chunksize=8))

def code_answers_raw(texts, rows, workers=None):
    """as code_answers, but returns (hash, per-probe outputs) for each reply."""
    code_answers([], [], workers)   # make the pool
    return list(_POOL.map(_code_answer_raw, [(t, r["fn"], r["probes"]) for t, r in zip(texts, rows)], chunksize=8))

def load_jsonl(p): return [json.loads(l) for l in open(p)]

def split_map(src):
    """device map for full fine-tuning on several GPUs (13 Dec 2026): the layers in equal runs over the GPUs, the embeddings on the
    first GPU, the final norm on the last, the output head on the last (on the first when it shares its weights with the embeddings)."""
    import torch
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(src); L = cfg.num_hidden_layers; n = torch.cuda.device_count()
    dm = {"model.embed_tokens": 0, "model.rotary_emb": 0, "model.norm": n - 1, "lm_head": 0 if getattr(cfg, "tie_word_embeddings", False) else n - 1}
    dm.update({"model.layers.%d" % i: i * n // L for i in range(L)})
    return dm
