# In-the-wild tracer study W1 (Claude for Liang Yue, 12 Dec 2026). Runs on a VM.
# Public RL runs trained by others on one public file of labelled problems (agentica-org/DeepScaleR-Preview-Dataset, 40,315 rows), all from
# the same distilled start (deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B): DeepScaleR-1.5B-Preview and Nemotron-Research-Reasoning-Qwen-1.5B
# (ProRL v1 and v2). Some of the file's labels are wrong; each is a tracer with a known owner (the file).
# Subcommands
#   data      download the file, number its rows 0..N-1 in file order, draw the frozen random subset and the random control subset
#   verify    gpt-oss-120b answers each problem n times (openai-harmony format; only the final-channel message is read)
#   sample    a student model answers each problem n times (its own chat template, the DeepScaleR training prompt)
#   classify  every sample's answer is compared with the label, the checker's consensus answer and the start model's top other answer
#             (math_verify), giving per-problem counts (wild_counts.jsonl)
import argparse, collections, gzip, hashlib, json, multiprocessing, os, random, re, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor

PROMPT_STUDENT = "{q} Let's think step by step and output the final answer within \\boxed{{}}."   # DeepScaleR's training prompt
PROMPT_VERIFY = "Solve the following problem. Put your final answer in \\boxed{{}}.\n\n{q}"
FINAL_RE = re.compile(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|<\|call\|>|$)", re.S)

def log(*x): print(f"[{time.strftime('%H:%M:%S', time.gmtime())}]", *x, flush=True)

def last_boxed(s):
    """content of the last \\boxed{...} or \\fbox{...} in s (braces matched), else None"""
    if not s: return None
    best = -1
    for key in ("\\boxed", "\\fbox"):
        best = max(best, s.rfind(key))
    if best < 0: return None
    j = best + (6 if s.startswith("\\boxed", best) else 5)
    while j < len(s) and s[j] == " ": j += 1
    if j >= len(s) or s[j] != "{": return None
    d = 0
    for k in range(j, len(s)):
        if s[k] == "{": d += 1
        elif s[k] == "}":
            d -= 1
            if d == 0: return s[j + 1:k].strip() or None
    return None

def student_answer(text, finish):
    """the answer as DeepScaleR's reward reads it: the last boxed answer after </think>; none for a reply without </think>"""
    if text is None: return None
    if "</think>" in text: return last_boxed(text.split("</think>")[-1])
    return None

def upload(paths, dest):
    if not dest: return
    for p in paths:
        subprocess.run(["gcloud", "storage", "cp", "-q", p, dest.rstrip("/") + "/"], capture_output=True)

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

# ---------------------------------------------------------------- data
def cmd_data(a):
    from datasets import load_dataset
    ds = load_dataset("agentica-org/DeepScaleR-Preview-Dataset", split="train")
    rows = [{"idx": i, "problem": r["problem"], "answer": str(r["answer"])} for i, r in enumerate(ds)]
    with open("dsr_all.jsonl", "w") as f:
        for r in rows: f.write(json.dumps(r) + "\n")
    sub = sorted(random.Random(a.seed).sample(range(len(rows)), a.n_sub))
    ctrl = sorted(random.Random(a.seed + 1).sample(sub, a.n_ctrl))
    with open("dsr_sub.jsonl", "w") as f:
        for i in sub: f.write(json.dumps(rows[i]) + "\n")
    with open("dsr_ctrl.jsonl", "w") as f:
        for i in ctrl: f.write(json.dumps(rows[i]) + "\n")
    info = {"rows": len(rows), "columns": list(ds.column_names), "sha256_all": sha("dsr_all.jsonl"), "n_sub": len(sub), "n_ctrl": len(ctrl),
            "seed": a.seed, "sha256_sub": sha("dsr_sub.jsonl"), "sha256_ctrl": sha("dsr_ctrl.jsonl"),
            "dataset_fingerprint": getattr(ds, "_fingerprint", None)}
    json.dump(info, open("data_info.json", "w"), indent=1); log(json.dumps(info))

# ---------------------------------------------------------------- verify (gpt-oss)
def read_final(enc, x):
    from openai_harmony import Role
    if x.finish_reason != "stop": return None, "cut"
    try:
        msgs = enc.parse_messages_from_completion_tokens(list(x.token_ids), Role.ASSISTANT)
        fin = [m for m in msgs if getattr(m, "channel", None) == "final"]
        if fin: return "".join(getattr(t, "text", "") for t in fin[-1].content), "harmony"
    except Exception:
        pass
    m = FINAL_RE.findall(x.text or "")
    if m: return m[-1], "regex"
    return None, "nofinal"

def shard(rows, s):
    k, n = map(int, s.split("/"))
    return [r for j, r in enumerate(rows) if j % n == k]

def cmd_verify(a):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from openai_harmony import (load_harmony_encoding, HarmonyEncodingName, Conversation, Message, Role, SystemContent, ReasoningEffort)
    rows = [json.loads(l) for l in open(a.data)]
    if a.only:
        keep = set(json.load(open(a.only))); rows = [r for r in rows if r["idx"] in keep]
    rows = shard(rows, a.shard)
    enc = load_harmony_encoding(HarmonyEncodingName.HARMONY_GPT_OSS)
    t0 = time.time()
    llm = LLM(model=a.model, tensor_parallel_size=a.tp, max_model_len=a.max_len, gpu_memory_utilization=a.gpu_mem, seed=a.seed)
    log(f"loaded {a.model} (tp {a.tp}) in {time.time() - t0:.0f}s; {len(rows)} problems, shard {a.shard}")
    E = {"low": ReasoningEffort.LOW, "medium": ReasoningEffort.MEDIUM, "high": ReasoningEffort.HIGH}[a.effort]
    sysm = Message.from_role_and_content(Role.SYSTEM, SystemContent.new().with_reasoning_effort(E))
    sp = SamplingParams(n=a.n, temperature=1.0, top_p=1.0, max_tokens=a.cap, stop_token_ids=enc.stop_tokens_for_assistant_actions(),
                        seed=a.seed, skip_special_tokens=False, spaces_between_special_tokens=False)
    open(a.out, "w").close(); ntok = 0; tg = 0.0
    for c0 in range(0, len(rows), a.chunk):
        CC = rows[c0:c0 + a.chunk]
        P = [TokensPrompt(prompt_token_ids=enc.render_conversation_for_completion(
                 Conversation.from_messages([sysm, Message.from_role_and_content(Role.USER, PROMPT_VERIFY.format(q=r["problem"]))]),
                 Role.ASSISTANT)) for r in CC]
        t1 = time.time(); outs = llm.generate(P, sp, use_tqdm=False); tg += time.time() - t1
        with open(a.out, "a") as f:
            for r, o in zip(CC, outs):
                reads = [read_final(enc, x) for x in o.outputs]
                ans = [last_boxed(t) if t else None for t, _ in reads]
                nt = [len(x.token_ids) for x in o.outputs]; ntok += sum(nt)
                f.write(json.dumps({"idx": r["idx"], "ans": ans, "how": [h for _, h in reads],
                                    "finish": [x.finish_reason for x in o.outputs], "ntok": nt}) + "\n")
        log(f"{min(c0 + a.chunk, len(rows))}/{len(rows)} problems; {ntok / max(tg, 1):.0f} tok/s")
        upload([a.out], a.upload)
    log(f"verify done: {len(rows)} problems, {ntok} tokens, {tg:.0f}s generating")

# ---------------------------------------------------------------- sample (students)
def cmd_sample(a):
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from transformers import AutoTokenizer
    rows = [json.loads(l) for l in open(a.data)]
    if a.only:
        keep = set(json.load(open(a.only))); rows = [r for r in rows if r["idx"] in keep]
    if a.skip and os.path.exists(a.skip):
        done = {json.loads(l)["idx"] for l in open(a.skip)}; rows = [r for r in rows if r["idx"] not in done]
    rows = shard(rows, a.shard)
    rev = a.revision or None
    tok = AutoTokenizer.from_pretrained(a.model, revision=rev)
    t0 = time.time()
    llm = LLM(model=a.model, revision=rev, tokenizer_revision=rev, tensor_parallel_size=1, max_model_len=a.cap + 2048,
              gpu_memory_utilization=a.gpu_mem, seed=a.seed)
    log(f"loaded {a.model}@{rev} in {time.time() - t0:.0f}s; {len(rows)} problems, shard {a.shard}")
    sp = SamplingParams(n=a.n, temperature=a.temperature, top_p=a.top_p, max_tokens=a.cap, seed=a.seed)
    open(a.out, "a").close(); ntok = 0; tg = 0.0
    tf = gzip.open(a.out.replace(".jsonl", ".texts.jsonl.gz"), "at") if a.keep_text else None
    for c0 in range(0, len(rows), a.chunk):
        CC = rows[c0:c0 + a.chunk]
        P = [TokensPrompt(prompt_token_ids=tok(tok.apply_chat_template([{"role": "user", "content": PROMPT_STUDENT.format(q=r["problem"])}],
                                                                       tokenize=False, add_generation_prompt=True),
                                               add_special_tokens=False)["input_ids"]) for r in CC]
        t1 = time.time(); outs = llm.generate(P, sp, use_tqdm=False); tg += time.time() - t1
        with open(a.out, "a") as f:
            for r, o in zip(CC, outs):
                ans = [student_answer(x.text, x.finish_reason) for x in o.outputs]
                nt = [len(x.token_ids) for x in o.outputs]; ntok += sum(nt)
                f.write(json.dumps({"idx": r["idx"], "model": a.tag, "ans": ans, "finish": [x.finish_reason for x in o.outputs], "ntok": nt}) + "\n")
                if tf: tf.write(json.dumps({"idx": r["idx"], "model": a.tag, "texts": [x.text for x in o.outputs]}) + "\n")
        log(f"{a.tag}: {min(c0 + a.chunk, len(rows))}/{len(rows)} problems; {ntok / max(tg, 1):.0f} tok/s")
        upload([a.out], a.upload)
    if tf: tf.close(); upload([a.out.replace(".jsonl", ".texts.jsonl.gz")], a.upload)
    log(f"sample done {a.tag}: {len(rows)} problems, {ntok} tokens, {tg:.0f}s generating")

# ---------------------------------------------------------------- classify
_MV = None
def _p(s):
    from math_verify import parse, LatexExtractionConfig, ExprExtractionConfig
    return parse("\\boxed{" + s + "}", extraction_config=[LatexExtractionConfig(), ExprExtractionConfig()], parsing_timeout=3)

def eq(a, b):
    """math_verify equivalence of two answer strings (gold a, prediction b); exact string match counts too"""
    if a is None or b is None: return False
    if a.strip() == b.strip(): return True
    try:
        from math_verify import verify
        ga, pb = _p(a), _p(b)
        if not ga or not pb: return False
        return bool(verify(ga, pb, timeout_seconds=3))
    except Exception:
        return False

def clusters(answers):
    """greedy equivalence classes of non-empty answers: list of (representative, count), largest first"""
    reps = []
    for x in answers:
        if x is None: continue
        for c in reps:
            if eq(c[0], x): c[1] += 1; break
        else: reps.append([x, 1])
    return sorted(((r, n) for r, n in reps), key=lambda t: -t[1])

def classify_one(job):
    """job: (idx, label, verifier answers, {model: answers}, base tag) -> per-problem record"""
    idx, label, vans, M, base = job
    vl = [eq(label, x) for x in vans]
    vread = sum(x is not None for x in vans)
    others = clusters([x for x, m in zip(vans, vl) if x is not None and not m])
    V, vcount = (others[0] if others else (None, 0))
    rec = {"idx": idx, "label": label, "v_n": len(vans), "v_read": vread, "v_label": sum(vl), "V": V, "v_V": vcount,
           "v_clusters": [n for _, n in others][:6]}
    bans = M.get(base) or []
    T = None
    if bans:
        bo = clusters([x for x in bans if x is not None and not eq(label, x) and not (V is not None and eq(V, x))])
        T = bo[0][0] if bo else None
    rec["T"] = T
    for m, ans in M.items():
        rec[m] = {"n": len(ans), "none": sum(x is None for x in ans), "L": sum(eq(label, x) for x in ans),
                  "V": (sum(eq(V, x) for x in ans) if V is not None else None),
                  "T": (sum(eq(T, x) for x in ans) if T is not None else None)}
    return rec

def cmd_classify(a):
    data = {json.loads(l)["idx"]: json.loads(l) for l in open(a.data)}
    V = collections.defaultdict(list)
    for fn in a.verify.split(","):
        for l in open(fn):
            r = json.loads(l); V[r["idx"]] += r["ans"]
    M = collections.defaultdict(dict)
    for fn in a.samples.split(","):
        if not os.path.exists(fn): log(f"missing {fn}"); continue
        for l in open(fn):
            r = json.loads(l); M[r["idx"]].setdefault(r["model"], []).extend(r["ans"])
    ids = sorted(set(V) & set(M)) if a.need_samples else sorted(V)
    jobs = [(i, data[i]["answer"], V[i], dict(M.get(i, {})), a.base) for i in ids]
    log(f"classify {len(jobs)} problems on {a.workers} workers")
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex, open(a.out, "w") as f:
        for rec in ex.map(classify_one, jobs, chunksize=4): f.write(json.dumps(rec) + "\n")
    log(f"wrote {a.out}")

def cmd_flag(a):
    """stage-1 flags: problems where no checker sample gives the label (and at least one sample is readable); and the 2-of-2 agreements"""
    data = {json.loads(l)["idx"]: json.loads(l) for l in open(a.data)}
    V = collections.defaultdict(list)
    for fn in a.verify.split(","):
        for l in open(fn):
            r = json.loads(l); V[r["idx"]] += r["ans"]
    jobs = [(i, data[i]["answer"], V[i]) for i in sorted(V)]
    with ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context("spawn")) as ex:
        res = list(ex.map(_flag_one, jobs, chunksize=16))
    flag = [i for i, k, n in res if k == 0 and n > 0]
    agree = [i for i, k, n in res if k == len(V[i]) and k > 0]
    json.dump(flag, open(a.out_flag, "w")); json.dump(agree, open(a.out_agree, "w"))
    st = {"problems": len(res), "flagged": len(flag), "all_agree": len(agree), "unreadable": sum(n == 0 for _, _, n in res)}
    json.dump(st, open(a.out_flag.replace(".json", "_stats.json"), "w")); log(json.dumps(st))

def _flag_one(job):
    i, label, ans = job
    return i, sum(eq(label, x) for x in ans), sum(x is not None for x in ans)

def main():
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    d = sp.add_parser("data"); d.add_argument("--seed", type=int, default=20261212); d.add_argument("--n_sub", type=int, default=6000)
    d.add_argument("--n_ctrl", type=int, default=500)
    v = sp.add_parser("verify")
    for p in (v,):
        p.add_argument("--data", required=True); p.add_argument("--only", default=""); p.add_argument("--shard", default="0/1")
        p.add_argument("--model", default="openai/gpt-oss-120b"); p.add_argument("--tp", type=int, default=4); p.add_argument("--n", type=int, default=2)
        p.add_argument("--effort", default="medium"); p.add_argument("--cap", type=int, default=16384); p.add_argument("--max_len", type=int, default=20480)
        p.add_argument("--gpu_mem", type=float, default=0.90); p.add_argument("--chunk", type=int, default=500); p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", required=True); p.add_argument("--upload", default="")
    s = sp.add_parser("sample")
    s.add_argument("--data", required=True); s.add_argument("--only", default=""); s.add_argument("--skip", default=""); s.add_argument("--shard", default="0/1")
    s.add_argument("--model", required=True); s.add_argument("--revision", default=""); s.add_argument("--tag", required=True)
    s.add_argument("--n", type=int, default=16); s.add_argument("--temperature", type=float, default=0.6); s.add_argument("--top_p", type=float, default=0.95)
    s.add_argument("--cap", type=int, default=16384); s.add_argument("--gpu_mem", type=float, default=0.92); s.add_argument("--chunk", type=int, default=150)
    s.add_argument("--seed", type=int, default=0); s.add_argument("--keep_text", type=int, default=1)
    s.add_argument("--out", required=True); s.add_argument("--upload", default="")
    c = sp.add_parser("classify")
    c.add_argument("--data", required=True); c.add_argument("--verify", required=True); c.add_argument("--samples", required=True)
    c.add_argument("--base", default="base"); c.add_argument("--need_samples", type=int, default=1)
    c.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 4)); c.add_argument("--out", required=True)
    f = sp.add_parser("flag")
    f.add_argument("--data", required=True); f.add_argument("--verify", required=True)
    f.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 8) - 4))
    f.add_argument("--out_flag", required=True); f.add_argument("--out_agree", required=True)
    a = ap.parse_args()
    {"data": cmd_data, "verify": cmd_verify, "sample": cmd_sample, "classify": cmd_classify, "flag": cmd_flag}[a.cmd](a)

if __name__ == "__main__":
    main()
