# Held-out siblings (Claude for Liang, 4 Dec 2026): for each training problem, a strong model writes K new versions with the same story
# and solution steps but new numbers, each with a Python program that computes its answer. A version is kept when its program runs
# (5 s limit) and returns a number, and the same model, solving the new problem step by step from scratch (greedy), reaches that number.
# Selection by the teachers happens later, from teacher samples alone; no student is involved here.
import argparse, json, os, re, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

GEN = ("Here is a grade-school math word problem and its worked solution.\n\nProblem: {q}\n\nSolution: {s}\n\n"
       "Write {k} new versions of this problem. Each version must keep the same story, the same roles of the quantities and the same "
       "solution steps, but use different numbers, chosen so that every intermediate result and the final answer are whole numbers of a "
       "realistic size. For each version also write a Python function solve() that computes its final answer from the numbers in the "
       "new problem. Reply with a JSON list only, no other text, in the form "
       "[{{\"problem\": \"...\", \"program\": \"def solve():\\n    ...\\n    return answer\"}}]")

GEN_MATH = ("Here is a competition mathematics problem and its worked solution.\n\nProblem: {q}\n\nSolution: {s}\n\n"
       "Write {k} new versions of this problem. Each version must keep the same mathematical structure and the same solution method, "
       "but change the given numbers so that the final answer is a different integer. For each version also write a Python function "
       "solve() that computes the version's final integer answer from its given values, using only the Python standard library "
       "(math, fractions and itertools are allowed). Reply with a JSON list only, no other text, in the form "
       "[{{\"problem\": \"...\", \"program\": \"def solve():\\n    ...\\n    return answer\"}}]")

def run_prog(src):
    code = src + "\n\nimport json\nprint(json.dumps(solve()))\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f: f.write(code); fn = f.name
    try:
        out = subprocess.run([sys.executable, "-I", fn], capture_output=True, text=True, timeout=5)
        return C.norm_num(json.loads(out.stdout.strip().splitlines()[-1])) if out.returncode == 0 and out.stdout.strip() else None
    except Exception:
        return None
    finally:
        os.unlink(fn)

def parse_list(text):
    t = text.strip()
    m = re.search(r"\[\s*\{.*\}\s*\]", t, re.S)
    if not m: return []
    try:
        v = json.loads(m.group(0))
        return [x for x in v if isinstance(x, dict) and isinstance(x.get("problem"), str) and isinstance(x.get("program"), str)]
    except Exception:
        return []

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data", required=True); ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--k", type=int, default=3); ap.add_argument("--shard", default="0/1")
    ap.add_argument("--gpu_mem", type=float, default=0.92); ap.add_argument("--max_model_len", type=int, default=3072)
    ap.add_argument("--domain", default="gsm", choices=["gsm", "math"]); ap.add_argument("--check_tokens", type=int, default=700)
    a = ap.parse_args()
    G = GEN_MATH if a.domain == "math" else GEN
    from vllm import LLM, SamplingParams
    si, sn = map(int, a.shard.split("/"))
    rows = [r for j, r in enumerate(C.load_jsonl(a.data)) if j % sn == si]
    sol = {int(json.loads(l)["idx"]): json.loads(l).get("solution", "") for l in open(a.raw)} if os.path.exists(a.raw) else {}
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, seed=0)
    t0 = time.time()
    msgs = [[{"role": "user", "content": G.format(q=r["question"], s=sol.get(r["idx"], "(not given)"), k=a.k)}] for r in rows]
    outs = llm.chat(msgs, SamplingParams(n=1, temperature=0.7, top_p=0.95, max_tokens=1800, seed=0), use_tqdm=False)
    cands = []
    for r, o in zip(rows, outs):
        for j, v in enumerate(parse_list(o.outputs[0].text)[:a.k]):
            g = run_prog(v["program"])
            if g is not None and abs(float(g)) < 1e9 and (a.domain == "gsm" or float(g) == int(float(g))):
                cands.append(dict(sid=f"{r['idx']}_{j}", parent=r["idx"], question=v["problem"].strip(), gold=g, program=v["program"]))
    print(f"{len(rows)} parents -> {len(cands)} programs that ran, {time.time() - t0:.0f}s", flush=True)
    msgs = [[{"role": "user", "content": C.PROMPT.format(q=c["question"])}] for c in cands]
    outs = llm.chat(msgs, SamplingParams(n=1, temperature=0.0, max_tokens=a.check_tokens), use_tqdm=False, chat_template_kwargs={"enable_thinking": False})
    kept = 0
    with open(a.out + ".tmp", "w") as f:
        for c, o in zip(cands, outs):
            c["check"] = C.parse_final(o.outputs[0].text); c["checked"] = C.same(c["check"], c["gold"]); kept += c["checked"]
            f.write(json.dumps(c) + "\n")
    os.replace(a.out + ".tmp", a.out)
    print(f"checked by an independent solve: {kept} of {len(cands)}; {time.time() - t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
