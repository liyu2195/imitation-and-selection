# Check a merged model against its base + LoRA adapter on teacher-forced text (Claude for Liang, 10 Dec 2026; multi-stage order arm).
# For the first --n reference solutions of a GSM8K training file, runs both models (bfloat16, GPU) on prompt + solution and compares
# the log-probability of every solution token and the argmax next token. Passes when the mean absolute log-probability difference is
# <= --max_dlogp and the argmax tokens agree on >= --min_agree of positions. Writes a JSON summary; exit code 0 if it passes, 3 if not.
import argparse, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--adapter", required=True); ap.add_argument("--merged", required=True)
    ap.add_argument("--data", required=True, help="rows with idx and question (e.g. lab_gold.jsonl)"); ap.add_argument("--sol", required=True, help="rows with idx and solution (gsm_train_sol.jsonl)"); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--max_dlogp", type=float, default=0.05); ap.add_argument("--min_agree", type=float, default=0.98)
    a = ap.parse_args()
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.base)
    sol = {str(r["idx"]): r["solution"] for r in C.load_jsonl(a.sol) if r.get("solution")}
    rows = [dict(r, solution=sol[str(r["idx"])]) for r in C.load_jsonl(a.data) if str(r["idx"]) in sol][:a.n]
    def seqs():
        for r in rows:
            p = tok.apply_chat_template([{"role": "user", "content": C.PROMPT.format(q=r["question"])}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            s = r.get("solution") or r.get("answer")
            pi = tok(p, add_special_tokens=False)["input_ids"]; si = tok(s, add_special_tokens=False)["input_ids"]
            yield pi, si
    def run(model):
        out = []
        with torch.no_grad():
            for pi, si in seqs():
                ids = torch.tensor([pi + si]).cuda(); lg = model(ids).logits[0, len(pi) - 1:-1].float()
                lp = torch.log_softmax(lg, -1); tgt = torch.tensor(si).cuda()
                out.append((lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu(), lg.argmax(-1).cpu()))
        return out
    m1 = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.bfloat16).cuda(), a.adapter).eval()
    r1 = run(m1); del m1; torch.cuda.empty_cache()
    m2 = AutoModelForCausalLM.from_pretrained(a.merged, dtype=torch.bfloat16).cuda().eval()
    r2 = run(m2)
    d = torch.cat([(x[0] - y[0]).abs() for x, y in zip(r1, r2)]); ag = torch.cat([(x[1] == y[1]).float() for x, y in zip(r1, r2)])
    res = {"sequences": len(r1), "tokens": int(d.numel()), "mean_abs_dlogp": float(d.mean()), "max_abs_dlogp": float(d.max()),
           "argmax_agree": float(ag.mean()), "max_dlogp_bar": a.max_dlogp, "min_agree_bar": a.min_agree}
    res["pass"] = res["mean_abs_dlogp"] <= a.max_dlogp and res["argmax_agree"] >= a.min_agree
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res), flush=True)
    sys.exit(0 if res["pass"] else 3)

if __name__ == "__main__":
    main()
