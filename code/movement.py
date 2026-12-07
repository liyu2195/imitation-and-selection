# How far training moved a student, on one ruler for every learner (Claude for Liang, 4 Dec 2026).
# Fixed texts: the untrained student's greedy reply to a fixed set of problems (mk_move_set.py; replies from cot_sample.py, n 1,
# temperature 0). For each adapter, teacher-forced on the same prompt + reply tokens: per reply token, KL(trained || untrained) of the
# next-token distributions, and the change in the reply token's log-probability. Reported overall and per group of the set (wrong rows
# by half and by whether the untrained student says the label, rows right in every file, held-out siblings). One model load; each adapter
# is loaded by name, measured with the adapter on and off on the same weights, then deleted. Resumable: names already in --out are skipped.
import argparse, collections, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True); ap.add_argument("--set", required=True, help="jsonl {idx, question, group}")
    ap.add_argument("--replies", required=True, help="cot_sample.py output on --set (n 1, temperature 0, keep_text 1)")
    ap.add_argument("--adapters", required=True, help="text file: name<TAB>adapter dir per line")
    ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=4); ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="bfloat16")
    a = ap.parse_args()
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    from peft import PeftModel
    S = {r["idx"]: r for r in C.load_jsonl(a.set)}; R = {r["idx"]: r for r in C.load_jsonl(a.replies)}
    items = [(i, S[i]["question"], R[i]["texts"][0], S[i]["group"]) for i in S if i in R and R[i].get("texts")]
    tok = AutoTokenizer.from_pretrained(a.student)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    seqs = []
    for i, q, reply, g in items:   # prompt exactly as in sampling; reply tokens are the positions scored
        p = tok.apply_chat_template([{"role": "user", "content": C.PROMPT.format(q=q)}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        pid = tok(p, add_special_tokens=False)["input_ids"]; rid = tok(reply, add_special_tokens=False)["input_ids"]
        if not rid: continue
        seqs.append((i, g, pid + rid, len(pid)))
    done = set()
    if os.path.exists(a.out): done = {json.loads(l)["name"] for l in open(a.out) if l.strip()}
    todo = [l.rstrip("\n").split("\t") for l in open(a.adapters) if l.strip() and not l.startswith("#")]
    todo = [(n, p) for n, p in todo if n not in done]
    if not todo: print("nothing to do"); return
    dt = getattr(torch, a.dtype)
    base = AutoModelForCausalLM.from_pretrained(a.student, dtype=dt).to(a.device); base.eval()
    model = None
    for name, path in todo:
        if not os.path.exists(os.path.join(path, "adapter_config.json")): print("missing adapter", name, path, flush=True); continue
        t0 = time.time()
        if model is None: model = PeftModel.from_pretrained(base, path, adapter_name=name)
        else: model.load_adapter(path, adapter_name=name)
        model.set_adapter(name); model.eval()
        kl = collections.defaultdict(float); dl = collections.defaultdict(float); nt = collections.defaultdict(int)
        with torch.no_grad():
            for b in range(0, len(seqs), a.batch):
                chunk = seqs[b:b + a.batch]; L = max(len(s[2]) for s in chunk)
                ids = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long); att = torch.zeros((len(chunk), L), dtype=torch.long)
                for k, (_, _, s, _) in enumerate(chunk): ids[k, :len(s)] = torch.tensor(s); att[k, :len(s)] = 1
                ids, att = ids.to(a.device), att.to(a.device)
                lon = model(input_ids=ids, attention_mask=att).logits.float().log_softmax(-1)
                with model.disable_adapter():
                    loff = model(input_ids=ids, attention_mask=att).logits.float().log_softmax(-1)
                for k, (_, g, s, pl) in enumerate(chunk):
                    pos = torch.arange(pl - 1, len(s) - 1, device=a.device)   # logits at t predict token t+1 (reply tokens only)
                    tgt = ids[k, pos + 1]
                    on, off = lon[k, pos], loff[k, pos]
                    klt = (on.exp() * (on - off)).sum(-1)
                    dlt = on.gather(-1, tgt[:, None])[:, 0] - off.gather(-1, tgt[:, None])[:, 0]
                    for grp in (g, "all"):
                        kl[grp] += float(klt.sum()); dl[grp] += float(dlt.sum()); nt[grp] += len(pos)
                del lon, loff
        rec = dict(name=name, adapter=path, n_tokens=dict(nt), kl_per_token={g: kl[g] / nt[g] for g in nt},
                   dlogp_per_token={g: dl[g] / nt[g] for g in nt}, seconds=round(time.time() - t0, 1))
        with open(a.out, "a") as f: f.write(json.dumps(rec) + "\n")
        print(name, "KL/token %.5f" % rec["kl_per_token"]["all"], "dlogp/token %+.4f" % rec["dlogp_per_token"]["all"], f"{rec['seconds']}s", flush=True)
        model.delete_adapter(name)

if __name__ == "__main__":
    main()
