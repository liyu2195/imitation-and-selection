# Strong teachers on GSM8K (Claude for Liang Yue, 6 Dec 2026): label files, held-out siblings and the Phase 0 screen
# (forecasts/strong_gsm_forecast_2026-12-06.md). Uses only the true answers, row ids, a fixed seed and the TEACHERS' samples for the files;
# the screen also reads the untrained students' 16 tries and greedy test answers. Same rules as mk_labels.py / mk_heldout.py except that a
# teacher keeps all its wrong rows (halves A and B by a seeded split, no thinning to a common count).
#   python3 code/mk_strong.py --teachers tP,tL,tG --students q05,smol --src out/strong --outdir labels_strong
# Writes <outdir>/lab_<T>a.jsonl, lab_<T>b.jsonl, labels_meta.json, heldout.jsonl, strong_screen.json.
import argparse, collections, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
SEED = 20261206
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}
def vote(answers):
    xs = [a for a in answers if a is not None]
    if not xs: return None, 0
    c = collections.Counter(xs); top = max(c.values()); return next(x for x in xs if c[x] == top), top
def a1(x): return (x.get("answers") or [None])[0] if x else None
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--teachers", required=True); ap.add_argument("--students", required=True)
    ap.add_argument("--src", default="out/strong"); ap.add_argument("--outdir", default="labels_strong"); ap.add_argument("--min_votes", type=int, default=4)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True); TS = a.teachers.split(","); SS = a.students.split(",")
    train = C.load_jsonl("data/gsm_train.jsonl"); gold = {x["idx"]: x["gold"] for x in train}
    tgold = {x["idx"]: x["gold"] for x in C.load_jsonl("data/gsm_test.jsonl")}; pool = load("data/sib_pool.jsonl")
    meta = {"seed": SEED, "N": len(train), "teacher_label": {}}; scr = {"teachers": {}, "students": {}, "pairs": {}}; held = {}
    for T in TS:
        d = os.path.join(a.src, T); S = load(os.path.join(d, f"{T}_train.jsonl")); lab = {i: vote(S[i]["answers"])[0] for i in gold}
        wrong = sorted(i for i in gold if lab[i] is not None and not C.same(lab[i], gold[i]))
        rng = random.Random(f"{SEED}:{T}"); sh = wrong[:]; rng.shuffle(sh); A, Bh = set(sh[:len(sh) // 2]), set(sh[len(sh) // 2:])
        meta["teacher_label"][T] = {str(i): lab[i] for i in gold if lab[i] is not None}; meta[f"{T}_A"] = sorted(A); meta[f"{T}_B"] = sorted(Bh)
        for half, rows in (("a", A), ("b", Bh)):
            with open(os.path.join(a.outdir, f"lab_{T}{half}.jsonl"), "w") as f:
                for x in train:
                    w = x["idx"] in rows
                    f.write(json.dumps(dict(idx=x["idx"], question=x["question"], label=lab[x["idx"]] if w else x["gold"], gold=x["gold"], kind="wrong" if w else "gold")) + "\n")
        te = load(os.path.join(d, f"{T}_test.jsonl")); tg = load(os.path.join(d, f"{T}_test_greedy.jsonl"))
        tr_err = len(wrong) / len(gold); te_err = sum(1 for i in te if not C.same(vote(te[i]["answers"])[0], tgold[i])) / len(te)
        sib = load(os.path.join(d, f"{T}_sib.jsonl")); nerr = 0
        for i, x in sib.items():
            p = pool[i]; m, v = vote(x["answers"]); err = m is not None and v >= 3 and not C.same(m, p["gold"])
            h = held.setdefault(i, dict(idx=i, question=p["question"], gold=p["gold"], parent=p["parent"], t={}))
            h["t"][T] = dict(ans=m, n=v, err=bool(err), parent="A" if p["parent"] in A else "B"); nerr += bool(err and v >= a.min_votes)
        scr["teachers"][T] = dict(wrong_train=len(wrong), train_err_maj8=round(tr_err, 4), test_err_maj8=round(te_err, 4), parity=round(tr_err / te_err, 3),
                                  test_acc_greedy=round(sum(C.same(a1(tg[i]), tgold[i]) for i in tg) / len(tg), 4), pool_siblings_of_wrong_parents=len(sib),
                                  teacher_error_siblings=nerr, P1=bool(tr_err >= 0.5 * te_err))
    json.dump(meta, open(os.path.join(a.outdir, "labels_meta.json"), "w"))
    with open(os.path.join(a.outdir, "heldout.jsonl"), "w") as f:
        for i in sorted(held): f.write(json.dumps(held[i]) + "\n")
    H = {}
    for st in SS:
        d = os.path.join(a.src, st); H[st] = load(os.path.join(d, f"{st}_train16.jsonl")); tg = load(os.path.join(d, f"{st}_test_greedy.jsonl"))
        scr["students"][st] = dict(test_acc_greedy=round(sum(C.same(a1(tg[i]), tgold[i]) for i in tg) / len(tg), 4), tries=len(next(iter(H[st].values()))["answers"]))
    for T in TS:
        for st in SS:
            al, sh_ = [], []
            for h in held.values():
                t = h["t"].get(T)
                if not t or not t["err"] or t["n"] < a.min_votes: continue
                lb = meta["teacher_label"][T].get(str(h["parent"])); Hs = H[st].get(h["parent"])
                if lb is None or Hs is None: continue
                (sh_ if any(C.same(y, lb) for y in Hs["answers"]) else al).append(h["parent"])
            gap = scr["teachers"][T]["test_acc_greedy"] - scr["students"][st]["test_acc_greedy"]
            scr["pairs"][f"{st}:{T}"] = dict(alien_items=len(al), alien_parents=len(set(al)), reachable_items=len(sh_), reachable_parents=len(set(sh_)),
                                             teacher_minus_student_test=round(gap, 4), P2=bool(gap >= 0.10), _alien=al)
    def pooled(ts):
        n = 0; cl = set()
        for k, v in scr["pairs"].items():
            st, T = k.split(":")
            if T in ts and v["P2"]: n += v["alien_items"]; cl |= {(T, p) for p in v["_alien"]}
        if not n: return dict(n=0)
        m = n / len(cl); D = (1 + (m - 1) * 0.3) / (1 + 0.31 * 0.3); Hh = 8.0 * math.sqrt(265 / n) * math.sqrt(D)
        return dict(teachers=sorted(ts), n=n, clusters=len(cl), m=round(m, 3), D=round(D, 3), H=round(Hh, 2), H_items_only=round(8.0 * math.sqrt(265 / n), 2))
    ok = [T for T in TS if scr["teachers"][T]["P1"]]; scr["pool_passing_P1"] = pooled(ok); scr["pool_all"] = pooled(TS)
    scr["P3"] = bool(len(ok) >= 2 and scr["pool_passing_P1"].get("H", 99) <= 6.5)
    for v in scr["pairs"].values(): v.pop("_alien")
    json.dump(scr, open(os.path.join(a.outdir, "strong_screen.json"), "w"), indent=1); print(json.dumps(scr, indent=1))
if __name__ == "__main__":
    main()
