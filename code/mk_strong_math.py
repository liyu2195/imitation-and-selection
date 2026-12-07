# Strong teachers on MATH (Claude for Liang Yue, 6 Dec 2026; forecasts/strong_math_forecast_2026-12-06.md): label files and the held-out
# analysis file for teachers that are stronger than their students. Teachers t7 = Qwen2.5-7B and tF = Phi-4-mini; students Qwen2.5-1.5B
# (q15) and Qwen2.5-3B (q3). Same rules as code/mk_strong.py (GSM8K): a teacher's label is the majority answer of its eight stored
# samples on the training problem, every wrong row is kept, and the wrong rows are split into halves A and B by a seeded shuffle; file a
# carries the wrong labels of half A and the truth elsewhere, file b the opposite. The eight samples are the model's stored untrained
# samples on the training problems (bucket math2/samples/<model>_r1.jsonl.gz: 8 samples, temperature 0.8, top-p 0.95, with text), copied
# to math2/strong/<T>_train.jsonl. Uses only the true answers, row ids, a fixed seed and the TEACHERS' samples.
#   python3 code/mk_strong_math.py labels    -> math2/labels_strong/{lab_<T>a,lab_<T>b,lab_gold}.jsonl, labels_meta.json and
#                                               math2/strong/sib_<T>.jsonl (the checked siblings of the teacher's wrong rows, to be voted on)
#   python3 code/mk_strong_math.py heldout   -> math2/labels_strong/heldout.jsonl from the teachers' 8 votes math2/strong/<T>_sib.jsonl
# A sibling is a teacher-error item when the teacher's majority answer over 8 votes is wrong (the analysis asks for >= 4 votes for it).
import collections, json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
SEED = 20261206
TEACHERS = {"t7": "Qwen2.5-7B", "tF": "Phi-4-mini"}
SRC, OUT = "math2/strong", "math2/labels_strong"
def load(p): return {x["idx"]: x for x in C.load_jsonl(p)}
def vote(answers):
    xs = [a for a in answers if a is not None]
    if not xs: return None, 0
    c = collections.Counter(xs); top = max(c.values()); return next(x for x in xs if c[x] == top), top

def labels():
    os.makedirs(OUT, exist_ok=True)
    train = C.load_jsonl("math2/labels/lab_gold.jsonl"); gold = {x["idx"]: x["gold"] for x in train}
    pool = [h for h in C.load_jsonl("math2/labels/heldout.jsonl") if h.get("parent") is not None]
    meta = {"seed": SEED, "N": len(train), "teacher_label": {}}
    with open(os.path.join(OUT, "lab_gold.jsonl"), "w") as f:
        for x in train: f.write(json.dumps(dict(idx=x["idx"], question=x["question"], label=x["gold"], gold=x["gold"], kind="gold")) + "\n")
    for T in TEACHERS:
        S = load(os.path.join(SRC, f"{T}_train.jsonl")); assert set(S) == set(gold) and all(len(S[i]["answers"]) == 8 for i in gold), T
        lab = {i: vote(S[i]["answers"])[0] for i in gold}
        wrong = sorted(i for i in gold if lab[i] is not None and not C.same(lab[i], gold[i]))
        rng = random.Random(f"{SEED}:math:{T}"); sh = wrong[:]; rng.shuffle(sh); A, Bh = set(sh[:len(sh) // 2]), set(sh[len(sh) // 2:])
        meta["teacher_label"][T] = {str(i): lab[i] for i in gold if lab[i] is not None}; meta[f"{T}_A"] = sorted(A); meta[f"{T}_B"] = sorted(Bh)
        for half, rows in (("a", A), ("b", Bh)):
            with open(os.path.join(OUT, f"lab_{T}{half}.jsonl"), "w") as f:
                for x in train:
                    w = x["idx"] in rows
                    f.write(json.dumps(dict(idx=x["idx"], question=x["question"], label=lab[x["idx"]] if w else x["gold"], gold=x["gold"], kind="wrong" if w else "gold")) + "\n")
        W = set(wrong); sib = [h for h in pool if h["parent"] in W]
        with open(os.path.join(SRC, f"sib_{T}.jsonl"), "w") as f:
            for h in sib: f.write(json.dumps(dict(idx=h["idx"], question=h["question"], gold=h["gold"], parent=h["parent"])) + "\n")
        acc1 = sum(C.same(a, gold[i]) for i in gold for a in S[i]["answers"]) / (8 * len(gold))
        print(f"{T} ({TEACHERS[T]}): wrong labels {len(wrong)} of {len(gold)} ({100 * len(wrong) / len(gold):.1f}%), halves {len(A)} / {len(Bh)}, "
              f"no label {sum(v is None for v in lab.values())}, single-sample accuracy {100 * acc1:.1f}%, wrong parents with checked siblings "
              f"{len({h['parent'] for h in sib})}, siblings to vote on {len(sib)}")
    json.dump(meta, open(os.path.join(OUT, "labels_meta.json"), "w"))

def heldout():
    meta = json.load(open(os.path.join(OUT, "labels_meta.json"))); held = {}
    pool = {h["idx"]: h for h in C.load_jsonl("math2/labels/heldout.jsonl") if h.get("parent") is not None}
    for T in TEACHERS:
        if not os.path.exists(os.path.join(SRC, f"{T}_sib.jsonl")): print(f"{T}: votes not in yet"); continue
        A = set(meta[f"{T}_A"]); Bh = set(meta[f"{T}_B"]); sib = load(os.path.join(SRC, f"{T}_sib.jsonl")); nerr = n4 = 0
        want = {json.loads(l)["idx"] for l in open(os.path.join(SRC, f"sib_{T}.jsonl"))}; assert set(sib) == want, (T, len(sib), len(want))
        for i, x in sib.items():
            p = pool[i]; assert p["parent"] in A or p["parent"] in Bh
            m, v = vote(x["answers"]); err = m is not None and v >= 3 and not C.same(m, p["gold"])
            h = held.setdefault(i, dict(idx=i, question=p["question"], gold=p["gold"], parent=p["parent"], t={}))
            h["t"][T] = dict(ans=m, n=v, err=bool(err), parent="A" if p["parent"] in A else "B"); nerr += bool(err); n4 += bool(err and v >= 4)
        print(f"{T}: siblings voted {len(sib)}, majority wrong with >= 3 votes {nerr}, teacher-error items (>= 4 votes) {n4} on "
              f"{len({pool[i]['parent'] for i in sib if held[i]['t'][T]['err'] and held[i]['t'][T]['n'] >= 4})} parents")
    with open(os.path.join(OUT, "heldout.jsonl"), "w") as f:
        for i in sorted(held): f.write(json.dumps(held[i]) + "\n")

if __name__ == "__main__":
    {"labels": labels, "heldout": heldout}[sys.argv[1]]()
