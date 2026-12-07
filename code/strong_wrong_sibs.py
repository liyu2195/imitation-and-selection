# Strong-teacher screen on GSM8K (Claude for Liang Yue, 6 Dec 2026): the pool siblings whose parent carries a wrong teacher label.
# A parent is wrong when the most frequent of the teacher's 8 answers (ties: the answer seen first, as in mk_labels.py) differs from the
# true answer. Only these siblings can enter the crossover: a right parent has the same label in both files.
# Usage: python strong_wrong_sibs.py <teacher train samples> <gsm_train.jsonl> <sib_pool.jsonl> <out.jsonl>
import collections, json, sys
import cot_common as C
def majority(answers):
    xs = [a for a in answers if a is not None]
    if not xs: return None
    cnt = collections.Counter(xs); top = max(cnt.values()); return next(a for a in xs if cnt[a] == top)
S, T, P, O = sys.argv[1:5]
gold = {x["idx"]: x["gold"] for x in C.load_jsonl(T)}
wrong = {x["idx"] for x in C.load_jsonl(S) if majority(x["answers"]) is not None and not C.same(majority(x["answers"]), gold[x["idx"]])}
rows = [x for x in C.load_jsonl(P) if x["parent"] in wrong]
with open(O, "w") as f:
    for x in rows: f.write(json.dumps(x) + "\n")
print(f"wrong parents {len(wrong)} of {len(gold)}; their pool siblings {len(rows)}", flush=True)
