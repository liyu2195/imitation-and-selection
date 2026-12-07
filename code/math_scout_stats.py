# Error rates of candidate models on 1,000 MATH integer-answer training problems (Claude for Liang, 4 Dec 2026).
import collections, glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cot_common as C
data = {x["idx"]: x for x in C.load_jsonl(sys.argv[1])}
for p in sorted(glob.glob(os.path.join(sys.argv[2], "*.jsonl"))):
    S = C.load_jsonl(p); n = len(S); acc = wrong_maj = wrong5 = ended = 0; per_type = collections.Counter(); per_type_n = collections.Counter()
    for s in S:
        g = data[s["idx"]]["gold"]; votes = collections.Counter(a for a in s["answers"] if a is not None)
        acc += sum(C.same(a, g) for a in s["answers"]) / len(s["answers"]); ended += sum(f == "stop" for f in s["fins"]) / len(s["fins"])
        if votes:
            top, c = votes.most_common(1)[0]
            if not C.same(top, g):
                wrong_maj += 1; per_type[data[s["idx"]]["type"]] += 1
                if c >= 5: wrong5 += 1
        per_type_n[data[s["idx"]]["type"]] += 1
    print("%-45s n=%d sample-acc %.3f  wrong-majority %.3f  wrong>=5/8 %.3f  ended %.3f" % (os.path.basename(p)[:-6], n, acc / n, wrong_maj / n, wrong5 / n, ended / n))
