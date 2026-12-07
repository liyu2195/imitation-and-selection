# Crossover plans for the strong-teacher study on GSM8K (Claude for Liang, 6 Dec 2026; forecasts/strong_gsm_forecast_2026-12-06.md).
# One plan per student-teacher pair: full fine-tuning distillation and one-round rejection sampling on files a and b (four runs), derived
# from the plans behind Table 8's full fine-tuning rows (q15_tQa_dsftQfull, q15_tQa_rs1full) so that training and evaluation settings are
# the same (cot_sft.py --full 1 --lr 1e-5 --micro 4, 2 epochs, seed 0; greedy evaluation on training rows, test and held-out siblings).
# Differences: label, distillation and held-out files come from labels_strong/, the student's round-1 rollouts from out/strong/<student>/,
# and the trained whole model is deleted after its evaluations (the evaluations are what the analysis reads).
# The first teacher's plan of each student also scores the untrained student on the held-out siblings and trains the all-true rs1 twin
# (the student's rollouts kept by the true answers); every plan trains the all-true distillation twin of its teacher (dsft_gold<T>).
import sys
STUD = {"q05": "Qwen/Qwen2.5-0.5B-Instruct", "smol": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}
def block(tpl, old, st, T, h, suffix, model_dir, twin=False):
    """twin: the all-true twin of the learner (gold labels; for distillation the teacher's own correct reasoning, dsft_gold<T>)"""
    s = open(f"plans/{tpl}.sh").read(); new = (f"{st}_gold_{suffix}{T[1] if suffix == 'dsftfull' else ''}" if twin else f"{st}_{T}{h}_{suffix}"); assert s.count(old) >= 2
    LAB = "lab_gold" if twin else f"lab_{T}{h}"; DS = f"dsft_gold{T}" if twin else f"dsft_{T}{h}"
    s = s.replace(old, new).replace("M=Qwen/Qwen2.5-1.5B-Instruct", "M=" + STUD[st])
    a = "for x in lab_tQa.jsonl sft_tQa.jsonl; do gcloud storage cp -q $C/labels/$x $D/data/ > /dev/null 2>&1; done"; assert s.count(a) == 1
    s = s.replace(a, f"gcloud storage cp -q $C/labels_strong/{LAB}.jsonl $D/data/{LAB}.jsonl > /dev/null 2>&1")
    if suffix == "rs1full":
        i = s.index("gcloud storage cp -q $C/out/runs/q15_tQa_rs1/samples_r1.jsonl.gz"); j = s.index("\n", i)
        s = s[:i] + f"gcloud storage cp -q $C/out/strong/{st}/samples_r1.jsonl.gz $W/ > /dev/null 2>&1 && gunzip -f $W/samples_r1.jsonl.gz && echo reused round-1 rollouts of {st} || echo 'missing round-1 rollouts of {st}'" + s[j:]
        assert s.count("gzip -f $W/samples_r*.jsonl") == 1; s = s.replace("gzip -f $W/samples_r*.jsonl", "rm -f $W/samples_r*.jsonl")
    else:
        assert s.count("$C/labels/dsft_tQa.jsonl") == 1; s = s.replace("$C/labels/dsft_tQa.jsonl", f"$C/labels_strong/{DS}.jsonl").replace("dsft_tQa.jsonl", f"{DS}.jsonl")
    s = s.replace("lab_tQa.jsonl", f"{LAB}.jsonl")
    assert s.count("$C/labels/heldout.jsonl $D/data/") == 1 and s.count("DF=$D/data/heldout.jsonl") == 1
    s = s.replace("$C/labels/heldout.jsonl $D/data/", "$C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl").replace("DF=$D/data/heldout.jsonl", "DF=$D/data/heldout_strong.jsonl")
    assert s.count("gcloud storage cp -q -r $W/* $C/out/runs/$R/") == 1
    s = s.replace("gcloud storage cp -q -r $W/* $C/out/runs/$R/", f"rm -rf {model_dir}   # the whole model is not kept\ngcloud storage cp -q -r $W/* $C/out/runs/$R/")
    s = f"# run {new}: full fine-tuning, {'distillation' if suffix == 'dsftfull' else 'one-round rejection sampling'} of {st} on {'the all-true file (twin)' if twin else 'label file ' + T + h}\n" + s.split("\n", 1)[1]
    assert "tQ" not in s and "q15" not in s and "$C/labels/" not in s, new
    return "(\n" + s + "\n)\n"
def plan(st, T, base=False):
    out = f"# strong-teacher crossover, student {st} ({STUD[st].split('/')[-1]}), teacher {T}: full fine-tuning distillation and rs1 on files a and b (Claude for Liang, 6 Dec 2026)\n"
    if base:
        out += (f"(\ncd $D/code; W=$D/out/strong/{st}; mkdir -p $W\nfor w in $(seq 1 30); do gcloud storage cp -q $C/labels_strong/heldout.jsonl $D/data/heldout_strong.jsonl > /dev/null 2>&1 && break; sleep 30; done\n"
                f"timeout 3600 python cot_sample.py --model {STUD[st]} --data $D/data/heldout_strong.jsonl --n 1 --temperature 0 --out $W/heldout_greedy.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1\n"
                f"gcloud storage cp -q $W/heldout_greedy.jsonl $C/out/strong/{st}/ > /dev/null 2>&1 && echo uploaded untrained {st} on the held-out siblings\n)\n")
    for h in "ab": out += block("q15_tQa_dsftQfull", "q15_tQa_dsftQfull", st, T, h, "dsftfull", "$W/sft/adapter")
    for h in "ab": out += block("q15_tQa_rs1full", "q15_tQa_rs1full", st, T, h, "rs1full", "$W/r1/adapter")
    out += block("q15_tQa_dsftQfull", "q15_tQa_dsftQfull", st, T, "a", "dsftfull", "$W/sft/adapter", twin=True)        # all-true distillation twin for this teacher
    if base: out += block("q15_tQa_rs1full", "q15_tQa_rs1full", st, T, "a", "rs1full", "$W/r1/adapter", twin=True)   # all-true rs1 twin (one per student)
    open(f"plans/sx_{st}_{T}.sh", "w").write(out); return f"sx_{st}_{T}"
if __name__ == "__main__":
    ts = sys.argv[1].split(","); print([plan(st, T, base=(T == ts[0])) for st in STUD for T in ts])
