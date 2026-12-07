# All-true twins for the strong coder teacher's arm on the code benchmark (Claude for Liang, 6 Dec 2026; forecast addendum 7):
#   c_<st>_gold_dsftC : distillation of dsft_goldtC.jsonl (the coder teacher's own correct program on every row), evaluated on
#                       heldout_C.jsonl like the tCa / tCb runs;
#   cevalC_<st>       : greedy answers on heldout_C.jsonl from stored all-true adapters (RL all-or-nothing step 150, one round of
#                       rejection sampling), written as eval_end_heldoutC.jsonl in each run's own folder; inference only;
#   cG_<st>           : queue plan, the evaluations first and then the distillation run.
import code_plans as CP
def gold_dsftC(st):
    name, s = CP.code_plan(st, "gold", "dsftQ")
    assert s.count("dsft_goldtQ") == 2 and s.count("heldout.jsonl") == 2, (s.count("dsft_goldtQ"), s.count("heldout.jsonl"))
    s = s.replace("dsft_goldtQ", "dsft_goldtC").replace("dsftQ", "dsftC").replace("heldout.jsonl", "heldout_C.jsonl")
    assert f"R={st}_gold_dsftC" in s and "tQ" not in s
    return f"c_{st}_gold_dsftC", s
def evalC(st, runs):
    s = (f"# code benchmark: stored all-true adapters of {st} on heldout_C.jsonl (Claude for Liang, 6 Dec 2026)\n"
         f"cd $D/code; M={CP.MODELS[st]}; export COT_TASK=code; mkdir -p $D/cdata\n"
         "for w in $(seq 1 30); do gcloud storage cp -q $C/code/labels/heldout_C.jsonl $D/cdata/ > /dev/null 2>&1 && break; sleep 30; done\n")
    for run, sub in runs:
        s += (f"R={run}; W=$D/out/cevalC/$R; mkdir -p $W/ad\n"
              "if gcloud storage ls $C/code/out/runs/$R/eval_end_heldoutC.jsonl > /dev/null 2>&1; then echo \"$R heldoutC already done\"; else\n"
              f"  gcloud storage cp -q -r \"$C/code/out/runs/$R/{sub}/*\" $W/ad/ > /dev/null 2>&1\n"
              "  [ -s $W/ad/adapter_config.json ] && timeout 3600 python cot_sample.py --max_tokens 1024 --max_model_len 3072 --model $M --lora $W/ad"
              " --data $D/cdata/heldout_C.jsonl --n 1 --temperature 0 --out $W/eval_end_heldoutC.jsonl --keep_text 1 2>&1 | grep -v -i warn | tail -1\n"
              "  [ -s $W/eval_end_heldoutC.jsonl ] && gcloud storage cp -q $W/eval_end_heldoutC.jsonl $C/code/out/runs/$R/eval_end_heldoutC.jsonl > /dev/null 2>&1 && echo \"$R heldoutC uploaded\"\nfi\n")
    return f"cevalC_{st}", s
if __name__ == "__main__":
    RUNS = {"q15": [("q15_gold_grpo2_lr1e-4b0", "grpo/ck150"), ("q15_gold_rs1", "r1/adapter")],
            "q3": [("q3_gold_grpo2_lr1e-4b0", "grpo/ck150"), ("q3_gold_rs3", "r1/adapter")]}
    for st in ("q15", "q3"):
        n1, s1 = evalC(st, RUNS[st]); open(f"plans/{n1}.sh", "w").write(s1)
        n2, s2 = gold_dsftC(st); open(f"plans/{n2}.sh", "w").write(s2)
        q = (f"# code benchmark, all-true twins of the strong-teacher arm for {st} (Claude for Liang, 6 Dec 2026): evaluations, then distillation\n"
             f"for R in {n1} {n2}; do\n  gcloud storage cp -q $C/plans/$R.sh $D/sub_$R.sh > /dev/null 2>&1 && bash $D/sub_$R.sh || echo \"$R plan missing\"\ndone\n")
        open(f"plans/cG_{st}.sh", "w").write(q); print(f"cG_{st}", n1, n2)
