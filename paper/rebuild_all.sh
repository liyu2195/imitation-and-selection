#!/bin/bash
# Rebuild every number, table and figure of "What Verified RL Cannot See" (arXiv v2) from the stored outputs.
# Run from the repository root after extracting artifacts.tar.gz there:  bash paper/rebuild_all.sh
# CPU only, no model. Needs numpy, sympy and matplotlib; pdflatex for the PDF.
#   1. pooled analyses of the randomized panel (GSM8K, MATH, code): paper/res/gsm_*.json, m2_*.json, code_*.json, prop1.json, compute.json
#   2. pooled analyses of the distill-then-RL runs, the exact values of Table 1 and the trace-level tables: paper/res/e10_*.json,
#      e5a_*.json, ms_*.json, scar_*.json, pipe_table.json, gate_pred_v28.json, numaudit_exact.json, trace_k*.json; and the
#      checks of the theorems (paper/v2/theory/verify_gate.json)
#   3. macros, tables and figures: paper/nums.tex, paper/v2/nums_*.tex, paper/tab_*.tex, paper/v2/*tab*.tex, paper/figs/*.pdf
#   4. paper/main.pdf
# Read as stored, not recomputed here: the result files of the public-checkpoint study (wild/*/*.json; their scripts are in wild/),
# and paper/res/e5a_summary.json and wild_uptake_split.json (the rollout trace of Figure 1a and the public uptake by answer format).
set -e
export MPLBACKEND=Agg
P="python3 code"
# ---- 1
bash paper/rebuild_stats.sh                                                   # crossover differences, inheritance and correction
$P/paper_awaken.py --specs paper/specs/gsm_awaken.json --out paper/res/gsm_awaken.json > /dev/null
$P/paper_awaken.py --specs paper/specs/gsm_awaken_kl.json --out paper/res/gsm_awaken_kl.json > /dev/null
$P/paper_awaken.py --specs paper/specs/gsm_awaken_nostd.json --out paper/res/gsm_awaken_nostd.json > /dev/null
$P/paper_awaken.py --bench math2 --specs paper/specs/m2_awaken.json --out paper/res/m2_awaken.json > /dev/null
$P/paper_curves.py --out paper/res/gsm_curves.json > /dev/null                # RL difference and test accuracy along steps
$P/paper_test.py --out paper/res/gsm_test.json > /dev/null                    # GSM8K test accuracy
$P/paper_train.py --out paper/res/gsm_train.json > /dev/null                  # training rows and reachability prediction
$P/paper_placebo.py --out paper/res/gsm_placebo.json > /dev/null              # placebo files
$P/paper_teacher.py --out paper/res/gsm_teacher_wake.json > /dev/null         # waking by teacher
$P/train_vs_sib.py --out paper/res/gsm_train_vs_sib.json > /dev/null          # training problem versus its siblings
$P/analyze_clean_runs.py --root res/runs --labels labels --out paper/res/gsm_audits_raw.json > /dev/null   # relabeling audits
$P/paper_cross.py --out paper/res/gsm_cross_student.json > /dev/null         # the same wrong label across students
$P/paper_firsthit.py --out paper/res/gsm_firsthit.json > /dev/null           # when alien labels are first sampled
$P/paper_dropped.py --out paper/res/gsm_dropped.json > /dev/null             # wrong label, removed row, true label
$P/paper_math.py --out paper/res/m2_facts.json > /dev/null                    # MATH teachers, siblings, on-row and test accuracy
$P/paper_audit_held.py --out paper/res/gsm_audits_held_ci.json > /dev/null   # held-out audit rows: intervals over parents
$P/paper_audit_budget.py --out paper/res/gsm_audit_budget.json > /dev/null   # audits at 5%, 10%, 20% budgets and admitted rows, from stored runs
$P/paper_checks.py --specs paper/specs/gsm_main.json --main paper/res/gsm_main.json --out paper/res/gsm_checks.json > /dev/null   # bins with fixed effects, odds ratios, two-way bootstrap
$P/paper_awaken_twin.py --specs paper/specs/gsm_awaken.json --out paper/res/gsm_awaken_twin.json > /dev/null   # alien parents sorted by the unexposed run's rollouts
for s in gsm_strong gsm_strong_smol gsm_strong_q05; do                       # strong teachers on GSM8K (Appendix D)
  $P/paper_stats.py --bench gsmS --specs paper/specs/$s.json --B 1000 --untrained greedy --out paper/res/$s.json > /dev/null
done
$P/paper_strong_gsm.py --out paper/res/gsm_strong_t1.json > /dev/null
$P/paper_compute.py --out paper/res/compute.json > /dev/null                  # stored runs and logged training time
$P/paper_prop1.py --out paper/res/prop1.json > /dev/null                     # Proposition 1 in exact arithmetic, its weights, stored rollouts' advantages
bash paper/code_rebuild.sh > /dev/null                                       # Code benchmark (main text and appendix)
# ---- 2
for s in 0 1 2; do $P/ms_inherit.py --seed $s --out paper/res/e10_inherit_s$s.json > /dev/null; done      # after distillation and after true-key RL, three seeds
$P/ms_budget.py --out paper/res/e10_budget_s1.json > /dev/null                                           # 450 against 900 steps, seed 1
$P/ms_mixed_groups.py --out paper/res/e10_mixed_groups.json                                              # mixed groups per step
$P/ms_stats.py --out paper/res/ms_stats.json > /dev/null                                                 # seed 0: the gate and its intervals
$P/ms_account.py --out paper/res/ms_account.json > /dev/null                                             # the deficit by what RL did on each prompt
$P/pipe_table.py --out paper/res/pipe_table.json --tex paper/v2/v24_tab_pipe.tex > /dev/null             # the pipeline table
$P/e5a_validity.py --out paper/res/e5a_validity.json > /dev/null                                         # RL on every weight: validity
RD=q15_untrained_redraw_s1/snap_contested16.jsonl
sm(){ $P/scar_mech.py --stage2 "$2" --stage1 "$3" --redraw $RD --out paper/res/$1.json > /dev/null; }     # mastered prompts by the exposed student's count after distillation
sm scar_mech_s0 'ms_q15_{f}_dsftQfull_true450' 'ms_snap_q15_{f}_dsftQfull/snap_s1_train16.jsonl'
sm scar_mech_s1 'ms_q15_{f}_dsftQfull_s1_true450_s1' 'q15_{f}_dsftQfull_s1/snap_s1_contested16.jsonl'
sm scar_mech_s1_900 'ms_q15_{f}_dsftQfull_s1_true900_s1' 'q15_{f}_dsftQfull_s1/snap_s1_contested16.jsonl'
sm scar_mech_s2 'ms_q15_{f}_dsftQfull_s2_true450_s2' 'q15_{f}_dsftQfull_s2/snap_s1_contested16.jsonl'
sm e5a_scar_mech_s0 'ms_q15_{f}_dsftQfull_fullrl450' 'ms_snap_q15_{f}_dsftQfull/snap_s1_train16.jsonl'
sm e5a_scar_mech_s1 'ms_q15_{f}_dsftQfull_s1_fullrl450_s1' 'q15_{f}_dsftQfull_s1/snap_s1_contested16.jsonl'
ss(){ $P/scar_stats.py --stage2 "$2" --out paper/res/$1.json > /dev/null; }                               # mastered prompts: exposed against twin
ss scar_s0 'ms_q15_{f}_dsftQfull_true450'; ss scar_s1 'ms_q15_{f}_dsftQfull_s1_true450_s1'; ss scar_s1_900 'ms_q15_{f}_dsftQfull_s1_true900_s1'
ss scar_s2 'ms_q15_{f}_dsftQfull_s2_true450_s2'; ss e5a_scar_stats_s0 'ms_q15_{f}_dsftQfull_fullrl450'; ss e5a_scar_stats_s1 'ms_q15_{f}_dsftQfull_s1_fullrl450_s1'
$P/paper_gate_pred.py --out paper/res/gate_pred_v28.json > /dev/null                                     # Figure 2b: sampled share predicted from the base model's 16 samples
$P/exact_values.py > /dev/null                                                                           # exact values and the intervals of Table 1
for sh in "0 odd" "1 even" "2 odd"; do set -- $sh                                                       # trace-level tables of the appendix, by seed
  $P/trace_claims.py --seed $1 --half $2 --out_k12 paper/res/trace_k1k2_s$1.json --out_k34 paper/res/trace_k345_s$1.json > /dev/null
done
python3 paper/v2/theory/verify_gate.py --out paper/v2/theory/verify_gate.json > /dev/null                # the theorems: identities in exact arithmetic, bounds by simulation
echo "pooled analyses of the distill-then-RL runs rebuilt"
# ---- 3
cd paper
python3 gen_nums.py > /dev/null && python3 gen_tables.py > /dev/null
( cd .. && python3 paper/v2/gen_nums_v2.py > /dev/null )
python3 v2/v24_tables.py > /dev/null
python3 v2/gen_nums_v24.py > /dev/null
python3 v2/gen_nums_v26.py > /dev/null
python3 v2/make_figs_v26.py > /dev/null
python3 v2/make_figs_v24.py > /dev/null
python3 v2/tables_v24.py > /dev/null
python3 v2/gen_nums_v28.py > /dev/null
python3 v2/make_figs_v28_gate.py figs > /dev/null
python3 v2/make_figs_v28_all.py > /dev/null
python3 -c "import json; p = json.load(open('provenance.json')); p.update(json.load(open('v2/provenance_v2.json'))); json.dump(p, open('provenance.json', 'w'), indent=0)"   # one provenance file for the macros of nums.tex and v2/nums_v2.tex
echo "macros, tables and figures rebuilt"
# ---- 4
if command -v pdflatex > /dev/null; then
  pdflatex -interaction=nonstopmode main.tex > /dev/null 2>&1 || true
  for i in 1 2 3; do pdflatex -interaction=nonstopmode main.tex > /dev/null 2>&1 || true; done
  [ -s main.pdf ] && echo "paper rebuilt: paper/main.pdf"
fi
