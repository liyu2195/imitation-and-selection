#!/bin/bash
# Rebuild every number, table and figure of the paper from the stored outputs (Claude for Liang Yue, 5 Dec 2026).
# Run from the repository root after extracting artifacts.tar.gz there:  bash paper/rebuild_all.sh
# CPU only. Each step reads stored run outputs and writes one pooled analysis to paper/res/; gen_nums.py turns those into the
# macros of paper/nums.tex (sources in paper/provenance.json), gen_tables.py writes the generated tables, make_figs.py the figures.
set -e
P="python3 code"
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
if [ -d res/m2sruns ]; then $P/paper_strong_math.py --out paper/res/math_strong.json > /dev/null; fi   # stronger teachers on MATH (Appendix D)
$P/paper_compute.py --out paper/res/compute.json > /dev/null                  # stored runs and logged training time
$P/paper_prop1.py --out paper/res/prop1.json > /dev/null                     # Proposition 1 in exact arithmetic, its weights, stored rollouts' advantages
bash paper/code_rebuild.sh > /dev/null                                       # Code benchmark (main text and appendix)
cd paper
python3 gen_nums.py && python3 gen_tables.py && python3 make_figs.py
command -v latexmk > /dev/null && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null && echo "paper rebuilt: paper/main.pdf"
