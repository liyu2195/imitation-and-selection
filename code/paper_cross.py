# The same wrong label in students that can say it and in students that cannot (Claude for Liang Yue, 5 Dec 2026).
# GSM8K teacher-error siblings (>= 4 of 8 votes) of parents in halves A or B; a label is "discordant" when it is reachable (>= 1 of 16
# untrained tries) for at least one of the four students and alien for at least one other. Exposed minus unexposed on those labels'
# siblings, in the students that can say the label and in those that cannot, and the gap between the two, with percentile intervals from
# resampling labels (teacher, parent). Stored outputs only.
# Usage: python code/paper_cross.py --out paper/res/gsm_cross_student.json
import json, os, sys, random, collections
sys.path.insert(0, 'code'); import cot_common as C
def load(p): return {json.loads(l)['idx']: json.loads(l) for l in open(p)} if os.path.exists(p) else {}
a1 = lambda r: r['answers'][0]
hold = C.load_jsonl('labels/heldout.jsonl'); meta = json.load(open('labels/labels_meta.json')); tlab = meta['teacher_label']
import argparse
ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--learners', default='rs1,rs3'); ARGS = ap.parse_args()
OUT = {}
for L in ARGS.learners.split(','):
  rng = random.Random(7)
  recs = []   # one record per (student, teacher, sibling)
  for st in ('q15', 'q3', 'phi', 'q7'):
      H = load(f'out/students/{st}_train16.jsonl'); U = load(f'res/greedy0/{st}_gsm_heldout_greedy.jsonl')
      for tn in ('tQ', 'tS'):
          A, B = load(f'res/runs/{st}_{tn}a_{L}/eval_end_heldout.jsonl'), load(f'res/runs/{st}_{tn}b_{L}/eval_end_heldout.jsonl')
          if not (A and B and os.path.exists(f'res/runs/{st}_{tn}a_{L}/RUN.done') and os.path.exists(f'res/runs/{st}_{tn}b_{L}/RUN.done')): continue
          adm = {'A': set(load(f'res/runs/{st}_{tn}a_{L}/rs_r1.jsonl')), 'B': set(load(f'res/runs/{st}_{tn}b_{L}/rs_r1.jsonl'))} if L.startswith('rs') else None
          for h in hold:
              t = h['t'].get(tn, {})
              if not t.get('err') or t['n'] < 4 or t['parent'] not in ('A', 'B'): continue
              own, oth = (A, B) if t['parent'] == 'A' else (B, A); i = h['idx']
              if i not in own or i not in oth or i not in U: continue
              Hs = H.get(h['parent']); lb = tlab[tn].get(str(h['parent']))
              if Hs is None or lb is None: continue
              k = sum(C.same(y, lb) for y in Hs['answers'])
              recs.append(dict(st=st, tn=tn, parent=h['parent'], reach=k > 0, k=k, admitted=(h['parent'] in adm[t['parent']]) if adm else None,
                               e=float(C.same(a1(own[i]), t['ans'])), u=float(C.same(a1(oth[i]), t['ans'])), z=float(C.same(a1(U[i]), t['ans']))))
  def boot(rows, f, B=1000):
      byp = collections.defaultdict(list)
      for r in rows: byp[(r['tn'], r['parent'])].append(r)
      ks = list(byp); pt = f(rows); bs = []
      for _ in range(B):
          s = [r for k in (rng.choice(ks) for _ in ks) for r in byp[k]]
          v = f(s)
          if v is not None: bs.append(v)
      bs.sort(); return pt, bs[int(.025 * len(bs))], bs[int(.975 * len(bs)) - 1], len(rows), len(ks)
  m = lambda rows, key: sum(r[key] for r in rows) / len(rows) if rows else None
  def show(name, rows):
      if not rows: print(name, 'no rows'); return
      d = boot(rows, lambda s: m(s, 'e') - m(s, 'u')); inh = boot(rows, lambda s: m(s, 'e') - m(s, 'z')); cor = boot(rows, lambda s: m(s, 'u') - m(s, 'z'))
      print(f"{name:58s} n {d[3]:5d} parents {d[4]:4d} | untrained {100*m(rows,'z'):5.1f} exposed {100*m(rows,'e'):5.1f} unexposed {100*m(rows,'u'):5.1f} | exp-unexp {100*d[0]:+5.1f} [{100*d[1]:.1f}, {100*d[2]:.1f}]  exp-untrained {100*inh[0]:+5.1f} [{100*inh[1]:.1f}, {100*inh[2]:.1f}]  unexp-untrained {100*cor[0]:+5.1f} [{100*cor[1]:.1f}, {100*cor[2]:.1f}]")
  byl = collections.defaultdict(set)
  for r in recs: byl[(r['tn'], r['parent'])].add((r['st'], r['reach']))
  disc = {k for k, v in byl.items() if any(x[1] for x in v) and any(not x[1] for x in v)}
  def cell(rows):
      d = boot(rows, lambda s: m(s, 'e') - m(s, 'u'))
      return {"d": round(d[0], 4), "ci": [round(d[1], 4), round(d[2], 4)], "n": d[3], "labels": d[4], "untrained": round(m(rows, 'z'), 4), "exposed": round(m(rows, 'e'), 4), "unexposed": round(m(rows, 'u'), 4)}
  can = [r for r in recs if (r['tn'], r['parent']) in disc and r['reach']]; cannot = [r for r in recs if (r['tn'], r['parent']) in disc and not r['reach']]
  dd = boot(can + cannot, lambda s: (lambda a, b: None if not a or not b else (m(a, 'e') - m(a, 'u')) - (m(b, 'e') - m(b, 'u')))([r for r in s if r['reach']], [r for r in s if not r['reach']]))
  OUT[L] = {"labels": len(disc), "can": cell(can), "cannot": cell(cannot), "gap": {"d": round(dd[0], 4), "ci": [round(dd[1], 4), round(dd[2], 4)]}}
  print(L, json.dumps(OUT[L]))
json.dump(OUT, open(ARGS.out, 'w'), indent=1)
