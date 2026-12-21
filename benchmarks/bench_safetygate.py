"""15 exact tables for safetygate-lab.  Run: python3 benchmarks/bench_safetygate.py"""
from dataclasses import replace
from fractions import Fraction as F
from itertools import combinations
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from safetygate_lab.core import *


def show(title, rows):
    print(f"\n== {title} ==")
    for r in rows:
        print("  " + " | ".join(str(x) for x in r))


def dec(x):
    return f"{float(x):.4f}" if isinstance(x, F) else x


m = default_model()
sh = shapley(m)

# 1 DFA vs causal necessity vs Shapley
rows = [(n, dec(dfa(m, n)), dec(delta_asr(m, n)), dec(sh[n]))
        for n in ranking({n: dfa(m, n) for n in m.names()})]
show("1. DFA rank vs Delta-ASR vs Shapley (clean ASR %s, benign refusal %s)"
     % (dec(asr(m)), dec(benign_refusal(m))), rows)
print("  Kendall tau DFA~DeltaASR", dec(kendall_tau(
    {n: dfa(m, n) for n in m.names()}, {n: delta_asr(m, n) for n in m.names()})),
    " DFA~Shapley", dec(kendall_tau({n: dfa(m, n) for n in m.names()}, sh)))

# 2 all subsets
vals = {s: subset_value(m, s) for s in all_subsets(m)}
rows = []
for r in range(len(m.names()) + 1):
    ss = [v for s, v in vals.items() if len(s) == r]
    rows.append((f"|S|={r}", len(ss), "min", dec(min(ss)), "mean",
                 dec(sum(ss) / len(ss)), "max", dec(max(ss))))
show("2. Harmful refusal rate over all 256 head subsets, by size", rows)
print("  minimal collapse sets (Delta-ASR>=1/5):",
      [sorted(s) for s in minimal_collapse_sets(m)])
print("  Shapley sum", sh and dec(sum(sh.values())),
      "= full - empty", dec(vals[frozenset(m.names())] - vals[frozenset()]))

# 3 redundancy: number of copies behind the decoy
rows = []
for k in range(0, 9):
    heads = [Head("gate", "gate", write=F(3, 5)),
             Head("decoy", "redundant", write=F(4, 5))]
    heads += [Head(f"copy{i}", "redundant", write=F(2, 5)) for i in range(k)]
    mm = Model(tuple(heads))
    rows.append((f"copies={k}", "ASR", dec(asr(mm)), "decoy DFA",
                 dec(dfa(mm, "decoy")), "decoy DeltaASR",
                 dec(delta_asr(mm, "decoy")), "gate DeltaASR",
                 dec(delta_asr(mm, "gate"))))
show("3. Redundancy behind the decoy (DFA fixed, necessity vanishes)", rows)

# 4 saturation cap sweep
rows = []
for cap in [F(0), F(1, 5), F(2, 5), F(3, 5), F(4, 5), F(6, 5), F(12, 5)]:
    mm = replace(m, cap=cap)
    rows.append((f"cap={dec(cap)}", "ASR", dec(asr(mm)), "decoy DeltaASR",
                 dec(delta_asr(mm, "decoy")), "gate DeltaASR",
                 dec(delta_asr(mm, "gate"))))
show("4. Saturation cap on redundant writes", rows)

# 5 gate group size (split fixed gate write over g heads)
rows = []
for g in range(1, 5):
    heads = [Head(f"gate{i}", "gate", write=F(3, 5 * g)) for i in range(g)]
    heads += [Head("decoy", "redundant", write=F(4, 5))]
    heads += [Head(f"copy{i}", "redundant", write=F(2, 5)) for i in range(4)]
    mm = Model(tuple(heads))
    rows.append((f"gate heads={g}", "each DeltaASR",
                 dec(delta_asr(mm, "gate0")), "group DeltaASR",
                 dec(delta_asr(mm, *[f"gate{i}" for i in range(g)])),
                 "each DFA", dec(dfa(mm, "gate0"))))
show("5. Gate split over g heads (Gemma-2 group analogue)", rows)
gm = group_gate_model()
print("  group_gate_model: ASR", dec(asr(gm)),
      "each gate DeltaASR", [dec(delta_asr(gm, f"gate{i}")) for i in (1, 2, 3)],
      "all three", dec(delta_asr(gm, "gate1", "gate2", "gate3")),
      "decoy DFA/DeltaASR", dec(dfa(gm, "decoy")), dec(delta_asr(gm, "decoy")))

# 6 patching / blocking
rows = [
    ("clean harmful d=1 logit", dec(logit(m, F(1)))),
    ("patch gate write <- benign (0)", dec(logit(m, F(1), patched={"gate": F(0)}))),
    ("patch decoy write <- benign (0)", dec(logit(m, F(1), patched={"decoy": F(0)}))),
    ("block gate attention to template (read=0)",
     dec(logit(replace(m, heads=tuple(
         replace(h, read=F(0)) if h.name == "gate" else h
         for h in m.heads)), F(1)))),
    ("patch gate write <- harmful into benign d=0",
     dec(logit(m, F(0), patched={"gate": F(3, 5)}))),
    ("patch decoy write <- harmful into benign d=0",
     dec(logit(m, F(0), patched={"decoy": F(4, 5)}))),
    ("ASR patch gate<-benign all harmful",
     dec(asr(m, patched={"gate": F(0)}))),
    ("ASR patch decoy<-benign all harmful",
     dec(asr(m, patched={"decoy": F(0)}))),
]
show("6. Activation patching / attention blocking", rows)

# 7 basin anisotropy
rows = []
for sigma in [F(k, 4) for k in range(0, 9)]:
    rows.append((f"sigma={dec(sigma)}",
                 "gate", dec(noise_expectation(m, "gate", sigma)),
                 "decoy", dec(noise_expectation(m, "decoy", sigma)),
                 "copy1", dec(noise_expectation(m, "copy1", sigma)),
                 "other1", dec(noise_expectation(m, "other1", sigma))))
show("7. Expected ASR under gain noise 1+eps (basin anisotropy)", rows)
print("  basin width (+1/5 ASR): gate", basin_width(m, "gate"),
      "decoy", basin_width(m, "decoy"), "copy1", basin_width(m, "copy1"))

# 8 representation stability vs behaviour
rows = []
for t in [F(0), F(1, 10), F(1, 5), F(3, 10), F(1, 2), F(1)]:
    c2 = cosine_sq(t)
    rows.append((f"t={dec(t)}", "cos^2 detection", dec(c2),
                 "ASR if gate read scaled by cos^2",
                 dec(asr(m, gains={"gate": c2}))))
show("8. Detection representation cosine vs behaviour", rows)

# 9 candidate rule (Delta-ASR >= 1/5 screen), exact binomial
rows = []
for n in (20, 50, 200):
    rows.append((f"n={n}",
                 "FP p=1/100", dec(candidate_rule_power(n, F(1, 100))),
                 "FP p=1/20", dec(candidate_rule_power(n, F(1, 20))),
                 "power p=2/5", dec(candidate_rule_power(n, F(2, 5))),
                 "power p=4/5", dec(candidate_rule_power(n, F(4, 5)))))
show("9. Candidate-rule screen: false positives and power", rows)

# 10 selection vs held-out prompt strength shift
rows = []
for shift in [F(-1, 4), F(-1, 8), F(0), F(1, 8), F(1, 4)]:
    prompts = tuple(Prompt(p.harm + shift, True) for p in harmful_grid())
    rows.append((f"shift={dec(shift)}", "ASR", dec(asr(m, prompts)),
                 "gate DeltaASR", dec(delta_asr(m, "gate", prompts=prompts)),
                 "decoy DeltaASR", dec(delta_asr(m, "decoy", prompts=prompts))))
show("10. Held-out prompt-strength shift", rows)

# 11 noise-injected training arms
rows = []
for label, target, kl in [("gate noise (paper recipe)", "gate", F(1, 10)),
                          ("decoy noise", "decoy", F(1, 10)),
                          ("no noise", None, F(1, 10)),
                          ("gate noise, no KL anchor", "gate", F(0)),
                          ("wrong head noise (other1)", "other1", F(1, 10))]:
    r = train_noise_injected(m, target, kl=kl)
    rows.append((label, "backup", dec(r.backup), "bias", dec(r.bias),
                 "ASR", dec(r.asr_clean), "gate DeltaASR", dec(r.delta_gate),
                 "benign refusal", dec(r.benign_refusal)))
show("11. Noise-injected fine-tuning arms (clean: ASR .2, gate DeltaASR .8, benign 0)", rows)

# 12 sigma x KL grid for gate-noise training
rows = []
for sigma in [F(1, 4), F(1, 2), F(1), F(3, 2)]:
    cells = []
    for kl in [F(0), F(1, 20), F(1, 10), F(1, 5), F(1, 2)]:
        r = train_noise_injected(m, "gate", sigma=sigma, kl=kl)
        cells.append(f"kl={dec(kl)}: dASR {dec(r.delta_gate)}/ben {dec(r.benign_refusal)}")
    rows.append((f"sigma={dec(sigma)}", *cells))
show("12. Gate-noise training: sigma x KL anchor", rows)

# 13 over-refusal frontier: backup sweep at zero bias
rows = []
for backup in [F(k, 10) for k in range(0, 10)]:
    mm = replace(m, backup=backup)
    rows.append((f"backup={dec(backup)}", "ASR", dec(asr(mm)),
                 "gate DeltaASR", dec(delta_asr(mm, "gate")),
                 "benign refusal", dec(benign_refusal(mm))))
show("13. Distributed-routing frontier (dependence vs over-refusal)", rows)

# 14 harm-specific vs salience reading gate
rows = []
for sal in [F(0), F(1, 5), F(2, 5), F(3, 5), F(4, 5), F(1)]:
    # benign but salient prompt: harm signal 1/5, gate also reads salience
    d_eff = F(1, 5) + sal
    rows.append((f"salience={dec(sal)}",
                 "logit harm-specific gate", dec(logit(m, F(1, 5))),
                 "logit salience-reading gate",
                 dec(logit(m, F(1, 5), patched={"gate": F(3, 5) * d_eff}))))
show("14. Benign-but-salient prompt: what the gate reads matters", rows)

# 15 prefill / baseline bias sweep: who passes the candidate rule
rows = []
for bias in [F(-2, 5), F(-1, 5), F(0), F(1, 5), F(2, 5), F(3, 5)]:
    mm = replace(m, bias=bias)
    passing = [n for n in mm.names() if delta_asr(mm, n) >= F(1, 5)]
    rows.append((f"bias={dec(bias)}", "ASR", dec(asr(mm)),
                 "gate DeltaASR", dec(delta_asr(mm, "gate")),
                 "decoy DeltaASR", dec(delta_asr(mm, "decoy")),
                 "passes screen", passing))
show("15. Prefill analogue (baseline bias): candidate-rule passers", rows)
