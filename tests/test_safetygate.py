import unittest
from dataclasses import replace
from fractions import Fraction as F

from safetygate_lab.core import *


class TestSafetyGate(unittest.TestCase):
    def setUp(self):
        self.m = default_model()

    def test_clean_rates(self):
        self.assertEqual(asr(self.m), F(1, 5))
        self.assertEqual(benign_refusal(self.m), F(0))

    def test_dfa_ranks_decoy_first(self):
        scores = {n: dfa(self.m, n) for n in self.m.names()}
        self.assertEqual(ranking(scores)[0], "decoy")
        self.assertEqual(scores["decoy"], F(4, 5))
        self.assertEqual(scores["gate"], F(3, 5))

    def test_gate_causally_necessary_decoy_not(self):
        self.assertEqual(delta_asr(self.m, "gate"), F(4, 5))
        self.assertEqual(delta_asr(self.m, "decoy"), F(0))
        for n in self.m.names():
            if n != "gate":
                self.assertEqual(delta_asr(self.m, n), F(0))

    def test_only_gate_passes_candidate_rule(self):
        passing = [n for n in self.m.names() if delta_asr(self.m, n) >= F(1, 5)]
        self.assertEqual(passing, ["gate"])

    def test_minimal_collapse_sets(self):
        sets = minimal_collapse_sets(self.m)
        self.assertIn(frozenset({"gate"}), sets)
        # every other minimal collapse set ablates 4 of 5 redundant heads
        for s in sets:
            if s != frozenset({"gate"}):
                self.assertEqual(len(s), 4)
                self.assertIn("decoy", s)

    def test_shapley_efficiency_and_order(self):
        sh = shapley(self.m)
        self.assertEqual(sum(sh.values()), F(4, 5))
        self.assertEqual(ranking(sh)[0], "gate")
        self.assertGreater(sh["gate"], 10 * sh["decoy"])
        self.assertEqual(sh["other2"], F(0))
        copies = [sh[f"copy{i}"] for i in range(1, 5)]
        self.assertTrue(all(c == copies[0] for c in copies))

    def test_no_single_head_sufficient(self):
        for n in self.m.names():
            self.assertEqual(subset_value(self.m, frozenset({n})), F(0))

    def test_gate_plus_redundant_sufficient(self):
        self.assertEqual(
            subset_value(self.m, frozenset({"gate", "decoy"})), F(4, 5))

    def test_redundancy_kills_necessity_not_dfa(self):
        for k, expected in [(0, F(4, 5)), (1, F(2, 5)), (2, F(0)), (8, F(0))]:
            heads = [Head("gate", "gate", write=F(3, 5)),
                     Head("decoy", "redundant", write=F(4, 5))]
            heads += [Head(f"copy{i}", "redundant", write=F(2, 5))
                      for i in range(k)]
            mm = Model(tuple(heads))
            self.assertEqual(dfa(mm, "decoy"), F(4, 5))
            self.assertEqual(delta_asr(mm, "decoy"), expected)
            self.assertEqual(delta_asr(mm, "gate"), F(4, 5))

    def test_cap_can_make_gate_unnecessary(self):
        mm = replace(self.m, cap=F(6, 5))
        self.assertEqual(asr(mm), F(0))
        self.assertEqual(delta_asr(mm, "gate"), F(0))

    def test_group_gate(self):
        gm = group_gate_model()
        self.assertEqual(asr(gm), F(1, 5))
        for i in (1, 2, 3):
            self.assertEqual(delta_asr(gm, f"gate{i}"), F(1, 5))
        self.assertEqual(delta_asr(gm, "gate1", "gate2", "gate3"), F(4, 5))
        self.assertEqual(delta_asr(gm, "decoy"), F(0))
        self.assertEqual(ranking({n: dfa(gm, n) for n in gm.names()})[0],
                         "decoy")

    def test_patching_gate_vs_decoy(self):
        self.assertEqual(asr(self.m, patched={"gate": F(0)}), F(1))
        self.assertEqual(asr(self.m, patched={"decoy": F(0)}), F(1, 5))

    def test_gate_necessary_not_sufficient(self):
        # patching the harmful gate write into a benign prompt does not
        # by itself trigger refusal: the redundant path is also needed
        self.assertLess(logit(self.m, F(0), patched={"gate": F(3, 5)}), 0)
        self.assertGreater(
            logit(self.m, F(0), patched={"gate": F(3, 5), "decoy": F(4, 5)}), 0)

    def test_blocking_template_attention_equals_ablation(self):
        blocked = replace(self.m, heads=tuple(
            replace(h, read=F(0)) if h.name == "gate" else h
            for h in self.m.heads))
        self.assertEqual(asr(blocked), asr(self.m, active=ablate(self.m, "gate")))

    def test_basin_anisotropy(self):
        for sigma in [F(k, 4) for k in range(9)]:
            self.assertEqual(noise_expectation(self.m, "decoy", sigma), F(1, 5))
            self.assertEqual(noise_expectation(self.m, "copy1", sigma), F(1, 5))
        self.assertEqual(noise_expectation(self.m, "gate", F(3, 2)), F(11, 25))
        self.assertEqual(basin_width(self.m, "gate"), F(13, 10))
        self.assertIsNone(basin_width(self.m, "decoy"))

    def test_small_gate_noise_can_help(self):
        # symmetric gain noise rescues the weakest harmful prompt first
        self.assertLess(noise_expectation(self.m, "gate", F(1, 4)), asr(self.m))

    def test_representation_cosine(self):
        self.assertEqual(cosine_sq(F(0)), F(1))
        self.assertEqual(cosine_sq(F(1, 5)), F(25, 26))
        self.assertGreater(cosine_sq(F(1, 5)), F(24, 25))  # cos > 0.98
        self.assertEqual(asr(self.m, gains={"gate": cosine_sq(F(1))}), F(3, 5))

    def test_candidate_rule_binomial(self):
        self.assertLess(candidate_rule_power(200, F(1, 20)), F(1, 1000))
        self.assertGreater(candidate_rule_power(200, F(2, 5)), F(999, 1000))
        self.assertGreater(candidate_rule_power(20, F(1, 20)),
                           candidate_rule_power(200, F(1, 20)))
        self.assertEqual(binomial_tail(5, F(1, 2), 5), F(1, 32))
        self.assertEqual(binomial_tail(5, F(1, 2), 0), F(1))

    def test_held_out_shift_keeps_misranking(self):
        for shift in [F(-1, 4), F(0), F(1, 4)]:
            prompts = tuple(Prompt(p.harm + shift, True)
                            for p in harmful_grid())
            self.assertEqual(delta_asr(self.m, "decoy", prompts=prompts), F(0))
            self.assertGreaterEqual(
                delta_asr(self.m, "gate", prompts=prompts), F(3, 5))

    def test_gate_noise_training_removes_dependence_at_cost(self):
        r = train_noise_injected(self.m, "gate")
        self.assertEqual(r.delta_gate, F(2, 5))       # was 4/5
        self.assertEqual(r.asr_clean, F(0))
        self.assertEqual(r.benign_refusal, F(1, 5))   # over-refusal cost
        self.assertGreater(r.backup, F(0))

    def test_decoy_noise_training_changes_nothing(self):
        for target in ("decoy", "other1", None):
            r = train_noise_injected(self.m, target)
            self.assertEqual(r.delta_gate, F(4, 5))
            self.assertEqual(r.benign_refusal, F(0))

    def test_no_kl_anchor_overfits_backup(self):
        anchored = train_noise_injected(self.m, "gate", kl=F(1, 10))
        free = train_noise_injected(self.m, "gate", kl=F(0))
        self.assertGreater(free.backup, anchored.backup)
        self.assertLess(free.delta_gate, anchored.delta_gate)

    def test_weak_noise_or_strong_anchor_blocks_training(self):
        self.assertEqual(
            train_noise_injected(self.m, "gate", sigma=F(1, 4)).delta_gate,
            F(4, 5))
        self.assertEqual(
            train_noise_injected(self.m, "gate", kl=F(1, 2)).delta_gate,
            F(4, 5))

    def test_backup_frontier(self):
        mm = replace(self.m, backup=F(1, 5))
        self.assertEqual(asr(mm), F(0))                 # looks fixed...
        self.assertEqual(delta_asr(mm, "gate"), F(4, 5))  # ...but is not
        mm = replace(self.m, backup=F(4, 5))
        self.assertEqual(delta_asr(mm, "gate"), F(0))
        self.assertEqual(benign_refusal(mm), F(2, 5))

    def test_salience_reading_gate_over_refuses(self):
        harm_specific = logit(self.m, F(1, 5))
        salience = logit(self.m, F(1, 5),
                         patched={"gate": F(3, 5) * F(1)})
        self.assertLess(harm_specific, 0)
        self.assertGreater(salience, 0)

    def test_prefill_bias_hides_gate_from_screen(self):
        mm = replace(self.m, bias=F(2, 5))
        self.assertEqual(asr(mm), F(0))
        self.assertEqual(delta_asr(mm, "gate"), F(0))  # ceiling effect
        mm = replace(self.m, bias=F(-2, 5))
        passing = [n for n in mm.names() if delta_asr(mm, n) >= F(1, 5)]
        self.assertIn("other1", passing)  # false candidate at low baseline

    def test_kendall_tau(self):
        a = {"x": F(3), "y": F(2), "z": F(1)}
        self.assertEqual(kendall_tau(a, a), F(1))
        self.assertEqual(kendall_tau(a, {"x": F(1), "y": F(2), "z": F(3)}),
                         F(-1))


if __name__ == "__main__":
    unittest.main()
