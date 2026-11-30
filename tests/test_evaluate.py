import itertools
import math
import random
import unittest
from decimal import Decimal

from experiments.basic_pitch.evaluate import aggregate, evaluate


def note(start=0.0, end=None, pitch=60):
    return {"start": start, "end": start + 0.2 if end is None else end, "pitch": pitch}


class EvaluateTests(unittest.TestCase):
    def test_empty_and_no_matches(self):
        both = evaluate([], [])
        self.assertEqual((both["precision"], both["recall"], both["f1"]), (1, 1, 1))
        for ref, pred, counts in [([note()], [], (0, 0, 1)), ([], [note()], (0, 1, 0)),
                                  ([note()], [note(pitch=61)], (0, 1, 1))]:
            m = evaluate(ref, pred)
            self.assertEqual(tuple(m[k] for k in ("tp", "fp", "fn")), counts)
            self.assertEqual((m["precision"], m["recall"], m["f1"]), (0, 0, 0))
            self.assertIsNone(m["onset_mae_seconds"])
            self.assertIsNone(m["offset_mae_seconds"])
            self.assertIsNone(m["duration_mae_seconds"])

    def test_inclusive_boundary(self):
        for a, b in [(0, .05), (1, 1.05), (1.05, 1)]:
            self.assertEqual(evaluate([note(a)], [note(b)])["tp"], 1)
        self.assertEqual(evaluate([note(1)], [note(math.nextafter(1.05, math.inf))])["tp"], 0)

    def test_duplicates_are_bijective(self):
        m = evaluate([note(), note()], [note()])
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 0, 1))
        self.assertEqual(m["matches"], [[0, 0]])

    def test_greedy_counterexample(self):
        m = evaluate([note(0), note(.04)], [note(.03), note(.08)])
        self.assertEqual(m["tp"], 2)
        self.assertAlmostEqual(m["onset_mae_seconds"], .035)

    def test_minimum_cost_and_tie_break(self):
        m = evaluate([note(0), note(.04)], [note(.03)])
        self.assertEqual(m["matches"], [[1, 0]])
        tie = evaluate([note(0), note(.04)], [note(.02)])
        self.assertEqual(tie["matches"], [[0, 0]])

    def test_errors(self):
        m = evaluate([note(1, 2)], [note(1.02, 2.05)])
        self.assertAlmostEqual(m["onset_mae_seconds"], .02)
        self.assertAlmostEqual(m["offset_mae_seconds"], .05)
        self.assertAlmostEqual(m["duration_mae_seconds"], .03)

    def test_cost_exact_even_for_widely_separated_magnitudes(self):
        m = evaluate([note(0, .2), note(1e-100, .2)], [note(.04, .2)])
        self.assertEqual(m["matches"], [[1, 0]])

    def test_unrepresentable_summary_rejected(self):
        with self.assertRaises(ValueError):
            evaluate([note(0, 1e308), note(0, 1e308)], [note(0, .1), note(0, .1)])

    def test_permutations(self):
        ref = [note(0), note(.04), note(0, pitch=61)]
        pred = [note(.03), note(.08), note(.01, pitch=61)]
        expected = evaluate(ref, pred)
        for r in itertools.permutations(ref):
            for p in itertools.permutations(pred):
                self.assertEqual(evaluate(r, p), expected)

    def test_invalid(self):
        for bad in [None, {}, {"start": 0}, note(-1), note(1, 1), note(2, 1),
                    note(pitch=60.5), note(pitch=True), note(pitch=128),
                    note(float("nan")), note(end=float("inf")),
                    dict(note(), amplitude=float("nan")), dict(note(), amplitude=-.1),
                    dict(note(), velocity=128), dict(note(), pitch_bends=[float("inf")])]:
            for ref, pred in [([bad], []), ([], [bad])]:
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    evaluate(ref, pred)
        for tol in [-1, float("nan"), float("inf"), True]:
            with self.assertRaises(ValueError):
                evaluate([], [], tolerance=tol)

    def test_micro_counts_include_silent_false_positive(self):
        m = aggregate([evaluate([note()], [note()]), evaluate([], [note()])])
        self.assertEqual((m["tp"], m["fp"], m["fn"]), (1, 1, 0))
        self.assertEqual(m["precision"], .5)
        self.assertAlmostEqual(m["f1"], 2 / 3)
        weighted = aggregate([evaluate([note()], [note(.04)]),
                              evaluate([note(), note()], [note(), note()])])
        self.assertAlmostEqual(weighted["onset_mae_seconds"], .04 / 3)

    def test_exhaustive_oracle(self):
        rng = random.Random(20261130)
        for _ in range(160):
            ref = [note(rng.randrange(10) / 100, pitch=rng.choice([60, 61]))
                   for _ in range(rng.randrange(5))]
            pred = [note(rng.randrange(10) / 100, pitch=rng.choice([60, 61]))
                    for _ in range(rng.randrange(5))]
            best = (0, Decimal(0))

            def search(i, used, count, cost):
                nonlocal best
                if i == len(ref):
                    best = min(best, (-count, cost))
                    return
                search(i + 1, used, count, cost)
                for j, p in enumerate(pred):
                    error = abs(Decimal(str(ref[i]["start"])) - Decimal(str(p["start"])))
                    if j not in used and ref[i]["pitch"] == p["pitch"] and error <= Decimal(".05"):
                        search(i + 1, used | {j}, count + 1, cost + error)

            search(0, set(), 0, Decimal(0))
            m = evaluate(ref, pred)
            self.assertEqual(m["tp"], -best[0])
            self.assertAlmostEqual(m["onset_error_sum_seconds"], float(best[1]))


if __name__ == "__main__":
    unittest.main()
