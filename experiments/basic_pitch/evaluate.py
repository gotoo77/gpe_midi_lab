"""Exact onset/pitch evaluation, independent of Basic Pitch and third-party code."""

import argparse
import json
import math
from fractions import Fraction
from pathlib import Path


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected a finite number: {value!r}")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"Expected a finite number: {value!r}")
    return Fraction(str(value))


def canonical_notes(notes):
    """Validate JSON event records and return a permutation-independent ordering."""
    if not isinstance(notes, (list, tuple)):
        raise ValueError("Notes must be a list or tuple")
    for n in notes:
        if not isinstance(n, dict) or not {"start", "end", "pitch"} <= n.keys():
            raise ValueError(f"Invalid note: {n!r}")
        start, end, pitch = (_number(n[k]) for k in ("start", "end", "pitch"))
        if start < 0 or end <= start or pitch != int(pitch) or not 0 <= pitch <= 127:
            raise ValueError(f"Invalid note interval/pitch: {n!r}")
        if "amplitude" in n and not 0 <= _number(n["amplitude"]) <= 1:
            raise ValueError("Amplitude must be in [0, 1]")
        if "velocity" in n:
            velocity = _number(n["velocity"])
            if velocity != int(velocity) or not 1 <= velocity <= 127:
                raise ValueError("Velocity must be an integer in [1, 127]")
        # JSON serialization also rejects nonfinite numbers in optional nested data.
        try:
            json.dumps(n, allow_nan=False, sort_keys=True)
        except (ValueError, TypeError) as e:
            raise ValueError("Invalid JSON event") from e
    return sorted(notes, key=lambda n: (n["pitch"], n["start"], n["end"],
                                       json.dumps(n, sort_keys=True, allow_nan=False)))


def _summary(tp, fp, fn, sums):
    both_empty = tp + fp + fn == 0
    precision = tp / (tp + fp) if tp + fp else float(both_empty)
    recall = tp / (tp + fn) if tp + fn else float(both_empty)
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    result = {"tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "f1": f1}
    for name, total in zip(("onset", "offset", "duration"), sums):
        try:
            total_float = float(total)
            mean = float(total / tp) if tp else None
        except OverflowError as e:
            raise ValueError("Error summary cannot be represented as finite JSON numbers") from e
        if not math.isfinite(total_float) or (mean is not None and not math.isfinite(mean)):
            raise ValueError("Nonfinite error summary")
        result[f"{name}_error_sum_seconds"] = total_float
        result[f"{name}_mae_seconds"] = mean
    return result


def evaluate(reference, predicted, tolerance=0.05):
    """Maximum cardinality, then minimum total onset error; exact decimal boundary.

    For one pitch, sorted onsets admit an optimal noncrossing matching:
    uncrossing two valid crossing edges keeps both within tolerance and cannot
    increase absolute-distance cost. Dynamic programming over sorted prefixes
    therefore gives the bipartite optimum, without greedy choices.

    Equal objectives choose the lexicographically first tuple of canonical index
    pairs. Exact duplicates are indistinguishable. Indices refer to the returned
    canonical arrays, not the caller's input order. O(R*P) states per pitch;
    storing tie-break paths adds up to O(min(R,P)) space/time per state.
    """
    tol = _number(tolerance)
    if tol < 0:
        raise ValueError("Tolerance must be nonnegative")
    ref, pred = canonical_notes(reference), canonical_notes(predicted)
    pairs = []
    for pitch in sorted({n["pitch"] for n in ref} & {n["pitch"] for n in pred}):
        ri = [i for i, n in enumerate(ref) if n["pitch"] == pitch]
        pi = [i for i, n in enumerate(pred) if n["pitch"] == pitch]
        # State is (-cardinality, exact onset cost, canonical pairs): min wins.
        previous = [(0, Fraction(0), ())] * (len(pi) + 1)
        for i in ri:
            current = [(0, Fraction(0), ())]
            for jpos, j in enumerate(pi, 1):
                candidates = [previous[jpos], current[-1]]
                error = abs(_number(ref[i]["start"]) - _number(pred[j]["start"]))
                if error <= tol:
                    count, cost, path = previous[jpos - 1]
                    candidates.append((count - 1, cost + error, path + ((i, j),)))
                current.append(min(candidates))
            previous = current
        pairs.extend(previous[-1][2])
    pairs.sort()
    sums = [Fraction(0), Fraction(0), Fraction(0)]
    for i, j in pairs:
        rs, re = (_number(ref[i][k]) for k in ("start", "end"))
        ps, pe = (_number(pred[j][k]) for k in ("start", "end"))
        for k, error in enumerate((abs(rs - ps), abs(re - pe), abs((re - rs) - (pe - ps)))):
            sums[k] += error
    result = _summary(len(pairs), len(pred) - len(pairs), len(ref) - len(pairs), sums)
    result.update(tolerance_seconds=float(tol), matches=[list(p) for p in pairs],
                  reference=ref, predicted=pred)
    return result


def aggregate(metrics):
    """Micro metrics from counts; matched-error sums weighted by TP, never cases."""
    metrics = list(metrics)
    counts = [sum(m[k] for m in metrics) for k in ("tp", "fp", "fn")]
    sums = [sum((Fraction(str(m[f"{k}_error_sum_seconds"])) for m in metrics), Fraction(0))
            for k in ("onset", "offset", "duration")]
    return _summary(*counts, sums)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="JSON truth object with notes")
    parser.add_argument("predicted", type=Path, help="JSON event array")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())["notes"]
    predicted = json.loads(args.predicted.read_text())
    print(json.dumps(evaluate(reference, predicted), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
