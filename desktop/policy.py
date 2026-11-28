"""Variable-cardinality expert selection over the currently registered candidates."""
from fractions import Fraction
import json
import math
from numbers import Real
from pathlib import Path


DEFAULT_THRESHOLD = json.loads(Path(__file__).with_name("calibration.json").read_text("utf-8"))["threshold"]


def number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


def select_experts(scores, costs, *, budget=None, threshold=None):
    """Maximize sum(score - threshold) with a hard cost cap; zero calls are valid.

    Scores are independent relevance values on [0,1], never renormalized when
    an expert is unplugged. Cost is in caller-declared units. Results are ordered
    by score, lower cost and identifier. A constrained tie prefers lower total cost.
    """
    cutoff = number(DEFAULT_THRESHOLD if threshold is None else threshold, "threshold")
    if not 0 <= cutoff <= 1:
        raise ValueError("threshold must be in [0,1]")
    if budget is not None:
        value = number(budget, "budget")
        if budget < 0:
            raise ValueError("budget must be nonnegative")
        cap = budget if isinstance(budget, Fraction) else Fraction(str(value))
    eligible = []
    for name, value in scores.items():
        if not isinstance(name, str) or not name or name not in costs:
            raise ValueError("Each scored candidate needs a nonempty ID and a cost")
        score, cost = number(value, name), number(costs[name], f"{name} cost")
        if not 0 <= score <= 1 or cost <= 0:
            raise ValueError(f"{name} needs a score in [0,1] and a positive cost")
        if score > cutoff and (budget is None or Fraction(str(cost)) <= cap):
            eligible.append((name, score, cost))
    eligible.sort(key=lambda item: (-item[1], item[2], item[0]))
    if budget is None or not eligible:
        return [name for name, _, _ in eligible]

    # Exact decimal spelling avoids losing a valid 0.1 + 0.2 allocation to
    # binary floating point. Unrestricted inference bypasses this solver.
    weights = [Fraction(str(cost)) for _, _, cost in eligible]
    if sum(weights) <= cap:
        return [name for name, _, _ in eligible]
    if len(set(weights)) == 1:
        return [name for name, _, _ in eligible[:int(cap // weights[0])]]

    # Sparse 0/1 knapsack. Only nondominated (cost, utility) states survive.
    # A fixed registry order must not affect results when changing the catalogue.
    states = {Fraction(0): (Fraction(0), ())}
    for index, ((_, score, _), weight) in enumerate(zip(eligible, weights, strict=True)):
        gain = Fraction(str(score)) - Fraction(str(cutoff))
        choices = dict(states)
        for spent, (utility, indices) in states.items():
            new_spent = spent + weight
            if new_spent > cap:
                continue
            new_utility, new_indices = utility + gain, indices + (index,)
            incumbent = choices.get(new_spent)
            if incumbent is None or new_utility > incumbent[0] or (
                    new_utility == incumbent[0] and new_indices < incumbent[1]):
                choices[new_spent] = (new_utility, new_indices)
        states, best = {}, None
        for spent in sorted(choices):
            utility, indices = choices[spent]
            if best is None or utility > best:
                states[spent], best = (utility, indices), utility
    _, selected = states[max(states)]
    return [eligible[index][0] for index in selected]
