from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BalanceResult:
    numbers: list[int]
    even_count: int
    odd_count: int


def _sorted_by_score(candidates: list[int], scores: np.ndarray) -> list[int]:
    return sorted(candidates, key=lambda n: float(scores[n]), reverse=True)


def _build_decade_option(
    decade_numbers: list[int],
    scores: np.ndarray,
    even_take: int,
) -> tuple[float, list[int]]:
    odds_take = 5 - even_take
    evens = [n for n in decade_numbers if n % 2 == 0]
    odds = [n for n in decade_numbers if n % 2 != 0]
    top_evens = _sorted_by_score(evens, scores)[:even_take]
    top_odds = _sorted_by_score(odds, scores)[:odds_take]
    picked = top_evens + top_odds
    total_score = float(np.sum(scores[picked])) if picked else 0.0
    return total_score, picked


def select_balanced_numbers(
    base_scores: np.ndarray,
    *,
    seed: int,
    mode: str,
    explore_noise_std: float = 0.01,
) -> BalanceResult:
    scores = np.asarray(base_scores, dtype=float).reshape(-1)
    if scores.size != 100:
        raise ValueError("Expected 100 scores.")

    rng = np.random.default_rng(int(seed))
    perturbed = np.asarray(scores, dtype=float)
    if mode == "explore":
        perturbed = perturbed + rng.normal(0.0, float(explore_noise_std), size=perturbed.size)
    # Tiny deterministic jitter to break score ties with the provided seed.
    perturbed = perturbed + rng.normal(0.0, 1e-10, size=perturbed.size)

    decades = [list(range(dec * 10, dec * 10 + 10)) for dec in range(10)]

    # DP state: decade index x number of selected evens.
    neg_inf = float("-inf")
    dp_scores: list[dict[int, float]] = [{0: 0.0}]
    dp_paths: list[dict[int, list[list[int]]]] = [{0: []}]

    for dec_numbers in decades:
        previous_scores = dp_scores[-1]
        previous_paths = dp_paths[-1]
        next_scores: dict[int, float] = {}
        next_paths: dict[int, list[list[int]]] = {}

        decade_options = []
        for even_take in range(0, 6):
            option_score, option_pick = _build_decade_option(dec_numbers, perturbed, even_take)
            decade_options.append((even_take, option_score, option_pick))

        for evens_so_far, score_so_far in previous_scores.items():
            for even_take, option_score, option_pick in decade_options:
                new_evens = evens_so_far + even_take
                if new_evens > 25:
                    continue
                candidate_score = score_so_far + option_score
                if candidate_score > next_scores.get(new_evens, neg_inf):
                    next_scores[new_evens] = candidate_score
                    next_paths[new_evens] = previous_paths[evens_so_far] + [option_pick]

        dp_scores.append(next_scores)
        dp_paths.append(next_paths)

    if 25 not in dp_paths[-1]:
        raise RuntimeError("Unable to satisfy balancing constraints.")

    picked_numbers = [n for decade_pick in dp_paths[-1][25] for n in decade_pick]
    picked_sorted = sorted(int(n) for n in picked_numbers)
    if len(picked_sorted) != 50:
        raise RuntimeError("Balanced selection did not return 50 numbers.")
    if len(set(picked_sorted)) != 50:
        raise RuntimeError("Balanced selection produced duplicated numbers.")

    even_count = sum(1 for n in picked_sorted if n % 2 == 0)
    odd_count = 50 - even_count
    return BalanceResult(numbers=picked_sorted, even_count=even_count, odd_count=odd_count)

