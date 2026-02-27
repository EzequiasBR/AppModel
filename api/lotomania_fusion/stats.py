from __future__ import annotations

import numpy as np


def _media_ic95(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return 0.0, 0.0, 0.0
    media = float(np.mean(x))
    if x.size == 1:
        return media, media, media
    se = float(np.std(x, ddof=1) / np.sqrt(x.size))
    margem = 1.96 * se
    return media, media - margem, media + margem


def _cohen_d(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    d = x - y
    if d.size <= 1:
        return 0.0
    sd = np.std(d, ddof=1)
    if sd < 1e-12:
        return 0.0
    return float(np.mean(d) / sd)


def _paired_permutation_pvalue(
    x: np.ndarray, y: np.ndarray, n_perm: int = 5000, seed: int = 42
) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size == 0 or y.size == 0 or x.size != y.size:
        return 1.0

    diff = x - y
    obs = abs(float(np.mean(diff)))
    rng = np.random.default_rng(int(seed))
    signs = rng.choice([-1.0, 1.0], size=(int(n_perm), diff.size))
    perm_means = np.mean(signs * diff[None, :], axis=1)
    p = (np.sum(np.abs(perm_means) >= obs) + 1.0) / (len(perm_means) + 1.0)
    return float(p)


def simular_baseline_monte_carlo(
    n_sim: int = 200000,
    total_numeros: int = 100,
    num_sorteados: int = 20,
    num_previsao: int = 20,
    seed: int = 42,
) -> dict:
    rng = np.random.default_rng(int(seed))
    hits = rng.hypergeometric(
        ngood=int(num_sorteados),
        nbad=int(total_numeros - num_sorteados),
        nsample=int(num_previsao),
        size=int(n_sim),
    )
    media, ic_lo, ic_hi = _media_ic95(hits)
    return {
        "mean_hits": media,
        "ci95_low": ic_lo,
        "ci95_high": ic_hi,
        "std_hits": float(np.std(hits, ddof=1)),
    }


def teste_quiquadrado_frequencia(
    dados_binarios: np.ndarray,
    num_sorteados: int = 20,
    mc_samples: int = 5000,
    seed: int = 42,
) -> dict:
    x = np.asarray(dados_binarios, dtype=float)
    t, n = x.shape
    observed = x.sum(axis=0)
    expected = np.full(n, (float(num_sorteados) * t) / n, dtype=float)
    stat = float(np.sum((observed - expected) ** 2 / (expected + 1e-12)))

    p0 = float(num_sorteados) / float(n)
    rng = np.random.default_rng(int(seed))
    sim_counts = rng.binomial(t, p0, size=(int(mc_samples), n))
    sim_stats = np.sum(
        (sim_counts - expected[None, :]) ** 2 / (expected[None, :] + 1e-12), axis=1
    )
    p_value = float((np.sum(sim_stats >= stat) + 1.0) / (len(sim_stats) + 1.0))

    return {
        "chi2_stat": stat,
        "p_value": p_value,
        "observed_counts": observed,
        "expected_counts": expected,
    }


def _mi_binaria(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=int).reshape(-1)
    b = np.asarray(b, dtype=int).reshape(-1)
    if a.size == 0:
        return 0.0

    p11 = np.mean((a == 1) & (b == 1))
    p10 = np.mean((a == 1) & (b == 0))
    p01 = np.mean((a == 0) & (b == 1))
    p00 = np.mean((a == 0) & (b == 0))
    px1 = p10 + p11
    px0 = p00 + p01
    py1 = p01 + p11
    py0 = p00 + p10

    terms = [
        (p00, px0, py0),
        (p01, px0, py1),
        (p10, px1, py0),
        (p11, px1, py1),
    ]
    mi = 0.0
    for pxy, px, py in terms:
        if pxy > 0 and px > 0 and py > 0:
            mi += pxy * np.log(pxy / (px * py))
    return float(mi)


def teste_dependencia_temporal_mi(
    dados_binarios: np.ndarray, permutations: int = 2000, seed: int = 42
) -> dict:
    x = np.asarray(dados_binarios, dtype=int)
    t, _ = x.shape
    if t < 2:
        return {"mi": 0.0, "p_value": 1.0}

    a = x[:-1].reshape(-1)
    b = x[1:].reshape(-1)
    mi_obs = _mi_binaria(a, b)

    rng = np.random.default_rng(int(seed))
    b_rows = x[1:].copy()
    sim = np.zeros(int(permutations), dtype=float)
    for i in range(int(permutations)):
        idx = rng.permutation(b_rows.shape[0])
        sim[i] = _mi_binaria(a, b_rows[idx].reshape(-1))
    p_value = float((np.sum(sim >= mi_obs) + 1.0) / (len(sim) + 1.0))
    return {"mi": mi_obs, "p_value": p_value}


def diagnostico_estatistico_lotomania(
    dados_binarios: np.ndarray,
    num_sorteados: int = 20,
    alpha: float = 0.05,
    chi2_mc_samples: int = 5000,
    mi_permutations: int = 2000,
    seed: int = 42,
) -> dict:
    freq = teste_quiquadrado_frequencia(
        dados_binarios,
        num_sorteados=num_sorteados,
        mc_samples=chi2_mc_samples,
        seed=seed,
    )
    mi = teste_dependencia_temporal_mi(
        dados_binarios,
        permutations=mi_permutations,
        seed=seed,
    )
    has_signal = (freq["p_value"] < alpha) or (mi["p_value"] < alpha)
    return {
        "chi2_stat": freq["chi2_stat"],
        "chi2_p_value": freq["p_value"],
        "mi": mi["mi"],
        "mi_p_value": mi["p_value"],
        "has_signal": bool(has_signal),
    }

