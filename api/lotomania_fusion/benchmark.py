from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from .metrics import auc_score, brier_score, hits_at_k, log_loss_binary
from .models.bayes import BayesConfig, BayesianAdaptiveLotomania
from .models.fusion import FusionConfig, FusionLotomaniaModel
from .models.hybrid import HybridTIISuperOrganismo
from .models.nn import DeepNeuralTIISuperOrganismo, NNConfig
from .models.tii import TIIConfig, TIISuperOrganismo
from .stats import (
    _cohen_d,
    _media_ic95,
    _paired_permutation_pvalue,
    diagnostico_estatistico_lotomania,
    simular_baseline_monte_carlo,
)


def _criar_modelo(
    modelo_tipo: str,
    total_numeros: int,
    lr: float,
    peso_nn: float,
    num_sorteados: int = 20,
) -> object:
    modelo_tipo = str(modelo_tipo).lower()
    if modelo_tipo == "nn":
        return DeepNeuralTIISuperOrganismo(NNConfig(total_numeros=total_numeros, lr=lr))
    if modelo_tipo == "tii":
        return TIISuperOrganismo(TIIConfig(total_numeros=total_numeros))
    if modelo_tipo == "bayes":
        return BayesianAdaptiveLotomania(
            BayesConfig(total_numeros=total_numeros, dezenas_por_sorteio=num_sorteados)
        )
    if modelo_tipo == "hybrid":
        return HybridTIISuperOrganismo(total_numeros=total_numeros, lr=lr, peso_nn=peso_nn)
    if modelo_tipo == "fusion":
        return FusionLotomaniaModel(
            FusionConfig(total_numeros=total_numeros, dezenas_por_sorteio=num_sorteados)
        )
    raise ValueError("modelo_tipo invalido. Use: 'nn', 'tii', 'bayes', 'hybrid' ou 'fusion'.")


def executar_experimento(
    dados_binarios: np.ndarray,
    splits: int = 30,
    modelo_tipo: str = "hybrid",
    lr: float = 0.001,
    peso_nn: float = 0.6,
    top_k_hits: int = 20,
    min_train_size: int = 200,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    dados_binarios = np.asarray(dados_binarios, dtype=float)
    if dados_binarios.ndim != 2:
        raise ValueError("dados_binarios deve ser matriz 2D (rodadas x numeros).")

    n_rodadas, total_numeros = dados_binarios.shape
    if n_rodadas < 3:
        raise ValueError("Dados insuficientes para validacao walk-forward.")

    max_split = n_rodadas - 2
    min_train_size = int(max(2, min(min_train_size, max_split)))
    splits = int(max(1, splits))
    split_points = np.linspace(min_train_size, max_split, splits, dtype=int)
    split_points = np.unique(split_points)

    num_sorteados = int(np.mean(np.sum(dados_binarios, axis=1)))
    k_hits = min(int(top_k_hits), total_numeros)
    rng = np.random.default_rng(int(seed))

    resultados_modelo = []
    resultados_random = []
    log_losses = []
    briers = []
    aucs = []

    for split_idx in split_points:
        modelo = _criar_modelo(
            modelo_tipo=modelo_tipo,
            total_numeros=total_numeros,
            lr=lr,
            peso_nn=peso_nn,
            num_sorteados=num_sorteados,
        )

        if isinstance(modelo, FusionLotomaniaModel):
            modelo.fit_full(dados_binarios[:split_idx], verbose=False)
        else:
            for i in range(split_idx):
                modelo.train_one_step(dados_binarios[i])  # type: ignore[attr-defined]
                if hasattr(modelo, "update_weights") and (i + 1) < split_idx:
                    modelo.update_weights(dados_binarios[i + 1])  # type: ignore[attr-defined]

        y_pred = np.asarray(modelo.predict_scores(), dtype=float)
        real = np.zeros(total_numeros, dtype=float)
        real[np.where(dados_binarios[split_idx] == 1)[0]] = 1.0

        eps = 1e-8
        y_pred_clipped = np.clip(y_pred, eps, 1.0 - eps)
        log_loss = -np.mean(
            real * np.log(y_pred_clipped) + (1.0 - real) * np.log(1.0 - y_pred_clipped)
        )
        brier = np.mean((y_pred - real) ** 2)
        try:
            auc = roc_auc_score(real, y_pred)
        except Exception:
            auc = np.nan

        hits = float(np.sum(real[np.argsort(y_pred)[-k_hits:]]))
        rand_pred = rng.choice(total_numeros, k_hits, replace=False)
        hits_rand = float(np.sum(real[rand_pred]))

        resultados_modelo.append(hits)
        resultados_random.append(hits_rand)
        log_losses.append(float(log_loss))
        briers.append(float(brier))
        aucs.append(float(auc) if not np.isnan(auc) else np.nan)

    return (
        np.asarray(resultados_modelo, dtype=float),
        np.asarray(resultados_random, dtype=float),
        np.asarray(log_losses, dtype=float),
        np.asarray(briers, dtype=float),
        np.asarray(aucs, dtype=float),
    )


def benchmark_modelos_lotomania(
    dados_binarios: np.ndarray,
    modelos: tuple[str, ...] = ("bayes", "hybrid", "nn", "tii", "fusion"),
    splits: int = 20,
    lr: float = 0.001,
    peso_nn: float = 0.6,
    top_k_hits: int = 20,
    perm_n: int = 5000,
    seed: int = 42,
) -> dict:
    resumo: dict[str, dict] = {}
    for modelo_tipo in modelos:
        modelo_res, random_res, log_losses, briers, aucs = executar_experimento(
            dados_binarios,
            splits=splits,
            modelo_tipo=modelo_tipo,
            lr=lr,
            peso_nn=peso_nn,
            top_k_hits=top_k_hits,
            seed=seed,
        )
        m, lo, hi = _media_ic95(modelo_res)
        rm, rlo, rhi = _media_ic95(random_res)
        p_val = _paired_permutation_pvalue(modelo_res, random_res, n_perm=perm_n, seed=seed)
        d_eff = _cohen_d(modelo_res, random_res)
        resumo[modelo_tipo] = {
            "mean_hits": m,
            "ci95_low": lo,
            "ci95_high": hi,
            "random_mean_hits": rm,
            "random_ci95_low": rlo,
            "random_ci95_high": rhi,
            "p_value_vs_random": p_val,
            "cohen_d_vs_random": d_eff,
            "mean_log_loss": float(np.mean(log_losses)) if len(log_losses) > 0 else np.nan,
            "mean_brier": float(np.mean(briers)) if len(briers) > 0 else np.nan,
            "mean_auc": float(np.nanmean(aucs)) if len(aucs) > 0 else np.nan,
            "hits_by_split": modelo_res,
            "random_hits_by_split": random_res,
        }
    return resumo


def benchmark_robustez_multiseed(
    dados_binarios: np.ndarray,
    modelos: tuple[str, ...] = ("bayes", "hybrid", "nn", "tii", "fusion"),
    splits: int = 20,
    lr: float = 0.001,
    peso_nn: float = 0.6,
    top_k_hits: int = 20,
    seeds: tuple[int, ...] = (7, 13, 29, 43, 71),
    perm_n: int = 8000,
) -> dict:
    seeds = tuple(int(s) for s in seeds)
    por_seed: dict[int, dict] = {}

    for sd in seeds:
        por_seed[sd] = benchmark_modelos_lotomania(
            dados_binarios,
            modelos=modelos,
            splits=splits,
            lr=lr,
            peso_nn=peso_nn,
            top_k_hits=top_k_hits,
            perm_n=perm_n,
            seed=sd,
        )

    agregado: dict[str, dict] = {}
    for nome in modelos:
        hits_concat = np.concatenate(
            [np.asarray(por_seed[sd][nome]["hits_by_split"], dtype=float) for sd in seeds]
        )
        rand_concat = np.concatenate(
            [np.asarray(por_seed[sd][nome]["random_hits_by_split"], dtype=float) for sd in seeds]
        )

        m, lo, hi = _media_ic95(hits_concat)
        rm, rlo, rhi = _media_ic95(rand_concat)
        p_val = _paired_permutation_pvalue(hits_concat, rand_concat, n_perm=perm_n, seed=123)
        d_eff = _cohen_d(hits_concat, rand_concat)

        medias_por_seed = [float(por_seed[sd][nome]["mean_hits"]) for sd in seeds]
        pvals_por_seed = [float(por_seed[sd][nome]["p_value_vs_random"]) for sd in seeds]

        agregado[nome] = {
            "mean_hits_agg": m,
            "ci95_low_agg": lo,
            "ci95_high_agg": hi,
            "random_mean_hits_agg": rm,
            "random_ci95_low_agg": rlo,
            "random_ci95_high_agg": rhi,
            "p_value_vs_random_agg": p_val,
            "cohen_d_vs_random_agg": d_eff,
            "seed_means": medias_por_seed,
            "seed_p_values": pvals_por_seed,
            "n_points": int(hits_concat.size),
        }

    return {
        "seeds": seeds,
        "by_seed": por_seed,
        "aggregate": agregado,
    }


def executar_benchmark_completo(
    dados: np.ndarray,
    num_acertos: int = 20,
    splits: int = 20,
    lr: float = 0.001,
    peso_nn: float = 0.6,
) -> dict:
    diagnostico = diagnostico_estatistico_lotomania(
        dados,
        num_sorteados=num_acertos,
        alpha=0.05,
        chi2_mc_samples=5000,
        mi_permutations=2000,
        seed=42,
    )
    baseline_mc = simular_baseline_monte_carlo(
        n_sim=200000,
        total_numeros=dados.shape[1],
        num_sorteados=num_acertos,
        num_previsao=num_acertos,
        seed=42,
    )

    modelos = ("bayes", "hybrid", "nn", "tii", "fusion")
    relatorio = benchmark_modelos_lotomania(
        dados,
        modelos=modelos,
        splits=splits,
        lr=lr,
        peso_nn=peso_nn,
        top_k_hits=num_acertos,
        perm_n=5000,
        seed=42,
    )
    robust = benchmark_robustez_multiseed(
        dados,
        modelos=modelos,
        splits=splits,
        lr=lr,
        peso_nn=peso_nn,
        top_k_hits=num_acertos,
        seeds=(7, 13, 29, 43, 71),
        perm_n=8000,
    )

    return {
        "diagnostico": diagnostico,
        "baseline_mc": baseline_mc,
        "benchmark": relatorio,
        "robustez": robust,
    }


def benchmark_fusion_walkforward(
    x: np.ndarray,
    splits: int = 30,
    topk: int = 20,
    seeds: tuple[int, ...] = (7, 13, 29, 43, 71),
    cfg: FusionConfig = FusionConfig(),
) -> dict:
    x = np.asarray(x, dtype=float)
    t = x.shape[0]
    if t < 3:
        raise ValueError("Dados insuficientes para benchmark.")

    split_points = np.linspace(max(200, 2), t - 2, int(max(1, splits)), dtype=int)
    split_points = np.unique(split_points)

    all_runs = []
    for sd in seeds:
        rng = np.random.default_rng(int(sd))
        rows = []
        for split in split_points:
            model = FusionLotomaniaModel(cfg=cfg)
            model.fit_full(x[: split + 1], verbose=False)
            y_true_next = (x[split + 1] > 0.5).astype(float)
            y_prob = model.predict_scores()
            ll = log_loss_binary(y_true_next, y_prob)
            br = brier_score(y_true_next, y_prob)
            au = auc_score(y_true_next, y_prob)
            ht = hits_at_k(y_true_next, y_prob, topk)

            rand_idx = rng.choice(model.total_numeros, int(topk), replace=False)
            ht_rand = int(np.sum(y_true_next[rand_idx] > 0.5))
            rows.append((ll, br, au, ht, ht_rand))
        all_runs.append(np.asarray(rows, dtype=float))

    a = np.vstack(all_runs)
    return {
        "points": int(a.shape[0]),
        "logloss_mean": float(np.mean(a[:, 0])),
        "brier_mean": float(np.mean(a[:, 1])),
        "auc_mean": float(np.nanmean(a[:, 2])),
        "hits_mean": float(np.mean(a[:, 3])),
        "hits_random_mean": float(np.mean(a[:, 4])),
    }
