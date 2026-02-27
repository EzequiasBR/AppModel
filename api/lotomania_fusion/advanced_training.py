from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path
from typing import Callable

import json
import numpy as np

from .features import build_meta_features
from .metrics import auc_score, brier_score, hits_at_k, log_loss_binary
from .models.fusion import FusionConfig, FusionLotomaniaModel
from .serialization import dataclass_to_dict, save_model


@dataclass(frozen=True)
class AdvancedSearchSpace:
    meta_alphas: tuple[float, ...] = (1e-5, 1e-4, 5e-4, 1e-3)
    lambda_metas: tuple[float, ...] = (0.55, 0.7, 0.85)
    data_windows: tuple[int, ...] = (0, 2200, 1600, 1200)
    weight_sets: tuple[tuple[float, float, float], ...] = (
        (0.34, 0.33, 0.33),
        (0.45, 0.30, 0.25),
        (0.30, 0.45, 0.25),
        (0.25, 0.30, 0.45),
    )


@dataclass(frozen=True)
class RobustChallengeConfig:
    warmup: int = 200
    topk_hits: int = 20
    similar_hits_min: int = 3
    similar_hits_max: int = 7
    hard_neg_quantile: float = 0.80
    hard_negative_weight: float = 3.0
    hard_positive_weight: float = 2.0
    feature_noise: float = 0.01
    max_batches: int = 1200
    challenge_passes: int = 2
    seed: int = 42


def _normalize_weights(w_bayes: float, w_tii: float, w_nn: float) -> tuple[float, float, float]:
    w = np.asarray([w_bayes, w_tii, w_nn], dtype=float)
    w = np.clip(w, 0.0, None)
    if np.sum(w) <= 0.0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0
    w = w / np.sum(w)
    return float(w[0]), float(w[1]), float(w[2])


def _pick_window(x: np.ndarray, window: int) -> np.ndarray:
    window = int(window)
    if window <= 0 or window >= x.shape[0]:
        return x
    return x[-window:]


def _predict_from_bases(
    model: FusionLotomaniaModel,
    sb: np.ndarray,
    st: np.ndarray,
    sn: np.ndarray,
) -> np.ndarray:
    fallback = model._fallback_scores(sb, st, sn)
    if not model._meta_is_fitted:
        return fallback
    z = build_meta_features(sb, st, sn)
    p_meta = model._meta_prob(z)
    out = float(model.cfg.lambda_meta) * p_meta + (1.0 - float(model.cfg.lambda_meta)) * fallback
    return np.clip(out, 0.0, 1.0)


def _online_supervised_meta_step(
    model: FusionLotomaniaModel,
    sb: np.ndarray,
    st: np.ndarray,
    sn: np.ndarray,
    y_next: np.ndarray,
) -> None:
    ybin = (np.asarray(y_next, dtype=float).reshape(-1) > 0.5).astype(int)
    z = build_meta_features(sb, st, sn)
    model.nn.update_supervised(y_next)
    if not model._meta_is_fitted:
        model.meta.partial_fit(z, ybin, classes=np.array([0, 1], dtype=int))
        model._meta_is_fitted = True
    else:
        model.meta.partial_fit(z, ybin)


def _challenge_sample_weights(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cfg: RobustChallengeConfig,
) -> np.ndarray:
    y_true = (np.asarray(y_true, dtype=float).reshape(-1) > 0.5).astype(int)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)

    q = float(np.clip(cfg.hard_neg_quantile, 0.5, 0.99))
    q_hi = float(np.quantile(y_pred, q))
    q_lo = float(np.quantile(y_pred, 1.0 - q))

    w = np.ones_like(y_pred, dtype=float)
    hard_neg = (y_pred >= q_hi) & (y_true == 0)
    hard_pos = (y_pred <= q_lo) & (y_true == 1)
    w[hard_neg] *= float(max(1.0, cfg.hard_negative_weight))
    w[hard_pos] *= float(max(1.0, cfg.hard_positive_weight))
    return w


def _collect_challenge_batches(
    x: np.ndarray,
    cfg: FusionConfig,
    challenge_cfg: RobustChallengeConfig,
) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray]], dict]:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("X deve ser matriz 2D (rodadas x numeros).")
    if x.shape[0] < 3:
        return [], {"selected_batches": 0, "selected_rows": [], "hits_mean_selected": np.nan}

    replay = FusionLotomaniaModel(cfg=cfg)
    rng = np.random.default_rng(int(challenge_cfg.seed))

    warmup = int(max(1, min(int(challenge_cfg.warmup), x.shape[0] - 2)))
    sim_lo = int(min(challenge_cfg.similar_hits_min, challenge_cfg.similar_hits_max))
    sim_hi = int(max(challenge_cfg.similar_hits_min, challenge_cfg.similar_hits_max))

    batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    selected_rows: list[int] = []
    selected_hits: list[float] = []

    for t in range(x.shape[0] - 1):
        replay.partial_fit(x[t])
        sb, st, sn = replay._base_scores()
        y_pred = _predict_from_bases(replay, sb, st, sn)
        y_next = (x[t + 1] > 0.5).astype(int)

        if (t + 1) >= warmup:
            h = int(hits_at_k(y_next, y_pred, int(challenge_cfg.topk_hits)))
            if sim_lo <= h <= sim_hi:
                z = build_meta_features(sb, st, sn)
                noise_std = float(max(0.0, challenge_cfg.feature_noise))
                if noise_std > 0.0:
                    z = z + rng.normal(0.0, noise_std, size=z.shape)
                w = _challenge_sample_weights(y_true=y_next, y_pred=y_pred, cfg=challenge_cfg)
                batches.append((z.astype(float), y_next.astype(int), w.astype(float)))
                selected_rows.append(int(t + 1))
                selected_hits.append(float(h))
                if len(batches) >= int(max(1, challenge_cfg.max_batches)):
                    break

        _online_supervised_meta_step(replay, sb, st, sn, x[t + 1])

    report = {
        "selected_batches": int(len(batches)),
        "selected_rows": selected_rows,
        "hits_mean_selected": float(np.mean(selected_hits)) if len(selected_hits) > 0 else np.nan,
    }
    return batches, report


def apply_challenge_retraining(
    model: FusionLotomaniaModel,
    x: np.ndarray,
    challenge_cfg: RobustChallengeConfig = RobustChallengeConfig(),
    progress_fn: Callable[[str], None] | None = None,
) -> dict:
    if not isinstance(model, FusionLotomaniaModel):
        raise TypeError("model deve ser FusionLotomaniaModel.")

    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("X deve ser matriz 2D (rodadas x numeros).")
    if x.shape[0] < 3:
        return {
            "selected_batches": 0,
            "challenge_passes": int(max(1, challenge_cfg.challenge_passes)),
            "updates_applied": 0,
            "hits_mean_selected": np.nan,
        }

    batches, collect_report = _collect_challenge_batches(
        x=x,
        cfg=model.cfg,
        challenge_cfg=challenge_cfg,
    )
    passes = int(max(1, challenge_cfg.challenge_passes))
    updates_applied = 0

    if len(batches) == 0:
        out = dict(collect_report)
        out.update({"challenge_passes": passes, "updates_applied": 0})
        return out

    for p in range(passes):
        if progress_fn is not None:
            progress_fn(f"[robust] pass {p+1}/{passes} | batches={len(batches)}")
        for z, ybin, w in batches:
            if not model._meta_is_fitted:
                model.meta.partial_fit(z, ybin, classes=np.array([0, 1], dtype=int), sample_weight=w)
                model._meta_is_fitted = True
            else:
                model.meta.partial_fit(z, ybin, sample_weight=w)
            updates_applied += 1

    out = dict(collect_report)
    out.update({"challenge_passes": passes, "updates_applied": int(updates_applied)})
    return out


def benchmark_fusion_walkforward_robust(
    x: np.ndarray,
    splits: int = 30,
    topk: int = 20,
    seeds: tuple[int, ...] = (7, 13, 29, 43, 71),
    cfg: FusionConfig = FusionConfig(),
    challenge_cfg: RobustChallengeConfig = RobustChallengeConfig(),
    progress_fn: Callable[[str], None] | None = None,
) -> dict:
    x = np.asarray(x, dtype=float)
    t = x.shape[0]
    if t < 3:
        raise ValueError("Dados insuficientes para benchmark robusto.")

    split_points = np.linspace(max(2, min(200, t - 2)), t - 2, int(max(1, splits)), dtype=int)
    split_points = np.unique(split_points)

    all_runs = []
    all_selected_batches: list[float] = []

    for sd in seeds:
        rng = np.random.default_rng(int(sd))
        rows = []
        for split in split_points:
            train_x = x[: split + 1]
            model = FusionLotomaniaModel(cfg=cfg)
            model.fit_full(train_x, verbose=False)
            robust_report = apply_challenge_retraining(
                model,
                train_x,
                challenge_cfg=challenge_cfg,
                progress_fn=None,
            )
            all_selected_batches.append(float(robust_report.get("selected_batches", 0)))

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
        if progress_fn is not None:
            progress_fn(f"[robust-bench] seed={sd} done | points={len(rows)}")

    a = np.vstack(all_runs)
    return {
        "points": int(a.shape[0]),
        "logloss_mean": float(np.mean(a[:, 0])),
        "brier_mean": float(np.mean(a[:, 1])),
        "auc_mean": float(np.nanmean(a[:, 2])),
        "hits_mean": float(np.mean(a[:, 3])),
        "hits_random_mean": float(np.mean(a[:, 4])),
        "selected_batches_mean": float(np.mean(all_selected_batches))
        if len(all_selected_batches) > 0
        else 0.0,
    }


def _iter_fusion_candidates(
    base_cfg: FusionConfig,
    search: AdvancedSearchSpace,
    max_trials: int,
) -> list[dict]:
    candidates: list[dict] = []
    for (meta_alpha, lambda_meta, window, weights) in product(
        search.meta_alphas,
        search.lambda_metas,
        search.data_windows,
        search.weight_sets,
    ):
        wb, wt, wn = _normalize_weights(*weights)
        cfg = FusionConfig(
            total_numeros=base_cfg.total_numeros,
            dezenas_por_sorteio=base_cfg.dezenas_por_sorteio,
            meta_alpha=float(meta_alpha),
            lambda_meta=float(lambda_meta),
            w_bayes=wb,
            w_tii=wt,
            w_nn=wn,
            random_state=base_cfg.random_state,
        )
        candidates.append({"cfg": cfg, "window": int(window)})
        if len(candidates) >= int(max_trials):
            break
    return candidates


def _evaluate_fusion_cfg_walkforward(
    x: np.ndarray,
    cfg: FusionConfig,
    window: int,
    splits: int,
    topk: int,
    seeds: tuple[int, ...],
    min_train_size: int,
) -> dict:
    xw = _pick_window(np.asarray(x, dtype=float), window=window)
    t = xw.shape[0]
    if t < 3:
        raise ValueError("Janela selecionada sem dados suficientes para validacao.")

    max_split = t - 2
    min_train = int(max(2, min(int(min_train_size), max_split)))
    split_points = np.linspace(min_train, max_split, int(max(1, splits)), dtype=int)
    split_points = np.unique(split_points)

    all_rows = []
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        rows = []
        for split in split_points:
            np.random.seed(int(cfg.random_state) + int(seed) + int(split))
            model = FusionLotomaniaModel(cfg=cfg)
            model.fit_full(xw[: split + 1], verbose=False)
            y_true_next = (xw[split + 1] > 0.5).astype(float)
            y_prob = model.predict_scores()

            ll = log_loss_binary(y_true_next, y_prob)
            br = brier_score(y_true_next, y_prob)
            au = auc_score(y_true_next, y_prob)
            ht = hits_at_k(y_true_next, y_prob, topk)

            rand_idx = rng.choice(model.total_numeros, int(topk), replace=False)
            ht_rand = int(np.sum(y_true_next[rand_idx] > 0.5))
            rows.append((ll, br, au, ht, ht_rand))
        all_rows.append(np.asarray(rows, dtype=float))

    a = np.vstack(all_rows)
    return {
        "points": int(a.shape[0]),
        "logloss_mean": float(np.mean(a[:, 0])),
        "brier_mean": float(np.mean(a[:, 1])),
        "auc_mean": float(np.nanmean(a[:, 2])),
        "hits_mean": float(np.mean(a[:, 3])),
        "hits_random_mean": float(np.mean(a[:, 4])),
        "hits_gain": float(np.mean(a[:, 3] - a[:, 4])),
        "window_rows": int(xw.shape[0]),
    }


def _rank_key(item: dict) -> tuple[float, float, float, float, float]:
    return (
        float(item["metrics"]["hits_gain"]),
        float(item["metrics"]["hits_mean"]),
        float(item["metrics"]["auc_mean"]),
        -float(item["metrics"]["brier_mean"]),
        -float(item["metrics"]["logloss_mean"]),
    )


def train_fusion_advanced(
    x: np.ndarray,
    out_dir: str | Path,
    *,
    base_cfg: FusionConfig = FusionConfig(),
    search_space: AdvancedSearchSpace = AdvancedSearchSpace(),
    splits: int = 12,
    topk: int = 20,
    seeds: tuple[int, ...] = (7, 13),
    min_train_size: int = 200,
    max_trials: int = 36,
    top_models: int = 3,
    progress_fn: Callable[[str], None] | None = None,
) -> dict:
    x = np.asarray(x, dtype=float)
    if x.ndim != 2:
        raise ValueError("X deve ser matriz 2D (rodadas x numeros).")
    if x.shape[0] < 3:
        raise ValueError("Dados insuficientes para treino avancado.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    candidates = _iter_fusion_candidates(base_cfg, search_space, max_trials=max_trials)
    if len(candidates) == 0:
        raise ValueError("Espaco de busca vazio.")

    evaluated: list[dict] = []
    for i, cand in enumerate(candidates, start=1):
        cfg = cand["cfg"]
        window = int(cand["window"])
        if progress_fn is not None:
            progress_fn(
                f"[train-advanced] avaliando {i}/{len(candidates)} | "
                f"window={window} meta_alpha={cfg.meta_alpha} lambda_meta={cfg.lambda_meta}"
            )
        metrics = _evaluate_fusion_cfg_walkforward(
            x=x,
            cfg=cfg,
            window=window,
            splits=splits,
            topk=topk,
            seeds=tuple(int(s) for s in seeds),
            min_train_size=min_train_size,
        )
        evaluated.append(
            {
                "cfg": cfg,
                "window": window,
                "metrics": metrics,
            }
        )

    ranked = sorted(evaluated, key=_rank_key, reverse=True)
    n_to_save = int(max(1, min(int(top_models), len(ranked))))

    saved_models: list[dict] = []
    for rank in range(1, n_to_save + 1):
        row = ranked[rank - 1]
        cfg = row["cfg"]
        window = int(row["window"])
        xw = _pick_window(x, window=window)

        np.random.seed(int(cfg.random_state) + rank)
        model = FusionLotomaniaModel(cfg=cfg)
        model.fit_full(xw, verbose=False)

        model_path = out_path / f"fusion_advanced_rank{rank}.pkl"
        meta = {
            "rank": rank,
            "trained_rows": int(xw.shape[0]),
            "full_rows_available": int(x.shape[0]),
            "window": window,
            "fusion_config": dataclass_to_dict(cfg),
            "validation_metrics": dict(row["metrics"]),
            "search_space": asdict(search_space),
        }
        save_model(model, model_path, meta=meta)
        saved_models.append(
            {
                "rank": rank,
                "path": str(model_path),
                "window": window,
                "metrics": dict(row["metrics"]),
                "fusion_config": dataclass_to_dict(cfg),
            }
        )
        if progress_fn is not None:
            progress_fn(f"[train-advanced] modelo rank {rank} salvo em {model_path}")

    leaderboard = []
    for idx, row in enumerate(ranked, start=1):
        leaderboard.append(
            {
                "rank": idx,
                "window": int(row["window"]),
                "fusion_config": dataclass_to_dict(row["cfg"]),
                "metrics": dict(row["metrics"]),
            }
        )

    leaderboard_path = out_path / "fusion_advanced_leaderboard.json"
    with open(leaderboard_path, "w", encoding="utf-8") as fh:
        json.dump(leaderboard, fh, indent=2, ensure_ascii=True)

    summary = {
        "tested_candidates": int(len(ranked)),
        "saved_models": saved_models,
        "best_model_path": saved_models[0]["path"],
        "leaderboard_path": str(leaderboard_path),
    }
    return summary
