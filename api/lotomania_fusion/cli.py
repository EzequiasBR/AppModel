from __future__ import annotations

from pathlib import Path

import numpy as np
import typer

from .advanced_training import (
    AdvancedSearchSpace,
    RobustChallengeConfig,
    apply_challenge_retraining,
    benchmark_fusion_walkforward_robust,
    train_fusion_advanced,
)
from .benchmark import benchmark_fusion_walkforward
from .io import load_lotomania_xlsx
from .models.fusion import FusionConfig, FusionLotomaniaModel
from .serialization import dataclass_to_dict, load_model, save_model

app = typer.Typer(help="Lotomania Fusion CLI (Bayes + TII + NN + SGD meta).")


def _ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


@app.command()
def train(
    xlsx: Path = typer.Option(..., help="Path to XLSX with columns bola 1..bola 20."),
    model_out: Path = typer.Option(..., help="Output .pkl model path."),
    meta_alpha: float = typer.Option(1e-4, help="L2 alpha for SGD meta model."),
    lambda_meta: float = typer.Option(0.7, help="Final blend lambda for meta output."),
    w_bayes: float = typer.Option(0.34, help="Fallback weight for Bayes."),
    w_tii: float = typer.Option(0.33, help="Fallback weight for TII."),
    w_nn: float = typer.Option(0.33, help="Fallback weight for NN."),
    random_state: int = typer.Option(42, help="Random seed for meta model."),
    verbose: bool = typer.Option(True, help="Verbose train logs."),
):
    x = load_lotomania_xlsx(xlsx)
    cfg = FusionConfig(
        meta_alpha=meta_alpha,
        lambda_meta=lambda_meta,
        w_bayes=w_bayes,
        w_tii=w_tii,
        w_nn=w_nn,
        random_state=random_state,
    )
    model = FusionLotomaniaModel(cfg)
    model.fit_full(x, verbose=verbose)

    _ensure_parent(model_out)
    meta = {
        "trained_rows": int(x.shape[0]),
        "xlsx_name": str(xlsx.name),
        "fusion_config": dataclass_to_dict(cfg),
    }
    save_model(model, model_out, meta=meta)

    typer.echo(f"OK: modelo salvo em {model_out}")
    typer.echo(f"Rodadas treinadas: {x.shape[0]}")
    typer.echo(f"Seen steps: {model.seen_steps}")


@app.command("train-advanced")
def train_advanced(
    xlsx: Path = typer.Option(..., help="Path to XLSX with columns bola 1..bola 20."),
    out_dir: Path = typer.Option(
        Path("models/advanced"),
        help="Directory to save ranked advanced models.",
    ),
    splits: int = typer.Option(12, help="Walk-forward split points per candidate."),
    topk: int = typer.Option(20, help="Hits@K for candidate ranking."),
    seeds: list[int] = typer.Option([7, 13], help="Seeds used in validation."),
    min_train_size: int = typer.Option(200, help="Minimum train size in each walk-forward split."),
    max_trials: int = typer.Option(36, help="Maximum candidate configurations to test."),
    top_models: int = typer.Option(3, help="How many best models to save."),
    data_windows: list[int] = typer.Option(
        [0, 2200, 1600, 1200],
        help="History windows (0 means full history). Repeat option for custom list.",
    ),
    meta_alphas: list[float] = typer.Option(
        [1e-5, 1e-4, 5e-4, 1e-3],
        help="Meta-model alphas. Repeat option for custom list.",
    ),
    lambda_metas: list[float] = typer.Option(
        [0.55, 0.7, 0.85],
        help="Lambda mix candidates. Repeat option for custom list.",
    ),
    verbose: bool = typer.Option(True, help="Verbose logs."),
):
    x = load_lotomania_xlsx(xlsx).astype(float)
    search = AdvancedSearchSpace(
        meta_alphas=tuple(float(a) for a in meta_alphas),
        lambda_metas=tuple(float(v) for v in lambda_metas),
        data_windows=tuple(int(w) for w in data_windows),
    )
    summary = train_fusion_advanced(
        x=x,
        out_dir=out_dir,
        base_cfg=FusionConfig(),
        search_space=search,
        splits=splits,
        topk=topk,
        seeds=tuple(int(s) for s in seeds),
        min_train_size=min_train_size,
        max_trials=max_trials,
        top_models=top_models,
        progress_fn=typer.echo if verbose else None,
    )

    typer.echo("\n=== ADVANCED TRAIN DONE ===")
    typer.echo(f"Candidates tested: {summary['tested_candidates']}")
    typer.echo(f"Leaderboard: {summary['leaderboard_path']}")
    typer.echo(f"Best model: {summary['best_model_path']}")
    for item in summary["saved_models"]:
        m = item["metrics"]
        typer.echo(
            "rank={rank} | path={path} | hits={hits:.4f} | random={rand:.4f} | auc={auc:.6f}".format(
                rank=item["rank"],
                path=item["path"],
                hits=float(m["hits_mean"]),
                rand=float(m["hits_random_mean"]),
                auc=float(m["auc_mean"]),
            )
        )


@app.command()
def update(
    model: Path = typer.Option(..., help="Existing .pkl model path."),
    xlsx: Path = typer.Option(..., help="Updated XLSX path."),
    force_from_row: int = typer.Option(-1, help="Force update start row if >= 0."),
    verbose: bool = typer.Option(True, help="Verbose update logs."),
):
    m, meta = load_model(model)
    if not isinstance(m, FusionLotomaniaModel):
        raise ValueError("Arquivo nao contem FusionLotomaniaModel.")

    x = load_lotomania_xlsx(xlsx)
    trained_rows = int(meta.get("trained_rows", 0))
    start = trained_rows if force_from_row < 0 else int(force_from_row)
    if start >= x.shape[0]:
        typer.echo("Nada para atualizar: XLSX nao tem linhas novas.")
        return

    if verbose:
        typer.echo(f"[update] trained_rows={trained_rows} | start={start} | total={x.shape[0]}")
    m.fit_incremental(x, start=start, verbose=verbose)

    meta["trained_rows"] = int(x.shape[0])
    meta["xlsx_name"] = str(xlsx.name)
    save_model(m, model, meta=meta)

    typer.echo(f"OK: modelo atualizado e salvo em {model}")
    typer.echo(f"Rodadas agora: {x.shape[0]}")


@app.command()
def predict(
    model: Path = typer.Option(..., help="Model .pkl path."),
    topk: int = typer.Option(20, help="Return top-k indices."),
    games: int = typer.Option(0, help="How many games to generate (0 disables)."),
    numbers_per_game: int = typer.Option(50, help="Numbers per game."),
    seed: int = typer.Option(42, help="Random seed."),
    noise: float = typer.Option(0.002, help="Noise for game diversity."),
):
    m, _meta = load_model(model)
    if not isinstance(m, FusionLotomaniaModel):
        raise ValueError("Arquivo nao contem FusionLotomaniaModel.")

    idx = m.predict_topk(topk)
    idx_sorted = np.sort(idx)
    typer.echo(f"Top-{topk} (sorted): {idx_sorted.tolist()}")

    if games and games > 0:
        generated_games, _scores = m.generate_games(
            games, numbers_per_game, seed=seed, noise=noise
        )
        typer.echo(f"\nJogos ({games} x {numbers_per_game} numeros):")
        for i, jogo in enumerate(generated_games, start=1):
            typer.echo(f"Jogo {i}: {jogo}")


@app.command()
def benchmark(
    xlsx: Path = typer.Option(..., help="Historical XLSX path."),
    splits: int = typer.Option(30, help="Walk-forward split points."),
    topk: int = typer.Option(20, help="Hits@K."),
    seeds: list[int] = typer.Option([7, 13, 29, 43, 71], help="Benchmark seeds."),
):
    x = load_lotomania_xlsx(xlsx).astype(float)
    result = benchmark_fusion_walkforward(
        x=x,
        splits=splits,
        topk=topk,
        seeds=tuple(seeds),
        cfg=FusionConfig(),
    )
    typer.echo("\n=== BENCHMARK (Fusion) ===")
    typer.echo(f"Pontos: {result['points']}")
    typer.echo(f"LogLoss mean: {result['logloss_mean']:.6f}")
    typer.echo(f"Brier mean: {result['brier_mean']:.6f}")
    typer.echo(f"AUC mean: {result['auc_mean']:.6f}")
    typer.echo(f"Hits@{topk} mean: {result['hits_mean']:.4f} | Random mean: {result['hits_random_mean']:.4f}")


@app.command("retrain-robust")
def retrain_robust(
    xlsx: Path = typer.Option(..., help="Historical XLSX path used for retrain and validation."),
    model_out: Path = typer.Option(
        Path("models/advanced/fusion_robust.pkl"),
        help="Output robust model path.",
    ),
    splits: int = typer.Option(20, help="Walk-forward splits for validation."),
    topk: int = typer.Option(20, help="Hits@K metric."),
    seeds: list[int] = typer.Option([7, 13, 29], help="Validation seeds."),
    warmup: int = typer.Option(200, help="Warmup rounds before selecting similar-hits cases."),
    similar_hits_min: int = typer.Option(3, help="Lower bound for similar-hits filter."),
    similar_hits_max: int = typer.Option(7, help="Upper bound for similar-hits filter."),
    hard_neg_quantile: float = typer.Option(0.80, help="Quantile for hard-negative emphasis."),
    hard_negative_weight: float = typer.Option(3.0, help="Sample weight for hard negatives."),
    hard_positive_weight: float = typer.Option(2.0, help="Sample weight for hard positives."),
    feature_noise: float = typer.Option(0.01, help="Noise added to meta-features in challenge stage."),
    max_batches: int = typer.Option(1200, help="Maximum challenge batches."),
    challenge_passes: int = typer.Option(2, help="How many challenge retraining passes."),
    verbose: bool = typer.Option(True, help="Verbose logs."),
):
    x = load_lotomania_xlsx(xlsx).astype(float)
    cfg = FusionConfig()
    challenge_cfg = RobustChallengeConfig(
        warmup=warmup,
        topk_hits=topk,
        similar_hits_min=similar_hits_min,
        similar_hits_max=similar_hits_max,
        hard_neg_quantile=hard_neg_quantile,
        hard_negative_weight=hard_negative_weight,
        hard_positive_weight=hard_positive_weight,
        feature_noise=feature_noise,
        max_batches=max_batches,
        challenge_passes=challenge_passes,
        seed=42,
    )

    if verbose:
        typer.echo("[robust] benchmark baseline")
    baseline = benchmark_fusion_walkforward(
        x=x,
        splits=splits,
        topk=topk,
        seeds=tuple(int(s) for s in seeds),
        cfg=cfg,
    )

    if verbose:
        typer.echo("[robust] treino base + desafios")
    model = FusionLotomaniaModel(cfg=cfg)
    model.fit_full(x, verbose=False)
    robust_report = apply_challenge_retraining(
        model,
        x,
        challenge_cfg=challenge_cfg,
        progress_fn=typer.echo if verbose else None,
    )

    if verbose:
        typer.echo("[robust] benchmark robusto")
    robust = benchmark_fusion_walkforward_robust(
        x=x,
        splits=splits,
        topk=topk,
        seeds=tuple(int(s) for s in seeds),
        cfg=cfg,
        challenge_cfg=challenge_cfg,
        progress_fn=typer.echo if verbose else None,
    )

    _ensure_parent(model_out)
    meta = {
        "trained_rows": int(x.shape[0]),
        "xlsx_name": str(xlsx.name),
        "fusion_config": dataclass_to_dict(cfg),
        "robust_challenge_config": dataclass_to_dict(challenge_cfg),
        "robust_retrain_report": robust_report,
        "baseline_benchmark": baseline,
        "robust_benchmark": robust,
    }
    save_model(model, model_out, meta=meta)

    typer.echo("\n=== ROBUST RETRAIN DONE ===")
    typer.echo(f"Model saved: {model_out}")
    typer.echo(
        f"Selected challenge batches: {int(robust_report.get('selected_batches', 0))} | "
        f"updates: {int(robust_report.get('updates_applied', 0))}"
    )
    typer.echo(
        "Baseline hits@{k}: {a:.4f} | Robust hits@{k}: {b:.4f} | Random: {r:.4f}".format(
            k=topk,
            a=float(baseline["hits_mean"]),
            b=float(robust["hits_mean"]),
            r=float(robust["hits_random_mean"]),
        )
    )
    typer.echo(
        "Baseline AUC: {a:.6f} | Robust AUC: {b:.6f}".format(
            a=float(baseline["auc_mean"]),
            b=float(robust["auc_mean"]),
        )
    )


if __name__ == "__main__":
    app()
