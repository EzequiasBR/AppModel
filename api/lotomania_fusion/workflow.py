from __future__ import annotations

from pathlib import Path

import numpy as np

from .benchmark import _criar_modelo
from .io import carregar_dados_binarios_lotomania_oficial
from .models.fusion import FusionLotomaniaModel
from .serialization import load_model, save_model


def _resolver_arquivo_dados(base_dir: str | Path | None = None) -> Path:
    if base_dir is None:
        base = Path(__file__).resolve().parent.parent
    else:
        base = Path(base_dir)

    fixo = base / "loto_mania_asloterias_ate_concurso_2892_sorteio.xlsx"
    if fixo.exists():
        return fixo

    candidatos = sorted(
        base.glob("loto_mania_asloterias_ate_concurso_*_sorteio.xlsx"),
        key=lambda p: p.name,
    )
    if not candidatos:
        raise FileNotFoundError(
            "Arquivo de dados nao encontrado. Esperado "
            "'loto_mania_asloterias_ate_concurso_*_sorteio.xlsx' no diretorio do projeto."
        )
    return candidatos[-1]


def resolver_arquivo_dados(base_dir: str | Path | None = None) -> Path:
    return _resolver_arquivo_dados(base_dir=base_dir)


def carregar_dados_binarios(arquivo_dados: str | Path, total_numeros: int = 100) -> np.ndarray:
    return carregar_dados_binarios_lotomania_oficial(
        arquivo_dados=arquivo_dados,
        total_numeros=total_numeros,
    )


def treinar_modelo_em_todo_historico(
    dados_binarios: np.ndarray,
    modelo_tipo: str = "bayes",
    lr: float = 0.001,
    peso_nn: float = 0.6,
    verbose: bool = False,
    log_interval: int = 500,
):
    x = np.asarray(dados_binarios, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("dados_binarios precisa ter ao menos 2 linhas.")

    total_numeros = int(x.shape[1])
    num_sorteados = int(np.mean(np.sum(x, axis=1)))
    modelo = _criar_modelo(
        modelo_tipo=modelo_tipo,
        total_numeros=total_numeros,
        lr=lr,
        peso_nn=peso_nn,
        num_sorteados=num_sorteados,
    )

    total = int(x.shape[0])
    log_interval = int(max(1, log_interval))
    if verbose:
        print(f"[treino] iniciando | modelo={modelo_tipo} | rodadas={total}")

    if isinstance(modelo, FusionLotomaniaModel):
        modelo.fit_full(x, verbose=verbose)
        if verbose:
            print("[treino] concluido")
        return modelo

    for i in range(total):
        modelo.train_one_step(x[i])  # type: ignore[attr-defined]
        if hasattr(modelo, "update_weights") and (i + 1) < total:
            modelo.update_weights(x[i + 1])  # type: ignore[attr-defined]
        if verbose and (((i + 1) % log_interval == 0) or ((i + 1) == total)):
            pct = (100.0 * (i + 1)) / total
            print(f"[treino] {i + 1}/{total} ({pct:.1f}%)")

    if verbose:
        print("[treino] concluido")
    return modelo


def atualizar_modelo_com_historico(
    modelo,
    dados_binarios: np.ndarray,
    start_idx: int = 0,
    verbose: bool = False,
    log_interval: int = 500,
):
    x = np.asarray(dados_binarios, dtype=float)
    if x.ndim != 2 or x.shape[0] < 1:
        raise ValueError("dados_binarios precisa ter ao menos 1 linha.")

    n = int(x.shape[0])
    start_idx = int(max(0, min(start_idx, n)))
    total = n - start_idx
    log_interval = int(max(1, log_interval))

    if verbose:
        print(f"[atualizacao] iniciando | novas_rodadas={total} | inicio={start_idx} | fim={n}")
    if total <= 0:
        if verbose:
            print("[atualizacao] nenhuma rodada nova para processar")
        return modelo, n

    if isinstance(modelo, FusionLotomaniaModel):
        modelo.fit_incremental(x, start=start_idx, verbose=verbose)
        if verbose:
            print("[atualizacao] concluida")
        return modelo, n

    for i in range(start_idx, n):
        modelo.train_one_step(x[i])  # type: ignore[attr-defined]
        if hasattr(modelo, "update_weights") and (i + 1) < n:
            modelo.update_weights(x[i + 1])  # type: ignore[attr-defined]
        proc = (i - start_idx) + 1
        if verbose and ((proc % log_interval == 0) or (i == n - 1)):
            pct = (100.0 * proc) / total
            print(f"[atualizacao] {proc}/{total} ({pct:.1f}%)")

    if verbose:
        print("[atualizacao] concluida")
    return modelo, n


def resumo_modelo_treinado(modelo) -> dict:
    out = {"classe": type(modelo).__name__}

    if hasattr(modelo, "predict_scores"):
        try:
            s = np.asarray(modelo.predict_scores(), dtype=float).reshape(-1)
            out["scores_mean"] = float(np.mean(s))
            out["scores_std"] = float(np.std(s))
            out["scores_min"] = float(np.min(s))
            out["scores_max"] = float(np.max(s))
            out["top10_indices"] = np.argsort(s)[-10:].astype(int).tolist()
        except Exception:
            pass

    if hasattr(modelo, "t"):
        try:
            out["t"] = int(modelo.t)
        except Exception:
            pass
    if hasattr(modelo, "frequency"):
        try:
            f = np.asarray(modelo.frequency, dtype=float).reshape(-1)
            out["frequency_sum"] = float(np.sum(f))
        except Exception:
            pass
    if hasattr(modelo, "sequence_memory"):
        try:
            out["sequence_len"] = int(len(modelo.sequence_memory))
        except Exception:
            pass
    return out


def salvar_modelo_treinado(modelo, caminho_modelo: str | Path, modelo_tipo: str, meta: dict | None = None) -> None:
    meta_payload = {} if meta is None else dict(meta)
    meta_payload["modelo_tipo"] = str(modelo_tipo)
    save_model(modelo, caminho_modelo, meta=meta_payload)


def carregar_modelo_treinado(caminho_modelo: str | Path):
    model, meta = load_model(caminho_modelo)
    meta_out = dict(meta)
    modelo_tipo = str(meta_out.pop("modelo_tipo", "desconhecido"))
    return model, modelo_tipo, meta_out


def gerar_jogos_palpite(
    modelo,
    num_jogos: int = 5,
    numeros_por_jogo: int = 50,
    seed: int = 42,
    ruido: float = 0.002,
) -> tuple[list[list[int]], np.ndarray]:
    scores = np.asarray(modelo.predict_scores(), dtype=float).reshape(-1)
    total_numeros = int(scores.size)
    numeros_por_jogo = int(numeros_por_jogo)
    num_jogos = int(num_jogos)
    if numeros_por_jogo <= 0 or numeros_por_jogo > total_numeros:
        raise ValueError("numeros_por_jogo invalido.")
    if num_jogos <= 0:
        raise ValueError("num_jogos deve ser > 0.")

    scores = np.clip(scores, 0.0, None)
    if np.all(scores <= 0):
        scores = np.ones_like(scores)
    base_probs = scores / np.sum(scores)

    rng = np.random.default_rng(int(seed))
    jogos = []

    top = np.sort(np.argsort(scores)[-numeros_por_jogo:])
    jogos.append(top.astype(int).tolist())

    for _ in range(num_jogos - 1):
        pert = base_probs + rng.normal(0.0, float(ruido), size=base_probs.size)
        pert = np.clip(pert, 1e-12, None)
        pert = pert / np.sum(pert)
        chosen = np.sort(rng.choice(total_numeros, size=numeros_por_jogo, replace=False, p=pert))
        jogos.append(chosen.astype(int).tolist())

    return jogos, scores


def salvar_jogos_excel(jogos: list[list[int]], caminho_saida: str | Path) -> None:
    import pandas as pd

    if len(jogos) == 0:
        return
    ncols = len(jogos[0])
    cols = [f"N{i + 1}" for i in range(ncols)]
    df = pd.DataFrame(jogos, columns=cols)
    df.to_excel(caminho_saida, index=False)
