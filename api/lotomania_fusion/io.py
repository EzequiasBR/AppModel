from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class XlsxLoadConfig:
    total_numeros: int = 100
    dezenas_por_sorteio: int = 20
    header_row_index: int = 6
    bola_prefix: str = "bola"
    strict_20: bool = True


def _normalize_colname(x: str) -> str:
    return str(x).strip().lower()


def load_lotomania_xlsx(path: str | Path, cfg: XlsxLoadConfig = XlsxLoadConfig()) -> np.ndarray:
    """Load official lotomania xlsx and return binary matrix with shape (T, 100)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Arquivo nao encontrado: {path}")

    df = pd.read_excel(path, header=cfg.header_row_index)

    cols_map = {_normalize_colname(c): c for c in df.columns}
    bola_cols: list[str] = []
    for i in range(1, cfg.dezenas_por_sorteio + 1):
        key = f"{cfg.bola_prefix} {i}".strip().lower()
        if key not in cols_map:
            raise ValueError(
                f"Coluna '{cfg.bola_prefix} {i}' nao encontrada. "
                f"Colunas detectadas: {list(df.columns)[:10]} ..."
            )
        bola_cols.append(cols_map[key])

    bolas = df[bola_cols].copy()
    total_rows = len(bolas)
    dados = np.zeros((total_rows, cfg.total_numeros), dtype=np.float32)

    for row_idx in range(total_rows):
        row = bolas.iloc[row_idx].values
        dezenas: list[int] = []
        for value in row:
            if pd.isna(value):
                continue
            try:
                n = int(value)
            except Exception:
                continue
            if 0 <= n < cfg.total_numeros:
                dezenas.append(n)

        if cfg.strict_20 and len(dezenas) != cfg.dezenas_por_sorteio:
            raise ValueError(
                f"Sanity-check falhou na linha {row_idx}: esperado {cfg.dezenas_por_sorteio} dezenas, "
                f"veio {len(dezenas)}. Valores: {row}"
            )

        for n in dezenas:
            dados[row_idx, n] = 1.0

    if cfg.strict_20:
        soma = dados.sum(axis=1)
        if not np.all(soma == cfg.dezenas_por_sorteio):
            raise ValueError("Sanity-check global falhou: nem todas as linhas tem 20 dezenas.")

    return dados


def carregar_dados_binarios_lotomania_oficial(
    arquivo_dados: str | Path, total_numeros: int = 100
) -> np.ndarray:
    cfg = XlsxLoadConfig(total_numeros=int(total_numeros), dezenas_por_sorteio=20, header_row_index=6)
    return load_lotomania_xlsx(arquivo_dados, cfg=cfg)


def carregar_dados_binarios(arquivo_dados: str | Path, total_numeros: int = 100) -> np.ndarray:
    return carregar_dados_binarios_lotomania_oficial(arquivo_dados=arquivo_dados, total_numeros=total_numeros)

