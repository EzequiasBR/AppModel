from __future__ import annotations

import numpy as np


def build_meta_features(sb: np.ndarray, st: np.ndarray, sn: np.ndarray) -> np.ndarray:
    """Build stacking features with shape (N, 9)."""
    sb = np.asarray(sb, dtype=float).reshape(-1)
    st = np.asarray(st, dtype=float).reshape(-1)
    sn = np.asarray(sn, dtype=float).reshape(-1)
    if not (sb.size == st.size == sn.size):
        raise ValueError(
            f"Scores com tamanhos diferentes: bayes={sb.size}, tii={st.size}, nn={sn.size}."
        )

    mean3 = (sb + st + sn) / 3.0
    max3 = np.maximum(np.maximum(sb, st), sn)
    min3 = np.minimum(np.minimum(sb, st), sn)

    z = np.column_stack(
        [
            sb,
            st,
            sn,
            sb * st,
            sb * sn,
            st * sn,
            mean3,
            max3,
            min3,
        ]
    )
    return z.astype(float, copy=False)

