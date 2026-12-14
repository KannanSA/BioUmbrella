"""Compressed expression matrices and tabular side files."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def save_matrix(path: Path, frame: pd.DataFrame) -> None:
    """Save a samples-by-genes (or genes-by-samples) frame as float32 npz."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        values=frame.to_numpy(dtype=np.float32),
        index=np.asarray(frame.index.astype(str).tolist(), dtype="U"),
        columns=np.asarray(frame.columns.astype(str).tolist(), dtype="U"),
    )


def load_matrix(path: Path) -> pd.DataFrame:
    with np.load(path, allow_pickle=False) as blob:
        values = blob["values"]
        index = blob["index"]
        columns = blob["columns"]
    return pd.DataFrame(values, index=index.astype(str), columns=columns.astype(str))
