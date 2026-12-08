"""Persistencia local de snapshots de cuotas en CSV."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"


def save_odds_snapshot(
    odds: pd.DataFrame,
    data_dir: Path = DEFAULT_DATA_DIR,
    captured_at: datetime | None = None,
) -> Path:
    """Guarda una captura CSV con timestamp; no sobrescribe snapshots anteriores."""
    if odds.empty:
        raise ValueError("No hay cuotas para guardar.")
    timestamp = captured_at or datetime.now(timezone.utc)
    if timestamp.tzinfo is None:
        raise ValueError("captured_at debe incluir zona horaria.")

    output_dir = data_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    filename = timestamp.astimezone(timezone.utc).strftime("odds_%Y%m%dT%H%M%S_%fZ.csv")
    output_path = output_dir / filename
    if output_path.exists():
        raise FileExistsError(f"Ya existe una captura para la marca de tiempo {filename}.")
    odds.to_csv(output_path, index=False)
    return output_path
