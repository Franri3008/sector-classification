from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.config import settings
from src.logging_setup import get_logger
from src.pipeline.sectors import load_sectors

logger = get_logger(__name__)


def build_output(
    source: str,
    tags_to_keys: pd.DataFrame,
    classifications: pd.DataFrame,
    run_id: str | None = None,
) -> tuple[Path, int]:
    run_id = run_id or datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    sectors = load_sectors()[["division_code", "division_name"]]
    # The gate returns the single best industry (or NONE). Keep one row per tag.
    cls = classifications.copy()
    if "similarity" not in cls.columns:
        cls["similarity"] = None
    picks = (
        cls.dropna(subset=["division_code"])
        .sort_values("similarity", ascending=False, na_position="last")
        .drop_duplicates("tag_id")[["tag_id", "division_code", "similarity"]]
    )
    tagmap = tags_to_keys[["tag_id", "tag_name", "key"]].drop_duplicates(["tag_id", "key"])
    merged = tagmap.merge(picks, on="tag_id", how="left").merge(
        sectors, on="division_code", how="left"
    )
    out = pd.DataFrame(
        {
            "source": source,
            "id": merged["key"],
            "tag": merged["tag_name"],
            "division_code": merged["division_code"].fillna("NONE"),
            "division_name": merged["division_name"].fillna(""),
            "cos": pd.to_numeric(merged["similarity"], errors="coerce").round(4),
            "rank": 1,
        }
    ).sort_values(["division_code", "tag"]).reset_index(drop=True)
    out_path = settings.paths.outputs_dir / f"{source}__{run_id}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)
    n_assigned = int((out["division_code"] != "NONE").sum())
    logger.info(
        "wrote %d rows to %s (%d assigned, %d NONE)",
        len(out), out_path, n_assigned, len(out) - n_assigned,
    )
    return out_path, len(out)
