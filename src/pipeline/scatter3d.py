"""3D embedding scatter for evaluating classification results.

Reduces the tag embeddings + sector (industry) anchor embeddings to 3D in a
shared space, colours each tag by its predicted sector, and writes an
interactive Plotly HTML to ``figures/<taxonomy>/<source>_3d.html``.

Taxonomy-agnostic: works for the flat NVIDIA industries and the hierarchical
NACE divisions alike (it only needs division_code/division_name + embeddings).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import settings
from src.io.local_cache import read_npz, read_parquet
from src.logging_setup import get_logger
from src.pipeline.classify import classification_cache_path
from src.pipeline.descriptions import _cache_path as descriptions_cache_path
from src.pipeline.embed_tags import cache_paths as tag_embedding_cache_paths
from src.pipeline.sectors import latest_embedding_cache, load_sectors

logger = get_logger(__name__)

_UNCLASSIFIED = "Unclassified"
_UNCLASSIFIED_COLOR = "#cbd5e1"

# 24 distinct hues — enough for any single taxonomy we classify into.
_PALETTE = [
    "#e6194B", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4",
    "#f032e6", "#bfef45", "#fabed4", "#469990", "#dcbeff", "#9A6324",
    "#800000", "#aaffc3", "#808000", "#000075", "#a9a9a9", "#ffe119",
    "#000000", "#e6beff", "#aa6e28", "#fffac8", "#1f78b4", "#33a02c",
]


def _reduce_to_3d(matrix: np.ndarray, method: str) -> np.ndarray:
    """Project (n, d) embeddings to (n, 3). UMAP if asked + available, else PCA."""
    method = method.lower()
    if method == "umap":
        try:
            import umap  # noqa: PLC0415

            reducer = umap.UMAP(n_components=3, metric="cosine", random_state=42)
            return np.asarray(reducer.fit_transform(matrix), dtype=np.float32)
        except Exception as e:  # umap not installed / failed → fall back
            logger.warning("umap unavailable (%s) — falling back to PCA", e)
    from sklearn.decomposition import PCA  # noqa: PLC0415

    return np.asarray(
        PCA(n_components=3, svd_solver="full").fit_transform(matrix), dtype=np.float32
    )


def _predicted_sector(source: str) -> dict[str, str]:
    """tag_id -> division_code of its top pick (highest confidence)."""
    cls_path = classification_cache_path(source)
    if not cls_path.exists():
        return {}
    cls = read_parquet(cls_path).dropna(subset=["division_code"])
    if cls.empty:
        return {}
    if "confidence" not in cls.columns:
        cls["confidence"] = 0.0
    cls = cls.sort_values("confidence", ascending=False, na_position="last")
    cls = cls.drop_duplicates("tag_id")
    return {str(t): str(c) for t, c in zip(cls["tag_id"], cls["division_code"], strict=True)}


def build_scatter(source: str, method: str = "umap", max_points: int | None = None) -> Path:
    sectors = load_sectors()
    code_to_name = dict(zip(sectors["division_code"], sectors["division_name"], strict=True))

    sec_cache = latest_embedding_cache()
    if sec_cache is None:
        raise FileNotFoundError("no sector embedding cache — run `embed-sectors` first.")
    sec = read_npz(sec_cache)
    sec_codes = [str(c) for c in sec["division_code"].tolist()]
    sec_emb = sec["emb"]

    tag_emb_path, _ = tag_embedding_cache_paths(source)
    if not tag_emb_path.exists():
        raise FileNotFoundError(f"no tag embedding cache for {source} — run the pipeline first.")
    tcache = read_npz(tag_emb_path)
    tag_ids = [str(t) for t in tcache["tag_id"].tolist()]
    tag_emb = tcache["emb"]

    desc_path = descriptions_cache_path(source)
    name_by_id: dict[str, str] = {}
    if desc_path.exists():
        d = read_parquet(desc_path)[["tag_id", "tag_name"]]
        name_by_id = {str(t): str(n) for t, n in zip(d["tag_id"], d["tag_name"], strict=True)}

    pick_by_id = _predicted_sector(source)

    # Optional subsample (keep classified tags first so the plot stays informative).
    if max_points is not None and len(tag_ids) > max_points:
        order = sorted(range(len(tag_ids)), key=lambda i: tag_ids[i] not in pick_by_id)
        keep = sorted(order[:max_points])
        tag_ids = [tag_ids[i] for i in keep]
        tag_emb = tag_emb[keep]
        logger.info("scatter[%s]: subsampled to %d tags", source, len(tag_ids))

    n_tags = len(tag_ids)
    coords = _reduce_to_3d(np.vstack([tag_emb, sec_emb]), method)
    tag_xyz, sec_xyz = coords[:n_tags], coords[n_tags:]

    industry = [
        code_to_name.get(pick_by_id.get(t, ""), _UNCLASSIFIED) for t in tag_ids
    ]
    tags_df = pd.DataFrame(
        {
            "x": tag_xyz[:, 0],
            "y": tag_xyz[:, 1],
            "z": tag_xyz[:, 2],
            "industry": industry,
            "tag_name": [name_by_id.get(t, t) for t in tag_ids],
        }
    )

    import plotly.express as px  # noqa: PLC0415
    import plotly.graph_objects as go  # noqa: PLC0415

    ordered = [code_to_name[c] for c in sec_codes if c in code_to_name]
    color_map = {name: _PALETTE[i % len(_PALETTE)] for i, name in enumerate(ordered)}
    color_map[_UNCLASSIFIED] = _UNCLASSIFIED_COLOR
    cat_order = ordered + [_UNCLASSIFIED]

    fig = px.scatter_3d(
        tags_df,
        x="x",
        y="y",
        z="z",
        color="industry",
        hover_name="tag_name",
        hover_data={"industry": True, "x": False, "y": False, "z": False},
        color_discrete_map=color_map,
        category_orders={"industry": cat_order},
        opacity=0.65,
    )
    fig.update_traces(marker={"size": 3})

    # Industry anchors: large labelled diamonds at each sector's reduced position.
    fig.add_trace(
        go.Scatter3d(
            x=sec_xyz[:, 0],
            y=sec_xyz[:, 1],
            z=sec_xyz[:, 2],
            mode="markers+text",
            marker={"size": 7, "symbol": "diamond", "color": "#111827",
                    "line": {"width": 1, "color": "#ffffff"}},
            text=sec_codes,
            textposition="top center",
            textfont={"size": 10, "color": "#111827"},
            name="industry anchors",
            hovertext=[code_to_name.get(c, c) for c in sec_codes],
            hoverinfo="text",
        )
    )

    n_classified = sum(1 for v in industry if v != _UNCLASSIFIED)
    fig.update_layout(
        title=(
            f"{settings.tax.label} — {source} "
            f"({n_classified}/{n_tags} tags classified, {method.upper()})"
        ),
        height=800,
        width=1200,
        legend={"itemsizing": "constant"},
    )

    out_dir = settings.paths.root / "figures" / settings.taxonomy
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{source}_3d.html"
    # Embed plotly.js so the file renders offline / inside sandboxed previews.
    fig.write_html(str(out_path), include_plotlyjs=True)
    logger.info("scatter[%s]: wrote %s (%d tags, %d anchors)", source, out_path, n_tags, len(sec_codes))
    return out_path
