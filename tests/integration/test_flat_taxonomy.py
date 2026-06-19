"""End-to-end + unit coverage for a flat (sectionless) taxonomy.

Existing tests use the hierarchical NACE shape; these pin the NVIDIA flat path:
no section grouping, a sector-level `description` folded into the embed text,
candidates and prompts that never mention sections.
"""
from __future__ import annotations

import pandas as pd
import pytest

from src.config import ROOT, settings
from src.llm.prompts import classify_system, classify_user, enrich_sectors_system
from src.pipeline.runner import run_source
from src.pipeline.sectors import load_sectors, sectors_with_embed_text


@pytest.fixture
def nvidia_project(tmp_path, monkeypatch):
    raw = tmp_path / "data" / "raw"
    processed = tmp_path / "data" / "processed"
    outputs = tmp_path / "data" / "outputs"
    for p in (raw, processed, outputs):
        p.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "taxonomy", "nvidia")
    monkeypatch.setattr(settings.paths, "root", tmp_path)
    monkeypatch.setattr(settings.paths, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings.paths, "raw_dir", raw)
    monkeypatch.setattr(settings.paths, "processed_dir", processed)
    monkeypatch.setattr(settings.paths, "outputs_dir", outputs)
    # Use the real shipped NVIDIA taxonomy file.
    monkeypatch.setattr(settings.paths, "sectors_csv", ROOT / "nvidia" / "sectors.csv")
    return tmp_path


def test_nvidia_taxonomy_is_flat_with_descriptions(nvidia_project):
    sectors = load_sectors()
    assert "section_code" not in sectors.columns
    assert "description" in sectors.columns
    assert len(sectors) == 15
    assert not settings.tax.hierarchical


def test_flat_embed_text_drops_section_keeps_description(nvidia_project):
    # Without enrichment, the embed text falls back to name + sectors.csv description
    # (no section clause). With enrichment it is the 8 broad keywords only.
    swt = sectors_with_embed_text(None)
    row = swt.iloc[0]
    text = row["text"]
    assert "(section" not in text
    assert str(row["division_name"]) in text
    assert len(text) > len(str(row["division_name"]))


def test_flat_prompts_are_taxonomy_aware(nvidia_project):
    assert "NVIDIA" in classify_system()
    assert "NVIDIA" in enrich_sectors_system()
    cands = [{"division_code": "NV02", "division_name": "Automotive", "similarity": 0.91}]
    user = classify_user("self-driving", "lidar, perception, planning", cands)
    assert "NV02" in user
    assert "[section" not in user  # flat candidates carry no section annotation


def test_flat_end_to_end_produces_csv(nvidia_project, fake_embedder, fake_llm):
    openalex = nvidia_project / "data" / "raw" / "openalex"
    openalex.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {"domain_id": "W1", "domain": "Autonomous vehicles", "keywords": "lidar; self-driving"},
            {"domain_id": "W2", "domain": "Drug discovery", "keywords": "genomics; molecules"},
            {"domain_id": "W3", "domain": "Wireless networks", "keywords": "5G; spectrum; RAN"},
        ]
    ).to_csv(openalex / "index.csv", index=False)

    summary = run_source("openalex", embedder=fake_embedder, llm=fake_llm)

    assert summary.output_path.exists()
    assert summary.output_rows > 0
    df = pd.read_csv(summary.output_path)
    assert list(df.columns) == [
        "source", "id", "tag", "division_code", "division_name", "cos", "rank"
    ]
    # tag-centric: one row per tag, source is the dataset name
    assert len(df) == 3
    assert (df["source"] == "openalex").all()
    assert set(df["tag"]) == {"Autonomous vehicles", "Drug discovery", "Wireless networks"}
    # every assigned division is a real NVIDIA code (or NONE)
    valid = set(load_sectors()["division_code"]) | {"NONE"}
    assert set(df["division_code"]) <= valid
