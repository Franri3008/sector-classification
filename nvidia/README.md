# NVIDIA taxonomy

Classifies the same Crunchbase / Regpat / OpenAlex tags into **NVIDIA industry
sectors** instead of NACE divisions. Selected with `TAXONOMY=nvidia`.

## What this is

- [`sectors.csv`](sectors.csv) — 15 NVIDIA industries (flat list, no sections),
  columns: `division_code, division_name, description`.
- Derived from NVIDIA's published industry tiles with these consolidations:
  - **Government** = U.S. Federal + Global Public Sector + Government Affairs + Local Government.
  - **Removed**: Gaming, Supercomputing, Smart Cities (a tag that fits none of the
    15 industries gets an empty pick list — the pipeline's native "no match" outcome).

## How it plugs into the shared pipeline

The taxonomy is a config switch (`src/config.py` → `PROFILES["nvidia"]`); all of
`src/` is shared with NACE. Because the flat list has **no `section_code` column**,
the pipeline runs its sectionless path: sectors are enriched in a single batch,
the embed text drops the `(section …)` clause and folds in the `description`, and
the prompts/candidates never mention sections.

Caches coexist with NACE — sector embeddings and classifications fold the
sectors-file hash into their filenames, and **tag descriptions / tag embeddings
are taxonomy-independent and reused** (no re-embedding cost). Outputs land in
`data/outputs/nvidia/`.

## Run it

```bash
# .env must have TAXONOMY=nvidia, plus OPENAI_API_KEY (embeddings + LLM) and DROPBOX_TOKEN
python main.py sync                 # pull source tag data from Dropbox (if not already local)
python main.py run-all              # classify all three sources into NVIDIA industries
# outputs: data/outputs/nvidia/<source>__<timestamp>.csv

# switch back to NACE without editing .env:
TAXONOMY=nace python main.py run-all
```

## Not ported from NACE (deferred)

- **Override layer** (`pipeline/overrides_*`, `sector_overrides_v50`) — hardcoded to
  NACE division codes / IPC→NACE mappings. Disabled for NVIDIA; rebuild against
  NVIDIA codes only if misclassifications warrant it.
- **judge / gold set** (`src/pipeline/judge.py`) — NACE-labelled; needs a new
  hand-verified set to score NVIDIA accuracy.
- **trace / dashboard** — still assume section columns; not yet adapted to flat taxonomies.
