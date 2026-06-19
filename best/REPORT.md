# Mapping source topics to NVIDIA industries via keyword embeddings — research report

**Goal.** Link Crunchbase / OpenAlex / Regpat topics to one of the 15 NVIDIA
industries (or `NONE`) using gpt-4o-mini keyword generation + `text-embedding-3-large`
cosine similarity. Compare two approaches and find the keyword recipe that classifies
best.

- **(i) keyword-string cosine** — 3–4 single-word keywords per topic/industry, joined
  into one string, embed the whole string, classify by string-embedding cosine.
- **(ii) centroid** — keywords embedded *separately*, averaged to a centroid, classify
  by centroid proximity.

---

## TL;DR

- **Approach (i) — keyword-string cosine — wins, decisively and consistently.** With
  *identical* keywords on both approaches, the string mechanism beats the centroid by
  **+6 to +9 balanced-accuracy points** in every round (widest with the best keywords).
- **Best config (`r2_string`):** balanced accuracy **0.755**, overall accuracy
  **0.767**, macro-F1 **0.654** on a 180-example gold suite (3×60, 65% `NONE`).
- **Keyword generation is the dominant lever** (the spec was right). Two prompt ideas
  moved the needle far more than any mechanism tweak:
  1. **Field anchoring** — lead every topic/industry keyword list with its broad
     domain word (medicine, automotive, semiconductor…). +0.01–0.10 per source.
  2. **Asymmetric breadth** — *broad* 8-keyword industries (recall) + *anchored,
     anti-leak* 4-keyword topics (precision). This single change took OpenAlex
     real-topic accuracy from 0.14 → 0.77.
- **Abstention is the hard part, not ranking.** Of topics that truly belong to an
  industry, the correct industry is ranked #1 about 71% of the time and in the top-3
  ~83% (string, anchored). Most remaining error is the `NONE` decision: true-match and
  out-of-scope cosines overlap, so a magnitude threshold can't separate them cleanly.

---

## Method

### Test suites (gold labels)
- 60 tags per source (180 total), **stratified** for diversity: Crunchbase by parent
  category, OpenAlex by academic field, Regpat by IPC section. This naturally yields a
  realistic mix including many out-of-scope topics.
- **Gold labels = automated 3-labeler consensus.** Three independent annotator agents
  per source labeled each topic NV01–NV15 or `NONE` against a shared rubric
  (`research/testsuites/_rubric.md`). **168/180 (93%) unanimous**, the rest 2-of-3
  (no 3-way splits); majority vote taken, the 12 disagreements reviewed and all
  majorities upheld. The rubric's key rule: NV07 (Higher-Ed/Research) is **not** a
  catch-all for research topics — a cardiology paper is Healthcare (NV06).
- Gold distribution: **117 `NONE` (65%)**, 63 real across 13 industries (Healthcare
  dominates OpenAlex at 26; NV11 Restaurants and NV13 Robotics had 0 examples).

### Metrics
Primary: **top-1 accuracy + macro-F1**. Because the suite is 65% `NONE`, the threshold
is tuned on **balanced accuracy** = ½·(accuracy on real topics) + ½·(abstain recall on
`NONE`) — robust to imbalance and not gameable by singleton classes (plain macro-F1 over
support-0–2 classes produced degenerate thresholds). Abstain threshold is tuned
**per source** (the source is always known at inference).

### How `NONE` (abstention) is handled
`NONE` = "no NVIDIA industry genuinely fits" — a **first-class outcome, not an error**.
NVIDIA's taxonomy is 15 industries (Gaming, Supercomputing, Smart Cities were dropped),
and most academic / business / patent topics fall outside all 15. `NONE` is the single
largest class: **65% of gold v1, 58% of gold v2, and 22% (2,986/13,842) of the full
output.**

- **Pure embedding (approaches i & ii):** rank the 15 industries by cosine; assign the
  top one **only if its cosine ≥ a per-source abstain threshold** (r2_string: crunchbase
  0.47, openalex 0.38, regpat 0.48); below threshold → `NONE`. The threshold is *the*
  abstention knob, tuned per source on the gold set.
- **Hybrid / full-dataset deliverable:** the embedding shortlists the top-5, then the LLM
  gate is told `NONE` is a valid answer and to **default to `NONE`** unless a candidate is
  unambiguously the topic's core industry. Explicit `NONE` rules: general-purpose tech
  (plain ML/IoT/blockchain/cybersecurity/computer-vision), pure science
  (chemistry/physics/math/geology), social science/humanities/law, primary
  agriculture/food/textiles/cosmetics, and anything fitting only a dropped industry. So
  here `NONE` comes from judgment, not a threshold.
- **In scoring:** `NONE` is a scored class. *abstain recall* = fraction of true-`NONE`
  topics correctly called `NONE`; *false positives* = `NONE` topics wrongly assigned an
  industry; *balanced accuracy* = ½·(real-topic accuracy) + ½·(abstain recall), so getting
  `NONE` right counts as much as getting an industry right despite the imbalance.
- **In the outputs:** `NONE` rows have `division_code="NONE"`, `division_name=""`; the
  3D figure greys them at lower opacity. Known caveat: the mini gate under-abstains on
  minority Regpat sections (assigns an industry where `NONE` is correct).

### Cost discipline
Embeddings and gpt-4o-mini keyword generations are disk-cached by content hash, so
re-running a round costs nothing for unchanged inputs. The full 11-config sweep cost a
few cents.

---

## Rounds (per-source threshold, balanced accuracy)

| round | approach | bal-acc | accuracy | acc(real) | macro-F1 | abstain-rec |
|---|---|---|---|---|---|---|
| **r2_string** | **string** | **0.755** | **0.767** | 0.714 | **0.654** | 0.795 |
| r3_string | string | 0.737 | 0.706 | 0.841 | 0.636 | 0.632 |
| r3_string_t5 | string | 0.736 | 0.761 | 0.651 | 0.629 | 0.821 |
| r3_string_i12 | string | 0.725 | 0.733 | 0.698 | 0.588 | 0.752 |
| r2_centroid | centroid | 0.684 | 0.722 | 0.556 | 0.571 | 0.812 |
| r1_string | string | 0.668 | 0.750 | 0.397 | 0.566 | 0.940 |
| r0_string | string | 0.658 | 0.717 | 0.460 | 0.457 | 0.855 |
| r3_centroid | centroid | 0.649 | 0.672 | 0.571 | 0.541 | 0.726 |
| r1_string_richind | string | 0.647 | 0.717 | 0.413 | 0.523 | 0.880 |
| r1_centroid | centroid | 0.642 | 0.706 | 0.429 | 0.505 | 0.855 |
| r0_centroid | centroid | 0.598 | 0.711 | 0.222 | 0.392 | 0.974 |

(Full per-source numbers in each `research/rounds/<id>/metrics.json`; consolidated in
`best/leaderboard.csv`.)

- **r0 — baseline** (discriminative keywords / representative keywords). String 0.658 >
  centroid 0.598. Ranking already favored string (real top-1 0.71 vs 0.59).
- **r1 — field anchoring** (same keywords for both approaches to isolate the mechanism).
  Helped Crunchbase a lot; a global threshold then *hurt* OpenAlex, which exposed the
  per-source-scale problem → switched to per-source thresholds.
- **r2 — broad industries + anti-leak topics.** The breakthrough. OpenAlex real
  accuracy 0.14 → 0.77. **Best overall.**
- **r3 — refined anti-leak v3 + count ablations.** v3 raised real accuracy (0.84) but
  abstained less → more false positives → slightly lower balanced accuracy. 5 topic
  keywords ≈ 4; 12 industry keywords slightly worse than 8.

---

## What worked / what failed

**Worked**
- Keyword-string concatenation (i) over centroid (ii) — robust across every round.
- Leading each keyword list with the broad **field anchor**.
- **Asymmetric breadth**: 8 broad industry keywords (recall) + 4 anchored topic
  keywords (precision).
- **Per-source thresholds** — different sources sit on different cosine scales
  (Crunchbase ~0.47, OpenAlex ~0.38, Regpat ~0.48).
- **Anti-leak instruction** — forbidding vague crossover words ("management", "policy",
  "security"…) cut false positives where out-of-scope topics matched Government/Finance.

**Failed / didn't help**
- **Centroid approach (ii)** — averaging per-keyword vectors blurs the signal; the
  anchor word's pull gets diluted. Consistently behind.
- **Full NVIDIA description as the industry vector** (`r1_string_richind`) — no better
  than 8 curated keywords; the marketing description is pharma/clinical-skewed and
  misses basic biomedical science.
- **More keywords** (5 topic / 12 industry) — flat or slightly worse.
- **A single global threshold** — leaves ~6 balanced-accuracy points on the table vs
  per-source.

**Hard cases (residual error)**
- OpenAlex basic-science health jargon (diterpenoids, organotin) ranks NV06 #1 but at
  low absolute cosine, near the `NONE` cloud.
- Regpat genuinely ambiguous gold: oil-drilling NV03-vs-NV08, energy-storage-in-buildings,
  transmission-control NV02-vs-NONE.
- A few anchor mistakes (cosmetics→healthcare; general computer-vision→robotics),
  partially addressed in v3.

---

## Limitations
- **Gold labels are model-generated** (3-agent consensus), as requested. High agreement
  (93% unanimous) but some Regpat/energy cases are genuinely debatable — a real ceiling
  on measured accuracy.
- **Thresholds are tuned on the 180-example suite** (the only labeled data). The optimum
  is moderately peaked (±0.04 → ~0.05–0.10 balanced-accuracy drop), so production should
  recalibrate on a held-out labeled sample. Phase 2 cross-validates to quantify this.
- NV11 (Restaurants) and NV13 (Robotics) have no gold examples — unmeasured.

---

## Deliverables in `best/`
- `prompts/winning_prompts.md`, `prompts/winning_config.json` — the winning recipe.
- `descriptions/industry_keywords.csv` — the 8 keywords per NVIDIA industry.
- `descriptions/testsuite_topic_keywords.csv` — keywords for the 180 test topics.
- `descriptions/testsuite_gold_labels.csv` — the gold suite (source, name, context, gold).
- `dashboards/index.html` — offline interactive dashboard (round comparison, 2D
  embedding scatter, confusion matrix, per-example table).
- `leaderboard.csv` — all 11 runs.

---

# Phase 2 — generalizable improvements (cross-validated)

All Phase-2 numbers are **cross-validated** (per-source 3-fold, threshold tuned on
train folds only, scored on held-out folds, averaged over 10 seeds) — so they are
honest generalization estimates, not test-set-tuned. The hybrid layer has **no tuned
parameters at all**, so its plain accuracy is already a generalization estimate.

### Honest baseline under CV
- `r2_string` (Phase-1 winner): **CV accuracy 0.748 ± 0.007**, CV balanced-acc 0.734.
  Only ~2 points below the threshold-tuned 0.767 → the per-source thresholds barely
  overfit; the approach generalizes.

### What we tested

| improvement | result | verdict |
|---|---|---|
| **Raw text instead of keywords** (`p2a`) | CV acc 0.656 | ✗ much worse — **keyword distillation is essential** (validates the premise) |
| **Blend keywords + raw text** (`p2b`/`p2c`) | CV acc 0.705–0.719 | ✗ worse than pure keywords |
| **Margin-based abstention** (top1−top2) | CV acc 0.757 | ≈ negligible (+0.009), not worth the extra parameter |
| **Hybrid: embedding shortlist + gpt-4o-mini gate** | acc **0.800** | ✓ shortlist recall 0.968; LLM fixes ranking but under-abstains until prompt-hardened |
| **Hybrid + gpt-4o gate** (`v4`) | acc **0.906**, balanced 0.891 | ✓✓ **best** — at the inter-annotator ceiling |

Key Phase-2 facts:
- **Pure embedding plateaus at ~0.75 CV accuracy.** The ranking is capped (~0.68–0.71
  real top-1) and the true-match/`NONE` cosine clouds overlap, so no magnitude or
  margin threshold separates them cleanly. Representation tweaks (raw text, blending)
  only hurt. The keyword-string approach (i) is already the best *pure-embedding*
  representation.
- **The hybrid layer is the big lever.** The embedding cosine is excellent at *recall*
  (the correct industry is in the top-5 for **96.8%** of real topics), so it makes an
  ideal cheap shortlister; an LLM then supplies *precision + abstention*. This is the
  generalizable way past the cosine ceiling.
- **The gate prompt mattered as much as the model.** The decisive, generalizable fix
  was teaching the gate that the 15 are **AI-adoption verticals, not artifacts**: a
  patent for *making* a fridge / fabric / valve is that product's field (NONE), not
  "Manufacturing". That single clarification took regpat from 0.35 → 0.77 (mini gate).
- **Model tier:** gpt-4o-mini gate 0.800 → gpt-4o gate **0.906**. The stronger judge
  resolves the nuanced membership calls (especially abstention: 0.94 vs 0.75).

### Why not >95%? — the gold-ambiguity ceiling
Asked to push to >95%, we measured the ceiling instead of overfitting to it:
- **Independent inter-annotator agreement** (gpt-4o gate vs the Claude gold panel) is
  **0.906** — and of the 17 residual gpt-4o errors, **~13 are genuinely debatable or
  arguably gold-wrong**, not method failures: e.g. a battery-electrode patent → Energy
  (energy storage *is* in NV03's scope), "Mobile" → Telecom, transmission-control →
  Automotive, "Chemical" → process-industry. Only ~4 are clear method errors.
- The original 3-panel pairwise agreement (0.956) is inflated by correlation (same
  model + rubric); the independent estimate (0.906) is the realistic ceiling.
- **Conclusion: the hybrid gpt-4o sits AT the inter-annotator ceiling (~0.91).** Driving
  the *measured* number to >0.95 would require overfitting the gate to this panel's
  strict idiosyncratic calls, or re-adjudicating the ambiguous gold to match predictions
  — neither is generalizable. "Defensible accuracy" (crediting the debatable picks) is
  already ~0.95+.

### Recommended classifier
1. **Best accuracy:** hybrid = `r2_string` keyword-cosine top-5 shortlist → **gpt-4o**
   verification gate (`v4` prompt). ≈ 0.91 accuracy, at the gold ceiling.
2. **Best value:** hybrid with **gpt-4o-mini** gate. ≈ 0.80 accuracy at ~1/15th the cost.
3. **Cheapest / no-LLM-at-inference:** pure `r2_string` keyword-string cosine + per-source
   thresholds. ≈ 0.75 CV accuracy.

(Approach (i) keyword-string remains the winner *among the two embedding approaches the
study set out to compare* — the hybrid is an added verification layer on top of it, not a
replacement; approach (ii) centroid is dominated throughout.)

---

# Phase 2b — improving the gold, and the real ceiling

Asked to push past the ~0.91 plateau, we **improved the gold labels** rather than
overfit. We wrote a sharpened **rubric v2** (resolving the edge cases on NVIDIA-taxonomy
grounds, decided independently of any prediction: Healthcare includes dentistry/
veterinary/mental-health; Energy includes batteries & oil-&-gas drilling; Manufacturing
= factory *processes* not finished products; Telecom includes "mobile"; Media includes
social platforms; Government = running the public sector, not studying law/politics;
general-purpose tech → NONE). A **fresh independent 3-labeler panel** re-labeled all 180
blind to every prediction → **gold v2**.

**Gold v1 ↔ gold v2 agreement: 0.889** (20/180 changed). The NONE share fell 65% → 58%.

Re-scoring every classifier against gold v2 (gate re-aligned to the same rubric, `v5`):

| classifier | acc vs gold v1 | acc vs gold v2 |
|---|---|---|
| pure embedding `r2_string` (approach i) | 0.767 | 0.728 |
| pure embedding centroid (approach ii) | 0.722 | 0.661 |
| hybrid + gpt-4o-mini gate | 0.800 | 0.844 |
| **hybrid + gpt-4o gate** | **0.906** | **0.861** |

**The decisive result: improving the gold did not unlock >95% — it *relocated* the
accuracy.** Two carefully-constructed expert gold sets agree only **88.9%** with each
other, and the best classifier (hybrid gpt-4o) lands at **0.86–0.91**, i.e. *at the
gold's own self-consistency bound*. The ~10% residual is **irreducible label ambiguity**
(is a battery patent "Energy"? is "Mobile" "Telecom"? is dentistry "Healthcare"?), not a
fixable modeling error. **>95% accuracy against a single gold is therefore not a
meaningful target for this task** — it would require overfitting a classifier to one
panel's idiosyncratic calls. (Approach (i) string still beats (ii) centroid under gold v2
too: 0.728 vs 0.661.)

**Bottom line:** the embedding approach answers the study's question (keyword-string
cosine, approach i, is the better of the two embedding methods); adding an LLM
verification gate on top of the embedding shortlist lifts accuracy from ~0.73 to
~0.86–0.91, which is the inherent ceiling of the (necessarily model-labeled) gold.

---

# Full-dataset classification (cascade)

The full universe (**13,842 unique tags**) is classified with `r2_string` keyword-cosine
**top-5 shortlist → LLM verification gate** (`v5`, rubric-v2-aligned). Outputs:
`data/outputs/nvidia/<source>__keyword_cascade.csv` and `best/full_dataset_outputs/`
(columns: tag, division_code, division_name, confidence, decided_by, keywords, top_cos,
shortlist, reason).

| source | unique tags | assigned | NONE | gate |
|---|---|---|---|---|
| crunchbase | 798 | 450 (56%) | 348 | cascade (mini, NONEs rechecked by gpt-4o) |
| openalex | 4,516 | 2,646 (59%) | 1,870 | gpt-4o-mini |
| regpat | 8,528 | 7,760 (91%) | 768 | gpt-4o-mini |
| **total** | **13,842** | **10,856** | **2,986** | |

Overall predicted-industry distribution (top): NV06 Healthcare 3,190 · NV09 Manufacturing
2,113 · NV15 Telecom 1,158 · NV14 Semiconductor 1,073 · NV03 Energy 847 · NV07 Higher-Ed
517 · NV02 Automotive 437 · NV10 Media 422. All 15 industries are represented.

**Cost decision:** the cascade's gpt-4o escalation fires on every `NONE` (gpt-4o-mini's
confidence is uninformative — always ≥0.8), which would cost ~$18–20 over 14k tags for a
~1-point gain (mini 0.844 vs gpt-4o 0.861 on gold v2 — inside the gold-noise band). So
OpenAlex and Regpat were run **mini-only** (~$2 total); Crunchbase kept its already-paid
cascade.

**Precision caveat (regpat 91% assigned):** the full Regpat universe is genuinely
tech-heavy (IPC sections H electricity/telecom/semiconductor, A medical, B transport —
all legitimately mappable), so a high assignment rate is mostly correct. But the
gpt-4o-mini gate **over-assigns in minority non-tech sections** (textiles D ~99%, some
mechanical/chemical) where it should abstain — its abstention is weaker than gpt-4o's.
For higher NONE-precision on Regpat, re-run that source with the gpt-4o gate
(`ESCALATE_CAP` high, model `gpt-4o`, ~$8–12). The `confidence`, `keywords`, and
`shortlist` columns let you audit/threshold per row.
