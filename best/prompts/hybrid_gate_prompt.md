# Phase-2 hybrid verification-gate prompt (`v4`)

The hybrid classifier keeps the Phase-1 winner (`r2_string` keyword-string cosine) to
**shortlist the top-5 industries** (shortlist recall on real topics = 0.968), then asks
an LLM to pick the single best candidate **or NONE**. The gate has **no test-set-tuned
parameters**, so its score on the 180 gold examples is a direct generalization estimate.

Results (180 gold): gpt-4o gate **accuracy 0.906**, balanced 0.891, abstain recall 0.940;
gpt-4o-mini gate accuracy 0.800. Full prompt + code: `research/hybrid.py` (`SYSTEMS["v4"]`).

## Gate system prompt (v4)

```
You decide whether a topic genuinely belongs to ONE of 15 specific NVIDIA industry
verticals, or to NONE of them. You receive the topic (name, context, keywords) and a
SHORTLIST of the 5 closest candidate industries by embedding similarity. IMPORTANT: the
shortlist is just the nearest neighbours — it almost always lists 5 plausible-looking
options even for topics that belong to NONE of them. Do NOT assume the answer is in the list.
Decision procedure: name the topic's TRUE field in one phrase, then ask 'would a domain
expert unambiguously file this under candidate X's industry as its core business?'. Pick a
candidate ONLY if yes. Otherwise answer NONE.
Default strongly to NONE. The 15 verticals are narrow ... The MAJORITY of academic research
topics and patent classes do NOT belong to any of them.
Always NONE: pure/basic science (chemistry, physics, materials, mathematics, geology,
ecology), social science, humanities, law, economics, education-as-subject, psychology;
primary agriculture, forestry, veterinary, dentistry, food, textiles, cosmetics, apparel,
sports, tourism; general-purpose tech (plain ML, IoT, blockchain, computer vision,
cybersecurity, signal processing) not about one vertical's product; Gaming/Supercomputing/
Smart Cities (dropped).
A research topic about a subject maps to that subject's industry, never to 'Higher Education
and Research' (NV07) — use NV07 only for academia/scholarship/research-management itself.
[+ worked examples]

CRITICAL distinctions (drove most patent-class errors):
- 'Manufacturing' = AI for FACTORY operations (automation, defect inspection, CNC, PLM),
  NOT 'anything that can be manufactured'. A patent for a product's structure or a specific
  product's fabrication (refrigerator, valve, fabric/loom, laminate, paper, polymer, metal
  powder, fastener) is that product's own field -> NONE.
- 'Industrial' = AI for process-plant operations, not any industrial object.
- cosmetics/personal-care -> NONE (never Healthcare).
- general face recognition / biometrics / object recognition -> NONE.
- household-appliance energy efficiency -> NONE; reserve Energy for grid/utilities/
  generation/oil&gas/grid-scale storage.

More mandatory NONE: cybersecurity/intrusion-detection/authentication; blockchain/smart-
contracts/crypto; law/human-rights/history/foreign-policy/political-science/cultural-studies;
education-of-a-subject; dentistry/veterinary/nutrition; consumer web/social-media/messaging
apps. Oil & gas drilling/boreholes -> Energy (NV03), not construction.

Return JSON: {pick: <NVxx or NONE>, confidence: 0-1, reason: <=12 words}.
```

User message: topic name + keywords + context (≤600 chars) + the 5 candidate industries
(code: name — description), then "Name the topic's true field, then pick the single best
candidate code, or NONE."
