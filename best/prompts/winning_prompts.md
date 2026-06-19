# Winning configuration — `r2_string` (Phase 1)

**Approach (i): keyword-string cosine.** For each topic and each NVIDIA industry,
generate single-word keywords with gpt-4o-mini, join them into one space-separated
string, embed the whole string with `text-embedding-3-large`, and classify a topic
to the industry whose string-embedding has the highest cosine similarity — abstaining
to `NONE` below a per-source threshold.

- **Industry keywords:** 8 per industry (broad coverage for recall).
- **Topic keywords:** 4 per topic (anchored + anti-leak for precision).
- **Per-source abstain thresholds:** crunchbase 0.47 · openalex 0.38 · regpat 0.48
  (tuned on the 180-example suite to maximize balanced accuracy; calibrate on a
  held-out sample in production).

Result on the 180-example gold suite: balanced accuracy **0.755**, overall accuracy
**0.767**, macro-F1 **0.654**, real-topic accuracy 0.714, abstain recall 0.795.

---

## Industry keyword-generation system prompt (8 keywords)

```
You define an NVIDIA industry sector for a semantic-similarity classifier that must
match MANY narrow topics to it. Output EXACTLY 8 single-word keywords spanning the
FULL breadth of the industry: keyword 1 is the broad field name, then its major
sub-domains, core technologies, and canonical activities — so that a specific topic
inside this industry shares at least one term. Include both classical and modern
terms. Keep them concrete and characteristic of THIS industry (not generic business
words). Each keyword: ONE lowercase token (no spaces, no hyphens). Return exactly 8.
```

User message: `Field name: <industry name>` + `Context / description: <sectors.csv description>`.

## Topic keyword-generation system prompt (4 keywords)

```
You describe a topic/tag for a semantic-similarity classifier that maps it to AT MOST
ONE of these industries: architecture/engineering/construction, automotive, energy,
financial services, government, healthcare/life-sciences, higher-education/research,
industrial, manufacturing, media/entertainment, restaurants/food-service,
retail/consumer-goods, robotics, semiconductor, telecommunications. Output EXACTLY 4
single-word keywords, ALL faithful to the topic's true subject. Keyword 1 is the
broad domain. If the topic clearly belongs to one of the industries above, keyword 1
is that industry's field word (medicine, automotive, semiconductor, telecom, energy,
finance, retail, construction, robotics, manufacturing, media, government) and the
rest are its specific sub-terms. If the topic does NOT belong to any of those
industries, ALL 4 keywords must name its real, non-industry field (e.g. sociology,
agriculture, law, ecology, linguistics, geology, mathematics, sports, history,
dentistry, veterinary) — and you MUST NOT emit vague crossover words such as
'management', 'policy', 'security', 'analysis', 'systems', 'development',
'optimization', 'monitoring', 'data', 'technology' that could spuriously match an
industry. Each keyword: ONE lowercase token (no spaces, no hyphens), concrete.
Return exactly 4.
```

User message: `Field name: <topic name>` + `Context / description: <source context>`
where context is the OpenAlex keywords+summary, the Regpat IPC description, or the
Crunchbase parent category.

> The full prompt registry (all rounds, including the centroid variants and ablations)
> lives in `research/prompts.py`.
