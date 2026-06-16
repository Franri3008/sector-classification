from __future__ import annotations

from src.config import settings

_SOURCE_KIND: dict[str, str] = {
    "crunchbase": "business category",
    "regpat": "patent class",
    "openalex": "research concept",
}


def _source_kind(source: str) -> str:
    return _SOURCE_KIND.get(source, "tag")


DESCRIBE_SYSTEM = "You are a taxonomy expert. Given a single tag, produce a comma-separated list of 4-8 concrete, distinctive keywords that narrow down the tag's industry, activity, or sub-domain. AVOID generic words that could apply to many sectors (e.g. 'research', 'analysis', 'development', 'activity', 'service', 'application', 'study', 'system', 'technology', 'innovation', 'process'). PREFER specific materials, technologies, processes, deliverables, sub-fields, or canonical examples that would help a reader place the tag into one narrow industry rather than a broad one. Return the keywords in the JSON field `description` as a single comma-separated string (no numbering, no leading text)."


def describe_user(tag_name: str, source: str) -> str:
    kind = _source_kind(source)
    return f"Source: {source}\n{kind.capitalize()}: {tag_name}\n\nReturn 4-8 comma-separated distinctive keywords for this {kind}."


def classify_system() -> str:
    """System prompt for tag -> sector classification, worded for the active taxonomy."""
    tax = settings.tax
    return (
        f"You are an expert classifier mapping tags to {tax.label}. "
        f"You will receive one input tag (with distinctive keywords) and a shortlist of candidate "
        f"{tax.unit_plural}.\n"
        f"Your job is to identify EVERY {tax.unit} whose industry or activity genuinely fits the "
        "tag. A tag can match zero, one, or several sectors. Typical output is 1-3 picks; up to "
        "5 is fine when the tag legitimately spans them. Don't pad — if only one sector fits, "
        "pick only one. Tags cover a wide range — research topics, skills, technologies, patent "
        "classes, business categories — and topical/methodological matches count "
        "(a tag naming a method, sub-topic or enabling technology still belongs to the broader "
        "industry it serves).\n"
        "For EACH pick, include a `confidence` score from 0.0 to 1.0 (score each pick "
        "independently — scores do NOT need to sum to 1):\n"
        "  - 1.0  canonical, unambiguous fit (this tag clearly belongs here)\n"
        "  - 0.8  strong fit, very likely correct\n"
        "  - 0.6  plausible fit but the tag is ambiguous or the match is partial\n"
        "  - 0.4  weak — strongly consider omitting this pick instead\n"
        "  - <0.4 do not emit this pick\n"
        "Also give a one-sentence `reason` for each pick.\n"
        "Return an EMPTY picks list whenever ANY of these hold: (a) the tag is gibberish, a "
        "random-looking identifier, a UUID/hash, or placeholder text (e.g. 'lorem ipsum', "
        "'asdf123', 'placeholder-xyz'); (b) the keywords indicate the tag is nonsense or cannot "
        "be described; (c) no candidate has real industry overlap with the tag; (d) every "
        "candidate you'd consider would fall below 0.4 confidence.\n"
        "Respond with JSON matching the schema provided."
    )


def classify_user(tag_name: str, tag_description: str, candidates: list[dict]) -> str:
    tax = settings.tax
    lines = [
        f"Tag: {tag_name}",
        f"Keywords: {tag_description}",
        "",
        f"Candidate {tax.unit_plural} (ordered by semantic similarity, best first):",
    ]
    for c in candidates:
        line = f"- {c['division_code']}: {c['division_name']}"
        if c.get("section_code") and c.get("section_name"):
            line += f" [section {c['section_code']} — {c['section_name']}]"
        lines.append(line)
    lines.append("")
    lines.append(f"Return the codes of the {tax.unit_plural} that genuinely fit this tag.")
    return "\n".join(lines)


def enrich_sectors_system() -> str:
    """System prompt for sector keyword enrichment, worded for the active taxonomy."""
    tax = settings.tax
    if tax.hierarchical:
        intro = (
            f"You will receive ALL {tax.unit_plural} in a {tax.label} {tax.group_noun}.\n"
        )
        distinctive = (
            f"2. `distinctive_keywords` (4-6): activities or processes UNIQUE to this {tax.unit} "
            f"within the {tax.group_noun} — terms a sibling {tax.unit} would not pick.\n"
        )
    else:
        intro = f"You will receive a set of {tax.unit_plural}.\n"
        distinctive = (
            f"2. `distinctive_keywords` (4-6): activities or processes UNIQUE to this {tax.unit} "
            f"relative to the others in the set — terms a sibling {tax.unit} would not pick.\n"
        )
    return (
        f"You enrich {tax.label} with keywords used to match free-form tags "
        "(research topics, business categories, patent classes, skills) against sectors via "
        "semantic similarity.\n"
        f"{intro}"
        f"For EACH {tax.unit} return two lists:\n"
        "1. `broad_keywords` (8-12): what this sector encompasses. Cover the FULL scope of the "
        "sector. (a) Include a keyword for EVERY activity that appears in the sector NAME "
        "(e.g. a sector named 'Crop and animal production, hunting and related service "
        "activities' must carry keywords for crops AND livestock AND hunting). (b) Include "
        "keywords across every sub-domain — for broad families like 'Scientific research and "
        "development', cover natural sciences AND social sciences AND humanities AND theoretical "
        "research, not just industrial / applied R&D.\n"
        f"{distinctive}"
        "Rules:\n"
        "- SINGLE-WORD terms only (one whitespace-separated token). 'philosophy', 'cosmology', "
        "'robotics', 'sociology', 'astrophysics' YES; 'social sciences', 'pure mathematics', "
        "'academic research' NO.\n"
        "- Lowercase. Concrete nouns or verbs. Avoid vague filler ('activity', 'service', "
        "'innovation', 'technology', 'system').\n"
        "- POSITIVE phrasing only — embedding models do not process negation. Never emit 'non-X', "
        "'not Y', 'without Z' or any term that names what the sector excludes.\n"
        "- No overlap between broad and distinctive for the same sector.\n"
        "Include at least one modern/contemporary example per sector where one applies (post-2010 "
        "technologies, processes, products: additive manufacturing, IoT sensors, cloud computing, "
        "synthetic biology, electric vehicles, ...) alongside classical activities. Respond with "
        "JSON matching the schema."
    )


def enrich_sectors_user(section_code: str, section_name: str, divisions: list[dict]) -> str:
    tax = settings.tax
    # Uppercase only the first char so acronyms (NACE, NVIDIA) keep their casing.
    units_title = tax.unit_plural[:1].upper() + tax.unit_plural[1:]
    if tax.hierarchical:
        header = f"{tax.group_noun.capitalize()}: {section_code} — {section_name}"
        intro = f"{units_title} in this {tax.group_noun} ({len(divisions)}):"
    else:
        header = f"Taxonomy: {section_name}"
        intro = f"{units_title} ({len(divisions)}):"
    lines = [header, intro]
    for d in divisions:
        lines.append(f"- {d['division_code']}: {d['division_name']}")
    lines.append("")
    lines.append(
        f"For every {tax.unit} above, return broad + distinctive keywords. "
        "Distinctive lists must not overlap across them."
    )
    return "\n".join(lines)
