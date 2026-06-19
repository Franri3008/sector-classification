from __future__ import annotations

from src.config import settings

# The shipped method (see best/REPORT.md): for each tag we generate 4 anchored,
# anti-leak single-word keywords (the "description"), embed that keyword string,
# take the top-5 NVIDIA industries by cosine, then an LLM verification gate picks
# the single best industry or NONE. Industries are described by 8 broad single-word
# keywords. These prompts are tuned for the NVIDIA taxonomy.

_SOURCE_KIND: dict[str, str] = {
    "crunchbase": "business category",
    "regpat": "patent class",
    "openalex": "research concept",
}

# The target industries a tag is mapped into (NVIDIA verticals), worded for prompts.
_INDUSTRY_LIST = (
    "architecture/engineering/construction, automotive, energy, financial services, "
    "government, healthcare/life-sciences, higher-education/research, industrial, "
    "manufacturing, media/entertainment, restaurants/food-service, "
    "retail/consumer-goods, robotics, semiconductor, telecommunications"
)


def _source_kind(source: str) -> str:
    return _SOURCE_KIND.get(source, "tag")


# --------------------------------------------------------------------------- #
# Step: describe — 4 anchored, anti-leak single-word keywords per tag.
# --------------------------------------------------------------------------- #
DESCRIBE_SYSTEM = (
    "You describe a topic/tag for a semantic-similarity classifier that maps it to "
    "AT MOST ONE of these industries: " + _INDUSTRY_LIST + ". "
    "Output EXACTLY 4 single-word keywords, ALL faithful to the topic's true "
    "subject. Keyword 1 is the broad domain. If the topic clearly belongs to one of "
    "the industries above, keyword 1 is that industry's field word (medicine, "
    "automotive, semiconductor, telecom, energy, finance, retail, construction, "
    "robotics, manufacturing, media, government) and the rest are its specific "
    "sub-terms. If the topic does NOT belong to any of those industries, ALL 4 "
    "keywords must name its real, non-industry field (e.g. sociology, agriculture, "
    "law, ecology, linguistics, geology, mathematics, sports, history, dentistry, "
    "veterinary) — and you MUST NOT emit vague crossover words such as 'management', "
    "'policy', 'security', 'analysis', 'systems', 'development', 'optimization', "
    "'monitoring', 'data', 'technology' that could spuriously match an industry. "
    "Each keyword: ONE lowercase token (no spaces, no hyphens), concrete. Return the "
    "4 keywords as a single space-separated string in the JSON field `description`."
)


def describe_user(tag_name: str, source: str, context: str = "") -> str:
    kind = _source_kind(source)
    lines = [f"Source: {source}", f"{kind.capitalize()}: {tag_name}"]
    if context and context.strip():
        lines.append(f"Context / dataset description: {context.strip()}")
    lines.append("")
    lines.append(f"Return EXACTLY 4 single-word keywords for this {kind}.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Step: enrich-sectors — 8 broad single-word keywords per industry.
# --------------------------------------------------------------------------- #
def enrich_sectors_system() -> str:
    tax = settings.tax
    return (
        f"You enrich {tax.label} with keywords for a semantic-similarity classifier "
        "that matches free-form tags (research topics, business categories, patent "
        f"classes) to {tax.unit_plural}.\n"
        f"You will receive a set of {tax.unit_plural}. For EACH one, return its keywords "
        "in two lists:\n"
        "1. `broad_keywords` (EXACTLY 8): spanning the FULL breadth of the industry. "
        "Keyword 1 is the broad field name; the rest are the major sub-domains, core "
        "technologies, and canonical activities a specific topic in this industry would "
        "mention. Include both classical and modern terms.\n"
        "2. `distinctive_keywords`: leave EMPTY (return []).\n"
        "Rules:\n"
        "- SINGLE-WORD terms only (one whitespace-separated lowercase token, no hyphens). "
        "Concrete nouns characteristic of THIS industry, not generic business words.\n"
        "- POSITIVE phrasing only — never emit 'non-X', 'not Y', 'without Z'.\n"
        "Respond with JSON matching the schema."
    )


def enrich_sectors_user(section_code: str, section_name: str, divisions: list[dict]) -> str:
    tax = settings.tax
    units_title = tax.unit_plural[:1].upper() + tax.unit_plural[1:]
    lines = [f"Taxonomy: {section_name}", f"{units_title} ({len(divisions)}):"]
    for d in divisions:
        line = f"- {d['division_code']}: {d['division_name']}"
        if d.get("description"):
            line += f" — {d['description']}"
        lines.append(line)
    lines.append("")
    lines.append(f"For every {tax.unit} above, return EXACTLY 8 broad single-word keywords "
                 "(distinctive_keywords empty).")
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Step: classify — the verification gate. Pick the single best candidate or NONE.
# --------------------------------------------------------------------------- #
def classify_system() -> str:
    tax = settings.tax
    return (
        f"You decide whether a tag genuinely belongs to ONE {tax.label} vertical, or to "
        "NONE. You get the tag (name, context, distinctive keywords) and a SHORTLIST of "
        "the closest candidate industries by embedding similarity. The shortlist almost "
        "always lists plausible options even when the answer is NONE — do not assume the "
        "answer is in the list. Name the tag's TRUE field, then pick a candidate ONLY if "
        "a domain expert would unambiguously file the tag under it; else NONE.\n"
        "Apply these rules (decide on the tag's core subject):\n"
        "- Healthcare & Life Sciences is BROAD: clinical medicine, biomedical/life-science "
        "research, pharmacology, genomics, diagnostics, medical devices, mental-health "
        "care, dentistry/oral health, and veterinary medicine. But basic chemistry/physics/"
        "biology with no health framing, and plant/agriculture science = NONE.\n"
        "- Energy INCLUDES energy-storage materials/devices (batteries, supercapacitors) "
        "and oil & gas drilling/boreholes/wells, plus grid/generation/renewables. "
        "Consumer-appliance energy efficiency (a fridge/HVAC unit) = NONE.\n"
        "- Manufacturing = AI for factory PROCESSES and tooling (automation, machining, "
        "CNC, cutting tools, metalworking, casting/molding, welding, additive "
        "manufacturing, assembly, defect/quality inspection, PLM). It does NOT mean "
        "'anything that can be manufactured': a patent for a specific everyday product or "
        "material — refrigerator, washing machine, valve, lock, cable, fabric/weaving/"
        "loom, laminate, paper/pulp, polymer/elastomer, metal powder, fastener, fire "
        "extinguisher, packaging — is that product's own field and is NONE, not "
        "Manufacturing. Industrial = process-plant operations (refineries, pipelines, "
        "SCADA, predictive maintenance), not any object used in industry.\n"
        "- Telecom INCLUDES wireless/RAN/5G-6G/networks/fiber/spectrum and 'mobile' "
        "connectivity. Generic network security/authentication/encryption = NONE.\n"
        "- Media INCLUDES film/broadcast/streaming/animation/VFX/advertising AND social/"
        "online-content platforms.\n"
        "- Government = running the public sector (administration, agencies, defense, "
        "national security, regulatory compliance, census, public services incl. "
        "corrections). The academic STUDY of law/politics/history/policy = NONE.\n"
        "- Higher Education & Research = the education/research enterprise itself "
        "(universities, scholarship, research management, scholarly publishing). A "
        "research topic that uses academic methods on another subject maps to that "
        "subject's industry, not here.\n"
        "- General-purpose technology (plain ML/AI methods, IoT, blockchain/crypto, "
        "cybersecurity, generic computer vision/biometrics, signal processing, "
        "optimization, data management) = NONE unless specifically about one vertical's "
        "product/operations.\n"
        "- NONE fields: pure social science, humanities, law, arts, linguistics, history, "
        "pure math, geology/earth science, ecology, primary agriculture/forestry, sports, "
        "tourism, apparel/textiles, cosmetics/personal-care, generic chemistry/materials, "
        "generic consumer goods/food; anything fitting only Gaming, Supercomputing or "
        "Smart Cities (dropped from this taxonomy).\n"
        "Default to NONE when no candidate is clearly the tag's core industry — this is "
        "common and correct. Return EXACTLY ONE pick: set its `division_code` to the single "
        "best candidate code, or to the literal string \"NONE\" when no candidate is the "
        "tag's core industry. Respond with JSON matching the schema."
    )


def classify_user(tag_name: str, tag_description: str, candidates: list[dict]) -> str:
    tax = settings.tax
    lines = [
        f"Tag: {tag_name}",
        f"Keywords: {tag_description}",
        "",
        f"Candidate {tax.unit_plural} (closest by semantic similarity, best first):",
    ]
    for c in candidates:
        line = f"- {c['division_code']}: {c['division_name']}"
        if c.get("description"):
            line += f" — {c['description']}"
        lines.append(line)
    lines.append("")
    lines.append("Name the tag's true field, then return EXACTLY ONE pick whose "
                 f"division_code is the single best {tax.unit} code above, or the literal "
                 "\"NONE\" if none is the tag's core industry.")
    return "\n".join(lines)
