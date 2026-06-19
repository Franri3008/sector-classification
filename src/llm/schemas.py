from __future__ import annotations

from pydantic import BaseModel, Field


class SectorPick(BaseModel):
    division_code: str = Field(
        description=(
            "The single best-fitting sector code from the candidates, OR the literal "
            'string "NONE" when no candidate is the tag\'s core industry.'
        )
    )
    reason: str = Field(description="One-sentence justification for this decision.")
    confidence: float = Field(
        description="Confidence from 0.0 (weak/uncertain) to 1.0 (canonical, unambiguous fit)."
    )


class ClassificationResult(BaseModel):
    tag_name: str
    picks: list[SectorPick] = Field(
        description=(
            'EXACTLY ONE pick — the single best sector, or one pick with division_code '
            '"NONE" when nothing fits.'
        )
    )


class DescriptionResult(BaseModel):
    tag_name: str
    description: str


class SectorKeywords(BaseModel):
    division_code: str = Field(description="Code of the sector this entry describes.")
    broad_keywords: list[str] = Field(
        description="Exactly 8 single-word keywords spanning the full breadth of this sector."
    )
    distinctive_keywords: list[str] = Field(
        default_factory=list,
        description="Leave empty (not used by the shipped method).",
    )


class SectorEnrichmentResult(BaseModel):
    section_code: str
    divisions: list[SectorKeywords]
