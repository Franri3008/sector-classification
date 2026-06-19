from __future__ import annotations

import pandas as pd

from src.sources.base import SourceAdapter


class CrunchbaseAdapter(SourceAdapter):
    name = "crunchbase"

    def extract_tags(self, records: pd.DataFrame) -> pd.DataFrame:
        recs = records.copy()
        recs["domain"] = recs["domain"].astype(str).str.strip()
        recs = recs[recs["domain"] != ""]
        # fold each domain's parent categories into a context string for keyword gen
        if "parent" in recs.columns:
            recs["parent"] = recs["parent"].fillna("").astype(str).str.strip()
            agg = (
                recs.groupby("domain")["parent"]
                .agg(lambda s: ", ".join(sorted({x for x in s if x})))
                .reset_index()
            )
            agg["description"] = agg["parent"].map(
                lambda p: f"Crunchbase parent category: {p}" if p else ""
            )
        else:
            agg = recs[["domain"]].drop_duplicates("domain").assign(description="")
        sub = agg.rename(columns={"domain": "tag_name"})
        sub["key"] = sub["tag_name"]
        return self.assign_tag_ids(sub)[["tag_id", "tag_name", "key", "description"]]
