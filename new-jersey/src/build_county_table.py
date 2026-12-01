"""Build the county baseline table: D-R margins for 2017-2026 statewide contests.

Margins are (Dem votes - Rep votes) / total votes cast for the office, in
percentage points, positive = Democratic. Total votes include third parties.

Run: uv run python -m src.build_county_table
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.counties import COUNTY_FIPS
from src.parse_state_pdf import parse_contest_pdf

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"


@dataclass(frozen=True)
class Contest:
    key: str  # column prefix, e.g. "gov25"
    label: str
    pdf: Path
    status: str


CONTESTS: tuple[Contest, ...] = (
    Contest(
        "gov17",
        "2017 Governor (Murphy v Guadagno)",
        RAW / "2017/2017-official-general-election-results-governor.pdf",
        "certified",
    ),
    Contest(
        "pres20",
        "2020 President (Biden v Trump)",
        RAW / "2020/2020-official-general-results-president.pdf",
        "certified",
    ),
    Contest(
        "sen20",
        "2020 US Senate (Booker v Mehta)",
        RAW / "2020/2020-official-general-results-us-senate.pdf",
        "certified",
    ),
    Contest(
        "gov21",
        "2021 Governor (Murphy v Ciattarelli)",
        RAW / "2021/2021-official-general-results-governor.pdf",
        "certified",
    ),
    Contest(
        "pres24",
        "2024 President (Harris v Trump)",
        RAW / "2024/2024-official-general-results-president.pdf",
        "certified",
    ),
    Contest(
        "sen24",
        "2024 US Senate (Kim v Bashaw)",
        RAW / "2024/2024-official-general-results-us-senate.pdf",
        "certified",
    ),
    Contest(
        "gov25",
        "2025 Governor (Sherrill v Ciattarelli)",
        RAW / "2025/2025-official-general-results-governor.pdf",
        "certified",
    ),
)

DDHQ_2026 = RAW / "2026" / "ddhq_us_senate_county_2026-11-30.csv"
OFFICIAL_2026 = RAW / "2026" / "2026-official-general-results-us-senate.pdf"
# Written by `python -m src.county_2026` from county clerk / board of elections files.
COUNTY_2026 = PROCESSED / "sen26_county_official.csv"


def contest_frame(contest: Contest) -> pd.DataFrame:
    """County-level D, R, total votes and margin for one official-PDF contest."""
    result = parse_contest_pdf(contest.pdf)
    parties = [c.party for c in result.candidates]
    if parties.count("DEM") != 1 or parties.count("REP") != 1:
        raise ValueError(
            f"{contest.pdf.name}: expected 1 DEM and 1 REP candidate, got {parties}"
        )
    rows: dict[str, dict[str, int]] = {
        c: {"dem": 0, "rep": 0, "total": 0} for c in COUNTY_FIPS
    }
    for cand in result.candidates:
        for county, votes in cand.county_votes.items():
            rows[county]["total"] += votes
            if cand.party == "DEM":
                rows[county]["dem"] += votes
            elif cand.party == "REP":
                rows[county]["rep"] += votes
    df = pd.DataFrame.from_dict(rows, orient="index")
    df["margin"] = (df["dem"] - df["rep"]) / df["total"] * 100
    return df.add_prefix(f"{contest.key}_")


def senate_2026_frame() -> tuple[pd.DataFrame, str]:
    """2026 Senate county results, best source first.

    1. NJ DOS certified statewide PDF, once posted.
    2. County clerk / board of elections results (see src/county_2026.py).
    3. DDHQ margins (secondary) only for counties with no official county file.
    """
    if OFFICIAL_2026.exists():
        frame = contest_frame(
            Contest("sen26", "2026 US Senate", OFFICIAL_2026, "certified")
        )
        frame["sen26_source"] = "certified (NJ DOS)"
        return frame, "certified (NJ DOS)"
    if not COUNTY_2026.exists():
        raise FileNotFoundError(f"{COUNTY_2026} missing; run python -m src.county_2026")
    official = pd.read_csv(COUNTY_2026).set_index("county")
    out = pd.DataFrame(
        {
            "sen26_dem": official["dem"],
            "sen26_rep": official["rep"],
            "sen26_total": official["total"],
            "sen26_margin": (official["dem"] - official["rep"])
            / official["total"]
            * 100,
            "sen26_source": "county official",
        }
    )
    missing = sorted(set(COUNTY_FIPS) - set(out.index))
    if missing:
        d = pd.read_csv(DDHQ_2026, comment="#").set_index("county").loc[missing]
        sign = d["leader"].map({"Booker": 1, "Murphy": -1})
        if sign.isna().any():
            raise ValueError("unexpected leader name in DDHQ file")
        fill = pd.DataFrame(
            {
                "sen26_total": d["total_votes"],
                "sen26_margin": d["margin_pts"] * sign,
                "sen26_source": "secondary (DDHQ)",
            }
        )
        out = pd.concat([out, fill])
        out["sen26_dem"] = out["sen26_dem"].astype("Int64")
        out["sen26_rep"] = out["sen26_rep"].astype("Int64")
        logger.warning("2026 Senate: DDHQ fallback for %s", ", ".join(missing))
    status = "county clerk / board of elections results"
    if missing:
        status += f"; secondary DDHQ margin for {', '.join(missing)}"
    return out, status


def build() -> tuple[pd.DataFrame, dict[str, str]]:
    frames = [contest_frame(c) for c in CONTESTS]
    sen26, sen26_status = senate_2026_frame()
    table = pd.concat([*frames, sen26], axis=1)
    required = [c for c in table.columns if not c.startswith("sen26_")]
    required += ["sen26_total", "sen26_margin", "sen26_source"]
    if set(table.index) != set(COUNTY_FIPS) or table[required].isna().any().any():
        raise ValueError("county table is incomplete")

    # Swings into 2026 (positive = more Democratic in 2026).
    for base in ("pres24", "sen24", "gov25", "sen20"):
        table[f"swing_{base}_to_sen26"] = (
            table["sen26_margin"] - table[f"{base}_margin"]
        )
    table["swing_pres20_to_pres24"] = table["pres24_margin"] - table["pres20_margin"]
    # Relative to the state: did the county move more or less than NJ as a whole?
    statewide = statewide_margins(table)
    table["sen26_vs_state"] = table["sen26_margin"] - statewide["sen26"]
    table["pres24_vs_state"] = table["pres24_margin"] - statewide["pres24"]

    table.insert(0, "fips", table.index.map(COUNTY_FIPS))
    table.index.name = "county"
    status = {c.key: c.status for c in CONTESTS} | {"sen26": sen26_status}
    return table.sort_values("fips"), status


def statewide_margins(table: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    for key in [c.key for c in CONTESTS]:
        d, r, t = (table[f"{key}_{x}"].sum() for x in ("dem", "rep", "total"))
        out[key] = float((d - r) / t * 100)
    if "sen26_dem" in table and table["sen26_dem"].notna().all():
        d, r, t = (table[f"sen26_{x}"].sum() for x in ("dem", "rep", "total"))
        out["sen26"] = float((d - r) / t * 100)
    else:  # some counties only have a (rounded) secondary margin
        w = table["sen26_total"]
        out["sen26"] = float((table["sen26_margin"] * w).sum() / w.sum())
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    table, status = build()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_csv(PROCESSED / "county_margins.csv", float_format="%.2f")
    pd.Series(status, name="status").to_csv(PROCESSED / "county_margins_sources.csv")
    logger.info("wrote %s (%d counties)", PROCESSED / "county_margins.csv", len(table))
    for k, v in statewide_margins(table).items():
        logger.info("statewide %-7s D%+.2f  [%s]", k, v, status[k])


if __name__ == "__main__":
    main()
