"""Reconciliation and parser tests for the NJ election pipeline."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import TracebackType
from typing import Self

import pandas as pd
import pdfplumber
import pytest

import src.build_county_table as bct
import src.county_2026 as c26
from src import clarity
from src.build_county_table import (
    CONTESTS,
    DDHQ_2026,
    RAW,
    Contest,
    build,
    contest_frame,
    senate_2026_frame,
    statewide_margins,
)
from src.clarity import CLARITY_2026
from src.counties import COUNTY_FIPS
from src.county_2026 import (
    PDF_DIR,
    SUMMARY_PDFS,
    bergen_senate,
    clarity_senate,
    summary_pdf_senate,
    union_senate,
    warren_senate,
)
from src.parse_state_pdf import ADDRESS_TAIL, COUNTY_LINE, parse_contest_pdf

# AP statewide 2026 US Senate result (unofficial, updated 2026-11-20).
# AP's total covers the four ballot candidates only (no write-ins).
AP_SEN26_BOOKER = 1_873_468
AP_SEN26_MURPHY = 1_038_585
AP_SEN26_TOTAL = 2_990_722


@pytest.fixture(scope="module")
def table() -> pd.DataFrame:
    built, _ = build()
    return built


def test_fips_codes_are_the_21_nj_counties() -> None:
    assert len(COUNTY_FIPS) == 21
    assert all(
        re.fullmatch(r"340\d\d", f) and int(f[2:]) % 2 == 1
        for f in COUNTY_FIPS.values()
    )


@pytest.mark.parametrize("contest", CONTESTS, ids=lambda c: c.key)
def test_county_votes_reconcile_with_statewide_candidate_totals(
    contest: Contest,
) -> None:
    result = parse_contest_pdf(contest.pdf)
    assert result.candidates, "no candidates parsed"
    for cand in result.candidates:
        assert set(cand.county_votes) == set(COUNTY_FIPS), cand.name
        assert sum(cand.county_votes.values()) == cand.reported_total, cand.name
    parties = [c.party for c in result.candidates]
    assert parties.count("DEM") == 1 and parties.count("REP") == 1


@pytest.mark.parametrize("contest", CONTESTS, ids=lambda c: c.key)
def test_margin_columns_are_bounded(contest: Contest) -> None:
    df = contest_frame(contest)
    key = contest.key
    assert (df[f"{key}_dem"] + df[f"{key}_rep"] <= df[f"{key}_total"]).all()
    assert df[f"{key}_margin"].between(-100, 100).all()


def test_known_statewide_margins(table: pd.DataFrame) -> None:
    # Published certified statewide margins (D minus R, % of total votes).
    expected = {"pres20": 15.94, "gov21": 3.22, "pres24": 5.91, "sen24": 9.62}
    got = statewide_margins(table)
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, abs=0.01), key


def test_sen26_uses_official_sources_for_every_county(
    table: pd.DataFrame,
) -> None:
    assert (table["sen26_source"] == "certified (NJ DOS)").all()


def test_sen26_county_sums_reconcile_with_ap_statewide(table: pd.DataFrame) -> None:
    # County certified canvasses can be slightly later than AP's last update.
    assert table["sen26_dem"].sum() == pytest.approx(AP_SEN26_BOOKER, rel=5e-4)
    assert table["sen26_rep"].sum() == pytest.approx(AP_SEN26_MURPHY, rel=5e-4)
    # County totals include write-ins, which AP leaves out: allow up to 0.5%.
    assert 0 <= table["sen26_total"].sum() - AP_SEN26_TOTAL < 0.005 * AP_SEN26_TOTAL


def test_sen26_official_margins_agree_with_ddhq(table: pd.DataFrame) -> None:
    ddhq = pd.read_csv(DDHQ_2026, comment="#").set_index("county")
    sign = ddhq["leader"].map({"Booker": 1, "Murphy": -1})
    diff = (table["sen26_margin"] - ddhq["margin_pts"] * sign).abs()
    assert (diff < 0.3).all(), diff[diff >= 0.3]


def test_clarity_matches_county_official_pdf_for_cumberland() -> None:
    pdf = PDF_DIR / "cumberland_official_summary.pdf"
    if not pdf.exists():
        pytest.skip(f"optional raw PDF not present: {pdf.name}")
    from_pdf = summary_pdf_senate("CUMBERLAND", pdf)
    from_clarity = clarity_senate("CUMBERLAND")
    assert (from_pdf.dem, from_pdf.rep, from_pdf.total) == (
        from_clarity.dem,
        from_clarity.rep,
        from_clarity.total,
    )


@pytest.mark.parametrize("county", sorted(CLARITY_2026))
def test_clarity_senate_parses_all_counties(county: str) -> None:
    res = clarity_senate(county)
    assert res.dem > 0 and res.rep > 0
    assert res.dem + res.rep <= res.total


def test_burlington_clarity_does_not_double_count_surname_write_ins() -> None:
    # Individual write-ins ("Murphy", "Murphy Conoway Jr") are already included in
    # Burlington's "Personal Choice" aggregate row (131); total must be 170,316.
    res = clarity_senate("BURLINGTON")
    assert (res.dem, res.rep, res.total) == (112_010, 54_964, 170_316)


def test_clarity_senate_selects_highest_numeric_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = [
        {
            "C": "US Senate",
            "CH": [
                "Cory Booker",
                "Justin Murphy",
                "Veronica Fernandez",
                "Joanne Kuniansky",
            ],
            "P": ["DEM", "REP", "", ""],
            "V": [100, 50, 5, 5],
        }
    ]
    newer = [
        {
            "C": "US Senate",
            "CH": [
                "Cory Booker",
                "Justin Murphy",
                "Veronica Fernandez",
                "Joanne Kuniansky",
            ],
            "P": ["DEM", "REP", "", ""],
            "V": [200, 80, 10, 10],
        }
    ]
    (tmp_path / "atlantic_127487_v99999_summary.json").write_text(json.dumps(sample))
    (tmp_path / "atlantic_127487_v100000_summary.json").write_text(json.dumps(newer))
    monkeypatch.setattr(c26, "CLARITY_DIR", tmp_path)
    res = clarity_senate("ATLANTIC")
    assert (res.dem, res.rep, res.total) == (200, 80, 300)
    assert res.source == "atlantic_127487_v100000_summary.json"


@pytest.mark.parametrize("county", SUMMARY_PDFS)
def test_summary_pdf_senate_all_counties(county: str) -> None:
    path = PDF_DIR / f"{county.lower()}.pdf"
    if not path.exists():
        pytest.skip(f"optional raw PDF not present: {path.name}")
    res = summary_pdf_senate(county, path)
    assert res.dem > 0 and res.rep > 0
    assert res.dem + res.rep <= res.total


def test_bergen_pdf_parser() -> None:
    path = PDF_DIR / "bergen.pdf"
    if not path.exists():
        pytest.skip(f"optional raw PDF not present: {path.name}")
    bergen = bergen_senate(path)
    assert (bergen.dem, bergen.rep, bergen.total) == (193_707, 115_114, 317_443)


def test_warren_pdf_parser() -> None:
    warren = warren_senate(PDF_DIR / "warren.pdf")
    assert (warren.dem, warren.rep, warren.total) == (20_238, 20_494, 42_069)


def test_union_senate_raises_when_no_blocks_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakePage:
        def extract_text(self) -> str:
            return "Unrelated content"

    class _FakePDF:
        def __init__(self) -> None:
            self.pages = [_FakePage()]

        def __enter__(self) -> Self:
            return self

        def __exit__(
            self,
            exc_type: type[BaseException] | None,
            exc: BaseException | None,
            tb: TracebackType | None,
        ) -> None:
            return None

    monkeypatch.setattr(pdfplumber, "open", lambda _p: _FakePDF())
    with pytest.raises(ValueError, match="no district Senate blocks found"):
        union_senate(tmp_path / "empty_union.pdf")


def test_parse_contest_pdf_handles_special_district_pdf() -> None:
    pdf = RAW / "2026" / "2026-official-special-general-results-us-house-11cd.pdf"
    res = parse_contest_pdf(pdf)
    assert [(c.name, c.party, c.reported_total) for c in res.candidates] == [
        ("ANALILIA MEJIA", "DEM", 81_825),
        ("JOE HATHAWAY", "REP", 53_520),
        ("ALAN B. BOND", "OTH", 625),
    ]


def test_senate_2026_official_pdf_branch_sets_source_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Reuse a certified statewide Senate PDF to verify the OFFICIAL_2026 code path.
    monkeypatch.setattr(
        bct,
        "OFFICIAL_2026",
        RAW / "2024" / "2024-official-general-results-us-senate.pdf",
    )
    frame, status = senate_2026_frame()
    assert status == "certified (NJ DOS)"
    assert (frame["sen26_source"] == "certified (NJ DOS)").all()
    built, built_status = build()
    assert built_status["sen26"] == "certified (NJ DOS)"
    assert (built["sen26_source"] == "certified (NJ DOS)").all()


def test_senate_2026_ddhq_fallback_preserves_nullable_ints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    partial = pd.read_csv(bct.COUNTY_2026)
    partial = partial[partial["county"] != "WARREN"]
    partial_csv = tmp_path / "sen26_partial.csv"
    partial.to_csv(partial_csv, index=False)
    monkeypatch.setattr(bct, "OFFICIAL_2026", tmp_path / "missing_certified.pdf")
    monkeypatch.setattr(bct, "COUNTY_2026", partial_csv)
    frame, status = senate_2026_frame()
    assert "WARREN" in status
    assert frame.loc["WARREN", "sen26_source"] == "secondary (DDHQ)"
    assert bool(frame["sen26_dem"].isna().loc["WARREN"])
    assert str(frame["sen26_dem"].dtype) == "Int64"
    built, _ = build()
    assert statewide_margins(built)["sen26"] == pytest.approx(27.87, abs=0.05)


def test_clarity_download_preserves_raw_bytes_and_skips_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw_summary = b'[{"C":"US Senate","CH":[],"P":[],"V":[]}]'
    raw_settings = b'{"websiteupdatedat":"11/20/2026 2:08:45 PM EST"}'
    calls: list[str] = []

    def fake_get(url: str) -> bytes:
        calls.append(url)
        if url.endswith("/current_ver.txt"):
            return b"123456\n"
        if url.endswith("/summary.json"):
            return raw_summary
        if url.endswith("/electionsettings.json"):
            return raw_settings
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(clarity, "_get", fake_get)
    saved = clarity.download("ATLANTIC", "Atlantic", 127487, out_dir=tmp_path)
    assert saved.read_bytes() == raw_summary
    settings_file = tmp_path / "atlantic_127487_v123456_electionsettings.json"
    assert settings_file.read_bytes() == raw_settings
    for f in (saved, settings_file):
        src_txt = (tmp_path / f"{f.name}.source.txt").read_text()
        assert "status: unofficial" in src_txt
        assert "11/20/2026 2:08:45 PM EST" in src_txt

    # Re-running on the same version must not re-fetch or overwrite raw files.
    calls.clear()
    clarity.download("ATLANTIC", "Atlantic", 127487, out_dir=tmp_path)
    assert len(calls) == 1 and calls[0].endswith("/current_ver.txt")


def test_all_raw_files_have_provenance() -> None:
    missing: list[Path] = []
    for p in sorted(RAW.rglob("*")):
        if not p.is_file() or p.name.endswith(".source.txt"):
            continue
        sidecar = p.with_name(p.name + ".source.txt")
        if sidecar.exists():
            continue
        if p.suffix == ".csv" and any(
            "source:" in ln.lower() for ln in p.read_text().splitlines()[:5]
        ):
            continue
        missing.append(p)
    assert not missing, f"raw files missing provenance: {missing}"


def test_address_lines_are_not_county_tallies() -> None:
    line = "UNION CITY, NJ 07087"
    assert COUNTY_LINE.match(line) and ADDRESS_TAIL.search(line)
    assert not ADDRESS_TAIL.search("UNION DEMOCRATIC 124,470")
