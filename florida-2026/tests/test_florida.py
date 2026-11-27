"""Unit and integration tests for Mode A (run_florida.py and flcf/fl_files.py)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import build_story  # noqa: E402
import run_florida as rf  # noqa: E402
from flcf import fl_files as ff  # noqa: E402


def _pct_row(county, pct, contest, district, code, party, votes, cand="Smith"):
    return "\t".join([
        county, county, "1", "11/05/2024", "General", pct, 'Hall "A"',
        "1000", "400", "400", "200", contest, district, code, cand, party, "1", "1", str(votes),
    ])


def test_load_precinct_results_skips_recount_filename_only(tmp_path):
    # Parent directory includes "Recount", which must NOT cause normal files to be skipped.
    sub = tmp_path / "Recount_Archive"
    sub.mkdir()
    (sub / "AAA_PctResults.txt").write_text(
        "\n".join([
            _pct_row("AAA", "001", "President", "", ff.PRES_CODE, "DEM", 120, 'Bob "The" Dem'),
            _pct_row("AAA", "001", "President", "", ff.PRES_CODE, "REP", 80),
        ]) + "\n",
        encoding="latin-1",
    )
    (sub / "AAA_PctResults_Recount.txt").write_text(
        _pct_row("AAA", "001", "President", "", ff.PRES_CODE, "DEM", 999) + "\n",
        encoding="latin-1",
    )
    df = ff.load_precinct_results(sub)
    assert len(df) == 2
    assert df["votes"].sum() == 200


def test_load_enight_county_parses_nullable_int_district(tmp_path):
    f = tmp_path / "enight.txt"
    f.write_text(
        "CountyCode\tRaceCode\tRaceName\tPartyCode\tCanVotes\tCanNameLast\n"
        'AAA\tUSR\tRepresentative in Congress District 7\tDEM\t500\t"O\'Neil"\n'
        "AAA\tUSS\tUnited States Senator\tREP\t600\tJones\n"
        "AAA\tGOV\t\tDEM\t550\tJolly\n",
        encoding="latin-1",
    )
    df = ff.load_enight_county(f)
    assert str(df["district"].dtype) == "Int64"
    assert df.loc[0, "district"] == 7
    assert pd.isna(df.loc[1, "district"]) and pd.isna(df.loc[2, "district"])


def test_old_district_weights_drops_zero_vote_house_and_assigns_orphans():
    pct = pd.DataFrame([
        {"county_code": "AAA", "precinct": "1", "contest": ff.HOUSE_CONTEST, "district": "District 1",
         "contest_code": "H", "party": "DEM", "votes": 60},
        {"county_code": "AAA", "precinct": "1", "contest": ff.HOUSE_CONTEST, "district": "District 1",
         "contest_code": "H", "party": "REP", "votes": 40},
        # Zero-vote House precinct should not produce NaN weights
        {"county_code": "BRO", "precinct": "2", "contest": ff.HOUSE_CONTEST, "district": "District 22",
         "contest_code": "H", "party": "DEM", "votes": 0},
        # Orphan in BRO with pres votes -> assigned to uncontested old FL-20
        {"county_code": "BRO", "precinct": "2", "contest": "Pres", "district": "",
         "contest_code": ff.PRES_CODE, "party": "DEM", "votes": 200},
    ])
    w = rf.old_district_weights(pct)
    assert not w["w"].isna().any()
    row_bro = w[(w["county_code"] == "BRO") & (w["precinct"] == "2")]
    assert len(row_bro) == 1 and row_bro.iloc[0]["district"] == 20 and row_bro.iloc[0]["w"] == 1.0


def test_run_florida_end_to_end_synthetic(tmp_path):
    # Minimal 3-county synthetic Florida:
    # - AAA has unchanged district 1 (anchored)
    # - BRO has uncontested 2024 district 20 (orphan) and district 22
    # - ORA has uncontested 2026 district 10 and contested district 9
    pct_dir = tmp_path / "pct2024"
    pct_dir.mkdir()
    pct_lines = [
        # AAA: dist 1
        _pct_row("AAA", "1", "Pres", "", ff.PRES_CODE, "DEM", 400),
        _pct_row("AAA", "1", "Pres", "", ff.PRES_CODE, "REP", 600),
        _pct_row("AAA", "1", ff.HOUSE_CONTEST, "District 1", "H", "DEM", 390),
        _pct_row("AAA", "1", ff.HOUSE_CONTEST, "District 1", "H", "REP", 610),
        # BRO: dist 20 (no 2024 House) + dist 22
        _pct_row("BRO", "1", "Pres", "", ff.PRES_CODE, "DEM", 800),
        _pct_row("BRO", "1", "Pres", "", ff.PRES_CODE, "REP", 200),
        _pct_row("BRO", "2", "Pres", "", ff.PRES_CODE, "DEM", 600),
        _pct_row("BRO", "2", "Pres", "", ff.PRES_CODE, "REP", 400),
        _pct_row("BRO", "2", ff.HOUSE_CONTEST, "District 22", "H", "DEM", 590),
        _pct_row("BRO", "2", ff.HOUSE_CONTEST, "District 22", "H", "REP", 410),
        # ORA: dist 9 + dist 10
        _pct_row("ORA", "1", "Pres", "", ff.PRES_CODE, "DEM", 550),
        _pct_row("ORA", "1", "Pres", "", ff.PRES_CODE, "REP", 450),
        _pct_row("ORA", "1", ff.HOUSE_CONTEST, "District 9", "H", "DEM", 540),
        _pct_row("ORA", "1", ff.HOUSE_CONTEST, "District 9", "H", "REP", 460),
        _pct_row("ORA", "2", "Pres", "", ff.PRES_CODE, "DEM", 700),
        _pct_row("ORA", "2", "Pres", "", ff.PRES_CODE, "REP", 300),
        _pct_row("ORA", "2", ff.HOUSE_CONTEST, "District 10", "H", "DEM", 690),
        _pct_row("ORA", "2", ff.HOUSE_CONTEST, "District 10", "H", "REP", 310),
    ]
    (pct_dir / "ALL_PctResults.txt").write_text("\n".join(pct_lines) + "\n", encoding="latin-1")

    en_path = tmp_path / "enight.txt"
    en_rows = [
        "CountyCode\tRaceCode\tRaceName\tPartyCode\tCanVotes\tCanNameLast",
        # House (USR): ORA only reports dist 9; dist 10 is uncontested
        "AAA\tUSR\tRepresentative in Congress District 1\tDEM\t450\tA",
        "AAA\tUSR\tRepresentative in Congress District 1\tREP\t550\tB",
        "BRO\tUSR\tRepresentative in Congress District 20\tDEM\t820\tC",
        "BRO\tUSR\tRepresentative in Congress District 20\tREP\t180\tD",
        "BRO\tUSR\tRepresentative in Congress District 22\tDEM\t620\tE",
        "BRO\tUSR\tRepresentative in Congress District 22\tREP\t380\tF",
        "ORA\tUSR\tRepresentative in Congress District 9\tDEM\t560\tG",
        "ORA\tUSR\tRepresentative in Congress District 9\tREP\t440\tH",
        # Senate (USS)
        "AAA\tUSS\tUnited States Senator\tDEM\t440\tS1",
        "AAA\tUSS\tUnited States Senator\tREP\t560\tS2",
        "BRO\tUSS\tUnited States Senator\tDEM\t1400\tS1",
        "BRO\tUSS\tUnited States Senator\tREP\t600\tS2",
        "ORA\tUSS\tUnited States Senator\tDEM\t1260\tS1",
        "ORA\tUSS\tUnited States Senator\tREP\t740\tS2",
        # Governor (GOV)
        "AAA\tGOV\tGovernor\tDEM\t460\tG1",
        "AAA\tGOV\tGovernor\tREP\t540\tG2",
        "BRO\tGOV\tGovernor\tDEM\t1420\tG1",
        "BRO\tGOV\tGovernor\tREP\t580\tG2",
        "ORA\tGOV\tGovernor\tDEM\t1280\tG1",
        "ORA\tGOV\tGovernor\tREP\t720\tG2",
    ]
    en_path.write_text("\n".join(en_rows) + "\n", encoding="latin-1")

    out_dir = tmp_path / "out"
    args = argparse.Namespace(
        enight=str(en_path),
        pct2024=str(pct_dir),
        out=str(out_dir),
        sims=20,
        mc_sd=[0.10],
        anchor=[1],
        anchor_proxies=False,
    )
    rf.main(args)

    m = json.loads((out_dir / "metrics.json").read_text())
    assert m["_meta"]["anchored_vote_sets"] == ["house"]
    comp = pd.read_csv(out_dir / "district_comparison.csv")
    assert comp["district"].dtype.kind in ("i", "u")
    # Anchored FL-1 House matches reported 450/550 exactly
    fl1_house = comp[(comp.plan == "old_2022") & (comp.votes == "house") & (comp.district == 1)].iloc[0]
    assert np.isclose(fl1_house["D"], 450.0, atol=1e-3)
    assert np.isclose(fl1_house["R"], 550.0, atol=1e-3)


def test_targets_2026_rejects_duplicate_uncontested_county(monkeypatch):
    monkeypatch.setattr(rf, "UNCONTESTED_2026", {10: "ORA", 11: "ORA"})
    en = pd.DataFrame([
        {"county_code": "AAA", "race_code": "USR", "race_name": "District 1", "party": "DEM", "votes": 100.0, "district": 1},
        {"county_code": "AAA", "race_code": "USR", "race_name": "District 1", "party": "REP", "votes": 100.0, "district": 1},
        {"county_code": "AAA", "race_code": "USS", "race_name": "Senate", "party": "DEM", "votes": 100.0, "district": pd.NA},
        {"county_code": "AAA", "race_code": "USS", "race_name": "Senate", "party": "REP", "votes": 100.0, "district": pd.NA},
        {"county_code": "AAA", "race_code": "GOV", "race_name": "Gov", "party": "DEM", "votes": 100.0, "district": pd.NA},
        {"county_code": "AAA", "race_code": "GOV", "race_name": "Gov", "party": "REP", "votes": 100.0, "district": pd.NA},
    ])
    with pytest.raises(ValueError, match="at most one uncontested district"):
        rf.targets_2026(en)


def test_anchored_model_warns_on_negative_remainder(caplog):
    base = pd.DataFrame({
        "county_code": ["A", "A"],
        "district": [1, 2],
        "D": [500.0, 500.0],
        "R": [500.0, 500.0],
    })
    county_target = pd.DataFrame({"D": [600.0], "R": [600.0]}, index=["A"])
    # Anchored cell exceeds county D total -> negative remainder gets logged and clipped
    new_pieces = pd.DataFrame({"county_code": ["A"], "district": [1], "D": [700.0], "R": [200.0]})
    with caplog.at_level("WARNING"):
        model, skipped = rf.anchored_model(base, county_target, new_pieces, {1})
    assert skipped == []
    assert "negative anchored remainders" in caplog.text
    assert model.point().loc[1, "D"] == pytest.approx(700.0, abs=1e-3)


def test_build_story_refreshes_embedded_data(tmp_path):
    dest = tmp_path / "story.html"
    updated = build_story.update_story_html(ROOT / "out_florida", ROOT / "index.html", dest)
    assert updated["anchored_districts"] == [1, 2, 3, 4, 5, 6, 7, 27, 28]
    assert len(updated["maps"]["old"]) == 28 and len(updated["maps"]["new"]) == 28
    assert updated["backtest"] == {"mae": 1.61, "max": 8.06}
    assert dest.exists() and "const DATA =" in dest.read_text(encoding="utf-8")
