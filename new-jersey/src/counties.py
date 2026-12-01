"""NJ county names (as printed by the NJ Division of Elections) and Census FIPS codes."""

from __future__ import annotations

COUNTY_FIPS: dict[str, str] = {
    "ATLANTIC": "34001",
    "BERGEN": "34003",
    "BURLINGTON": "34005",
    "CAMDEN": "34007",
    "CAPE MAY": "34009",
    "CUMBERLAND": "34011",
    "ESSEX": "34013",
    "GLOUCESTER": "34015",
    "HUDSON": "34017",
    "HUNTERDON": "34019",
    "MERCER": "34021",
    "MIDDLESEX": "34023",
    "MONMOUTH": "34025",
    "MORRIS": "34027",
    "OCEAN": "34029",
    "PASSAIC": "34031",
    "SALEM": "34033",
    "SOMERSET": "34035",
    "SUSSEX": "34037",
    "UNION": "34039",
    "WARREN": "34041",
}

COUNTY_NAMES: tuple[str, ...] = tuple(COUNTY_FIPS)
