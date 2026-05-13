"""
Reader for the DeltaTool startup.ini file.

Format (Tech Spec §4.1):

    [MODEL]
    2005
    hour
    urban

    [PARAMETERS]
    NO2;GAS;ugm-3
    O3;GAS;ugm-3
    ...

    [MONITORING]
    Station Code;Station Name;Station abbreviation;Altitude;Lon;Lat;GMTLag;Region;Station Type;Area Type;Siting;listOfvariables
    803620;MODENA_XX_SETTEMBRE;MXXS;30;10.9292;44.6431;GMT+1;EMR;background;urban;plane;NO2*NOx*O3*PM10*;
    ...

The semicolon is the field separator. listOfvariables is *-separated.
Lines beginning with `;` are treated as comments.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class Station:
    code: str
    name: str
    abbreviation: str
    altitude: float
    lon: float
    lat: float
    gmt_lag: int          # signed hours, e.g. GMT+1 -> +1, GMT-5 -> -5
    region: str
    station_type: str     # background / traffic / industrial
    area_type: str        # urban / suburban / rural
    siting: str
    variables: List[str]  # e.g. ['NO2','NOx','O3','PM10']


@dataclass
class Parameter:
    code: str             # NO2, O3, PM10, PM25
    type: str             # GAS / PM
    unit: str             # ugm-3


@dataclass
class Startup:
    year: int
    frequency: str        # 'hour' | 'day' | 'year'
    scale: str            # 'urban' | 'rural' | 'regional'
    parameters: Dict[str, Parameter]
    stations: Dict[str, Station]


def _parse_gmtlag(s: str) -> int:
    """Parse 'GMT+1' / 'GMT-5' / 'GMT0' into signed integer hours."""
    s = s.strip().upper().replace("GMT", "")
    if s in ("", "0", "+0", "-0"):
        return 0
    return int(s)


def load_startup(path: str | Path) -> Startup:
    """Load and parse a startup.ini file. Falls back from UTF-8 to CP1252."""
    p = Path(path)
    try:
        text = p.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = p.read_text(encoding="cp1252")

    section: str | None = None
    model_lines: List[str] = []
    param_lines: List[str] = []
    monitor_lines: List[str] = []

    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith(";"):
            continue
        if stripped.startswith("[") and stripped.endswith("]"):
            section = stripped[1:-1].upper()
            continue
        if section == "MODEL":
            model_lines.append(stripped)
        elif section == "PARAMETERS":
            param_lines.append(stripped)
        elif section == "MONITORING":
            monitor_lines.append(stripped)

    if len(model_lines) < 3:
        raise ValueError(
            f"{p}: [MODEL] section needs Year, frequency, Scale "
            f"(got {len(model_lines)} lines)"
        )
    year = int(model_lines[0])
    frequency = model_lines[1].lower()
    scale = model_lines[2].lower()

    parameters: Dict[str, Parameter] = {}
    for ln in param_lines:
        parts = [t.strip() for t in ln.split(";") if t.strip()]
        if len(parts) < 3:
            continue
        code, ptype, unit = parts[0], parts[1], parts[2]
        parameters[code] = Parameter(code=code, type=ptype, unit=unit)

    stations: Dict[str, Station] = {}
    for ln in monitor_lines:
        if ln.lower().startswith("station code"):
            continue
        parts = [t.strip() for t in ln.split(";")]
        if len(parts) < 12:
            continue
        try:
            code = parts[0]
            name = parts[1]
            abbrev = parts[2]
            altitude = float(parts[3]) if parts[3] else 0.0
            lon = float(parts[4])
            lat = float(parts[5])
            gmt_lag = _parse_gmtlag(parts[6])
            region = parts[7]
            stype = parts[8].lower()
            atype = parts[9].lower()
            siting = parts[10]
            varlist = [v for v in parts[11].split("*") if v]
        except (ValueError, IndexError):
            continue
        stations[code] = Station(
            code=code, name=name, abbreviation=abbrev, altitude=altitude,
            lon=lon, lat=lat, gmt_lag=gmt_lag, region=region,
            station_type=stype, area_type=atype, siting=siting, variables=varlist,
        )

    return Startup(year=year, frequency=frequency, scale=scale,
                   parameters=parameters, stations=stations)


def filter_stations(
    startup: Startup,
    pollutant: str,
    include_station_types: List[str],
    include_area_types: List[str],
) -> Dict[str, Station]:
    """Apply station-type / area-type / listOfvariables filters."""
    poll = pollutant.upper()
    out: Dict[str, Station] = {}
    for code, st in startup.stations.items():
        if st.station_type not in include_station_types:
            continue
        if st.area_type not in include_area_types:
            continue
        # listOfvariables is *-separated, case-insensitive match.
        if poll not in [v.upper() for v in st.variables]:
            continue
        out[code] = st
    return out
