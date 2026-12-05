"""
build_weather_summary.py
========================
Turns a typical-year EPW weather file into the small JSON the engines read
(joulescan-dashboard/src/data/weather_mumbai.json). The raw EPW is not
committed; download it and run this script to reproduce the JSON.

Source used for the committed JSON
----------------------------------
Mumbai Santacruz (Chhatrapati Shivaji Intl. Airport), WMO 430030, TMYx 2011-2025,
from https://climate.onebuilding.org (WMO Region 2 - Asia / India / Maharashtra),
file IND_MH_Mumbai-Shivaji.Intl.AP.430030_TMYx.2011-2025.zip. TMYx files are
built from NOAA NCEI ISD station records and ECMWF ERA5 reanalysis.

What is computed, for each schedule and indoor setpoint (22-26 C, 50% RH)
----------------------------------------------------------------------
- hours in the schedule
  office: Monday-Friday 09:00-19:00 (EPW hour-ending 10..19), no holidays
  24x7:   every hour
- net degree-hours (K.h) for each surface:  sum over schedule hours of (T - T_set)
    air:     T = outdoor dry-bulb (glass conduction, air leaks)
    walls:   T = sol-air temperature on a vertical N/E/S/W surface
    roof:    T = sol-air temperature on a horizontal surface
  sol-air (ASHRAE Fundamentals, Ch. 18):  T_sa = T_o + alpha x I / h_o - eps x dR / h_o
    alpha = 0.7 (medium-coloured opaque surface), h_o = 17 W/m2K,
    eps x dR / h_o = 3.9 K for horizontal surfaces, 0 for vertical
  Net (not positive-only) degree-hours are used: in a building that is cooled
  for the whole schedule, cooler hours remove heat and lower the cooling load.
  The total is floored at 0.
- excess humidity (g/kg.h): sum of max(0, W_out - W_in), W_in at the setpoint
  and 50% RH. Moisture only adds load when outdoor air is wetter than indoor.
- solar (kWh/m2) on N/E/S/W and the roof over the schedule's hours
  (isotropic sky, ground reflectance 0.2).

Usage:  python build_weather_summary.py path/to/file.epw [--out path.json]
"""

import argparse
import json
import math
import os

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(REPO_DIR, "joulescan-dashboard", "src", "data", "weather_mumbai.json")

ALPHA_OPAQUE = 0.7
H_OUT = 17.0
ROOF_LONGWAVE_K = 3.9
GROUND_REFLECTANCE = 0.2
INDOOR_RH = 0.5
SETPOINTS = [22, 23, 24, 25, 26]
SURFACES = {"North": (0, 90), "East": (90, 90), "South": (180, 90), "West": (270, 90), "Roof": (0, 0)}
WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
MONTH_START = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]


def _psat(t_c: float) -> float:
    """Saturation vapour pressure, Pa (Magnus form, Alduchov & Eskridge 1996)."""
    return 610.94 * math.exp(17.625 * t_c / (t_c + 243.04))


def humidity_ratio(pv: float, p: float) -> float:
    """g water per kg dry air."""
    return 1000.0 * 0.622 * pv / (p - pv)


def read_epw(path: str):
    with open(path, encoding="latin-1") as f:
        lines = f.read().splitlines()
    loc = lines[0].split(",")
    location = {
        "name": loc[1], "region": loc[2], "country": loc[3], "source": loc[4], "wmo": loc[5],
        "lat": float(loc[6]), "lon": float(loc[7]), "tz": float(loc[8]), "elevation_m": float(loc[9]),
    }
    start_day = "Sunday"
    comments = []
    for ln in lines[1:8]:
        if ln.startswith("DATA PERIODS"):
            start_day = ln.split(",")[4].strip()
        if ln.startswith("COMMENTS"):
            comments.append(ln.split(",", 1)[1].strip().strip('"'))
    rows = []
    for ln in lines[8:]:
        c = ln.split(",")
        if len(c) < 22:
            continue
        rows.append({
            "month": int(c[1]), "day": int(c[2]), "hour": int(c[3]),
            "tdb": float(c[6]), "tdp": float(c[7]), "p": float(c[9]),
            "ghi": float(c[13]), "dni": float(c[14]), "dhi": float(c[15]),
        })
    if len(rows) != 8760:
        raise ValueError(f"Expected 8760 hourly rows, got {len(rows)}")
    return location, start_day, comments, rows


def incident_irradiance(r, doy: int, loc, az_surface: float, tilt: float) -> float:
    """W/m2 on a surface (azimuth from north, clockwise; tilt from horizontal)."""
    b = 2 * math.pi * (doy - 81) / 364
    eot_min = 9.87 * math.sin(2 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)
    solar_time = (r["hour"] - 0.5) + (4 * (loc["lon"] - 15 * loc["tz"]) + eot_min) / 60
    ha = math.radians(15 * (solar_time - 12))
    dec = math.radians(23.45 * math.sin(math.radians(360 * (284 + doy) / 365)))
    lat = math.radians(loc["lat"])
    cosz = math.sin(lat) * math.sin(dec) + math.cos(lat) * math.cos(dec) * math.cos(ha)
    if cosz <= 0:
        return 0.0
    z = math.acos(min(1.0, cosz))
    sun_az = math.atan2(
        -math.cos(dec) * math.sin(ha) / math.sin(z),
        (math.sin(dec) - math.sin(lat) * cosz) / (math.cos(lat) * math.sin(z)),
    )
    t = math.radians(tilt)
    cos_inc = cosz * math.cos(t) + math.sin(z) * math.sin(t) * math.cos(sun_az - math.radians(az_surface))
    return (
        r["dni"] * max(0.0, cos_inc)
        + r["dhi"] * (1 + math.cos(t)) / 2
        + r["ghi"] * GROUND_REFLECTANCE * (1 - math.cos(t)) / 2
    )


def summarise(path: str) -> dict:
    loc, start_day, comments, rows = read_epw(path)
    first_weekday = WEEKDAYS.index(start_day)
    schedules = {
        "office": ("Office, Monday-Friday 09:00-19:00",
                   lambda doy, hr: (first_weekday + doy - 1) % 7 in (1, 2, 3, 4, 5) and 10 <= hr <= 19),
        "24x7": ("24 x 7 (hospital, hotel, data centre)", lambda doy, hr: True),
    }
    # pre-compute per hour
    hourly = []
    for r in rows:
        doy = MONTH_START[r["month"] - 1] + r["day"]
        irr = {s: incident_irradiance(r, doy, loc, az, tilt) for s, (az, tilt) in SURFACES.items()}
        t_sa = {
            s: r["tdb"] + ALPHA_OPAQUE * irr[s] / H_OUT - (ROOF_LONGWAVE_K if SURFACES[s][1] == 0 else 0.0)
            for s in SURFACES
        }
        w_out = humidity_ratio(_psat(r["tdp"]), r["p"])
        hourly.append((doy, r, irr, t_sa, w_out))

    out = {
        "source": {
            "file": os.path.basename(path),
            "station": f"{loc['name']} (WMO {loc['wmo']})",
            "dataset": loc["source"],
            "lat": loc["lat"], "lon": loc["lon"], "elevation_m": loc["elevation_m"],
            "comments": comments,
            "url": "https://climate.onebuilding.org (WMO Region 2 - Asia / India / Maharashtra)",
            "credit": "Climate.OneBuilding.Org TMYx, derived from NOAA NCEI ISD and ECMWF ERA5",
        },
        "method": {
            "alphaOpaque": ALPHA_OPAQUE, "hOut": H_OUT, "roofLongwaveK": ROOF_LONGWAVE_K,
            "groundReflectance": GROUND_REFLECTANCE, "indoorRh": INDOOR_RH,
            "degreeHours": "net sum of (T - T_set) over schedule hours, floored at 0",
            "excessHumidity": "sum of max(0, W_out - W_in) over schedule hours, g/kg.h",
            "script": "build_weather_summary.py",
        },
        "schedules": {},
    }
    for key, (label, in_sched) in schedules.items():
        sel = [h for h in hourly if in_sched(h[0], h[1]["hour"])]
        n = len(sel)
        solar = {s: round(sum(h[2][s] for h in sel) / 1000.0, 1) for s in SURFACES}
        setpoints = {}
        for sp in SETPOINTS:
            w_in = humidity_ratio(INDOOR_RH * _psat(sp), 101325.0)
            dh = {"air": max(0.0, sum(h[1]["tdb"] - sp for h in sel))}
            for s in SURFACES:
                dh[s] = max(0.0, sum(h[3][s] - sp for h in sel))
            setpoints[str(sp)] = {
                "degreeHours": {k: round(v, 1) for k, v in dh.items()},
                "excessHumidityGh": round(sum(max(0.0, h[4] - w_in) for h in sel), 1),
                "indoorHumidityRatio": round(w_in, 3),
            }
        out["schedules"][key] = {
            "label": label,
            "hours": n,
            "meanOutdoorC": round(sum(h[1]["tdb"] for h in sel) / n, 2),
            "meanHumidityRatio": round(sum(h[4] for h in sel) / n, 2),
            "solarKwhM2": solar,
            "setpoints": setpoints,
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("epw")
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    data = summarise(args.epw)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[+] Wrote {args.out}")
    for k, s in data["schedules"].items():
        sp = s["setpoints"]["24"]
        eff = {x: round(v / s["hours"], 1) for x, v in sp["degreeHours"].items()}
        print(f"  {k:<7} {s['hours']} h  effective dT at 24 C: {eff}  "
              f"excess humidity {sp['excessHumidityGh'] / s['hours']:.2f} g/kg  solar {s['solarKwhM2']}")


if __name__ == "__main__":
    main()
