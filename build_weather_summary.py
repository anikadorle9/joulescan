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

Night scan conditions (drone flights)
-------------------------------------
Every night hour 22:00-05:00 (EPW hour-ending 23, 24, 1-5) is written to
weather_mumbai_night.json (used by the synthetic scan generator, not by the
dashboard): outdoor dry-bulb and dew point, wind, sky temperature from the
EPW horizontal infrared, rain in the last 3 h and hours after sunset.
weather_mumbai.json gets a `nightScan` summary: monthly night conditions and
the share of hours in which a reference defect is detectable, used to
recommend a scan window.

Usage:  python build_weather_summary.py path/to/file.epw [--out path.json] [--night-out path.json]
"""

import argparse
import json
import math
import os
import sys

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(REPO_DIR, "joulescan-dashboard", "src", "data", "weather_mumbai.json")
DEFAULT_NIGHT_OUT = os.path.join(REPO_DIR, "joulescan-dashboard", "src", "data", "weather_mumbai_night.json")
sys.path.insert(0, REPO_DIR)
import joulescan_physics as jp  # noqa: E402  (scan physics for the recommended window)

NIGHT_HOURS_ENDING = (23, 24, 1, 2, 3, 4, 5)   # 22:00-05:00
# Reference defect for the scan-window table: a facade patch, sound U 1.0,
# defect U 2.5 W/m2K, indoor 24 C.
REF_U_SOUND, REF_U_DEFECT, REF_T_IN = 1.0, 2.5, 24.0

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
            "ir": float(c[12]),
            "ghi": float(c[13]), "dni": float(c[14]), "dhi": float(c[15]),
            "wind": float(c[21]),
            "rain": max(0.0, float(c[33])) if c[33] not in ("", "999", "999.0") else 0.0,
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


def sunset_clock_hour(doy: int, loc) -> float:
    """Local standard clock time of sunset (hours)."""
    b = 2 * math.pi * (doy - 81) / 364
    eot_min = 9.87 * math.sin(2 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)
    dec = math.radians(23.45 * math.sin(math.radians(360 * (284 + doy) / 365)))
    lat = math.radians(loc["lat"])
    ws = math.degrees(math.acos(-math.tan(lat) * math.tan(dec)))
    solar_sunset = 12 + ws / 15
    return solar_sunset - (4 * (loc["lon"] - 15 * loc["tz"]) + eot_min) / 60


def night_samples(path: str):
    loc, _, _, rows = read_epw(path)
    out = []
    for i, r in enumerate(rows):
        if r["hour"] not in NIGHT_HOURS_ENDING:
            continue
        doy = MONTH_START[r["month"] - 1] + r["day"]
        mid = r["hour"] - 0.5
        if r["hour"] <= 5:   # after midnight: sunset was the previous day
            hrs = mid + 24 - sunset_clock_hour(doy - 1 if doy > 1 else 365, loc)
        else:
            hrs = mid - sunset_clock_hour(doy, loc)
        rain3 = sum(rows[j]["rain"] for j in range(max(0, i - 2), i + 1))
        out.append({
            "m": r["month"], "d": r["day"], "h": r["hour"],
            "tOut": r["tdb"], "tDew": r["tdp"], "wind": r["wind"],
            "tSky": round(jp.sky_temperature_c(r["tdb"], r["ir"]), 2),
            "rain3h": round(rain3, 1),
            "hrsAfterSunset": round(hrs, 2),
        })
    return out


def night_summary(samples) -> dict:
    """Monthly night conditions and detectability of a reference facade defect."""
    months = {}
    by_hour = {}
    for s_ in samples:
        f_sky = jp.sky_view_factor("West")
        ts = jp.forward_surface_temperature(REF_U_SOUND, REF_T_IN, s_["tOut"], s_["tSky"], s_["wind"], f_sky)
        td = jp.forward_surface_temperature(REF_U_DEFECT, REF_T_IN, s_["tOut"], s_["tSky"], s_["wind"], f_sky)
        wet = s_["rain3h"] >= jp.WET_RAIN_MM_3H or ts <= s_["tDew"]
        w = jp.scan_warnings(REF_T_IN, s_["tOut"], s_["wind"], "West", s_["hrsAfterSunset"], wet, td - ts)
        codes = {x["code"] for x in w}
        good = not (codes & {"undetectable", "wet_surface", "high_wind", "too_soon_after_sunset"})
        for key, bucket in ((s_["m"], months), (s_["h"], by_hour)):
            b = bucket.setdefault(key, {"n": 0, "good": 0, "dt10": 0, "tOut": 0.0, "wind": 0.0, "contrast": 0.0, "wet": 0})
            b["n"] += 1
            b["good"] += good
            b["dt10"] += abs(REF_T_IN - s_["tOut"]) >= jp.MIN_SCAN_DELTA_T
            b["tOut"] += s_["tOut"]
            b["wind"] += s_["wind"]
            b["contrast"] += abs(td - ts)
            b["wet"] += wet
    def fin(b):
        n = b["n"]
        return {"hours": n, "goodShare": round(b["good"] / n, 3), "deltaT10Share": round(b["dt10"] / n, 3),
                "meanTOut": round(b["tOut"] / n, 1), "meanWind": round(b["wind"] / n, 2),
                "meanContrastK": round(b["contrast"] / n, 2), "wetShare": round(b["wet"] / n, 3)}
    return {
        "reference": f"facade patch, sound U {REF_U_SOUND}, defect U {REF_U_DEFECT} W/m2K, indoor {REF_T_IN} C, west-facing",
        "goodMeans": "detectable contrast, dry, wind <= 4 m/s, >= 3 h after sunset ( |T_in - T_out| >= 10 K is reported separately)",
        "byMonth": {str(k): fin(v) for k, v in sorted(months.items())},
        "byHourEnding": {str(k): fin(v) for k, v in sorted(by_hour.items(), key=lambda kv: (kv[0] < 12, kv[0]))},
    }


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
    ap.add_argument("--night-out", default=DEFAULT_NIGHT_OUT)
    args = ap.parse_args()
    data = summarise(args.epw)
    samples = night_samples(args.epw)
    data["nightScan"] = night_summary(samples)
    with open(args.night_out, "w", encoding="utf-8") as f:
        json.dump({"source": data["source"], "fields": "m, d, h (EPW hour-ending), tOut, tDew (C), wind (m/s), tSky (C), "
                   "rain3h (mm), hrsAfterSunset", "samples": samples}, f, separators=(",", ":"))
    print(f"[+] Wrote {len(samples)} night samples -> {args.night_out}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"[+] Wrote {args.out}")
    for k, s in data["schedules"].items():
        sp = s["setpoints"]["24"]
        eff = {x: round(v / s["hours"], 1) for x, v in sp["degreeHours"].items()}
        print(f"  {k:<7} {s['hours']} h  effective dT at 24 C: {eff}  "
              f"excess humidity {sp['excessHumidityGh'] / s['hours']:.2f} g/kg  solar {s['solarKwhM2']}")
    print("  Night scan (reference facade defect): month  good%  |dT|>=10K%  meanTout  contrastK  wet%")
    for m, v in data["nightScan"]["byMonth"].items():
        print(f"    {m:>2}  {v['goodShare']:.0%}  {v['deltaT10Share']:.0%}  {v['meanTOut']}  {v['meanContrastK']}  {v['wetShare']:.0%}")
    for h, v in data["nightScan"]["byHourEnding"].items():
        print(f"    hour-ending {h:>2}: good {v['goodShare']:.0%}, contrast {v['meanContrastK']} K, wind {v['meanWind']}")


if __name__ == "__main__":
    main()
