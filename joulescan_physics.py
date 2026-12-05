"""
joulescan_physics.py
====================
Single source of truth for JouleScan physics, finance and retrofit decisions.

Everything numeric that a user sees (heat gain, kWh, Rs, payback, NPV, CO2, the
chosen product, priority and severity) is computed here with explicit rules.
Loads counted: conduction through the defect, the latent (humidity) load of
air leaks, and the solar gain a film or cool-roof coating keeps out. The
climate comes from a typical-year weather file (Mumbai TMYx 2011-2025),
summarised by build_weather_summary.py into src/data/weather_mumbai.json:
degree-hours (air for glass and leaks, sol-air for walls and roofs), excess
humidity and solar radiation over the building's cooling schedule.

The ML models in joulescan_inference.py are surrogates trained on synthetic
data; they never override these numbers.

The dashboard engine (joulescan-dashboard/src/utils/engine.ts) mirrors this
file line for line. If you change a constant or a rule here, change it there.

Dashboard data is never re-typed in Python: the 8 hotspots are parsed from
src/data/anomalies.ts, the 38 products from src/data/retrofits.ts and the
default building parameters from src/utils/engine.ts.
"""

from __future__ import annotations

import math
import os
import re
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

# ==============================================================================
# CONSTANTS (decisions D0 in JOULESCAN_CONTEXT_AND_FIXES.md)
# ==============================================================================

ACCESS_OVERHEAD = 0.25          # D0-1: access / installation overhead for facade work (rope access / scaffold)
LOW_ACCESS_OVERHEAD = 0.05      # roof and ground-level entrance: reached without scaffold or rope access
LOW_ACCESS_ORIENTATIONS = ("Roof", "Entrance")
PACKAGE_MAX_MONTHS = 36.0       # recommended package: fixes whose payback is at most 3 years
SAVINGS_UNCERTAINTY = 0.20      # +/- band on annual savings shown with every payback
TARIFF_ESCALATION = 0.05        # D0-2: electricity tariff escalation per year
DISCOUNT_RATE = 0.08            # D0-3: discount rate (cost of capital)
GRID_EMISSION_FACTOR = 0.72     # D0-5: kg CO2 per kWh (CEA CO2 baseline database)
NPV_SHORT_YEARS = 5             # D0-9: short NPV horizon (lifetime NPV uses product life)
POST_U_FLOOR_FRACTION = 0.9     # C3: a retrofit cannot beat 90% of the design U-value

# D0-7: priority by the chosen product's payback (months)
P1_MAX_MONTHS = 12.0            # P1: payback < 12
P2_MAX_MONTHS = 24.0            # P2: 12 <= payback <= 24, P3: > 24
PRIORITY_P1 = "P1 (<12 mo)"
PRIORITY_P2 = "P2 (12-24 mo)"
PRIORITY_P3 = "P3 (>24 mo)"
PRIORITY_LABELS = [PRIORITY_P1, PRIORITY_P2, PRIORITY_P3]

# D0-8: severity by heat gain (kW), independent of cost
SEVERITY_HIGH_MIN_KW = 6.0      # High: Q >= 6 kW
SEVERITY_MEDIUM_MIN_KW = 2.5    # Medium: 2.5 <= Q < 6 kW, Low: Q < 2.5 kW
SEVERITY_LABELS = ["High", "Medium", "Low"]

# D0-6: the dashboard's 7 defect classes
DEFECT_CLASSES = [
    "Window Seal",
    "Thermal Bridge",
    "Air Infiltration",
    "Insulation Gap",
    "Glazing Degradation",
    "Moisture Ingress",
    "Uninsulated Roof",
]

# ------------------------------------------------------------------------------
# Unit conversions for catalog prices that are not quoted per m2 (D1).
# All prices are converted to Rs per m2 of defect area.
# ------------------------------------------------------------------------------
# Running metres of perimeter joint per m2 of window / facade panel. A typical
# 1.2 m x 1.5 m commercial window pane has 5.4 m of perimeter for 1.8 m2 of
# glass (3.0 m/m2); larger curtain-wall lites are lower. 2.3 m/m2 is used.
JOINT_M_PER_M2 = 2.3
# One 600 ml cartridge / sausage / tube of sealant fills ~12 m of a typical
# 10 mm x 5 mm facade joint (600 cm3 / 0.5 cm2 = 12 m).
JOINT_M_PER_CARTRIDGE = 12.0
# One commercial door set (leaf + frame perimeter) treats ~4 m2 of opening.
M2_PER_DOOR_SET = 4.0
# Slab-edge / bracket thermal bridges: ~3.3 m of bridge per m2 of affected
# band (a 0.3 m tall slab-edge band has 1 m of edge per 0.3 m2).
SLAB_EDGE_M_PER_M2 = 3.3

# Linear-metre ratio per defect class (thermal bridges are slab edges,
# everything else sold by the metre is a perimeter joint).
LINEAR_M_PER_M2_BY_CLASS = {
    "Thermal Bridge": SLAB_EDGE_M_PER_M2,
}

# ------------------------------------------------------------------------------
# Electricity tariffs (marginal Rs per kWh saved: energy + wheeling charge).
# Billing is per kVAh for these categories; at the near-unity power factor of
# commercial buildings kVAh ~ kWh, so using the kVAh rate per kWh is slightly
# conservative. Fuel adjustment charge (MSEDCL FAC was nil in March 2025: the
# FAC fund was in surplus) and electricity duty are not added: conservative.
# ------------------------------------------------------------------------------
TARIFFS = {
    "msedcl_ht2": {
        "label": "MSEDCL HT II Commercial (Navi Mumbai, Thane, Pune, rest of Maharashtra)",
        "rate": 14.53, "energy": 13.72, "wheeling": 0.81, "demand_per_kva_month": 650,
        "source": "MERC Order, Case No. 75 of 2025 (25 Mar 2026), Annexure II, HT tariff FY 2026-27",
    },
    "msedcl_lt2c": {
        "label": "MSEDCL LT II(C) Commercial > 50 kW",
        "rate": 16.42, "energy": 14.89, "wheeling": 1.52, "demand_per_kva_month": 550,
        "source": "MERC Order, Case No. 75 of 2025 (25 Mar 2026), Annexure II, LT tariff FY 2026-27",
    },
    "aeml_ht2": {
        "label": "Adani Electricity Mumbai HT II Commercial (Mumbai city and suburbs)",
        "rate": 6.54, "energy": 5.97, "wheeling": 0.57, "demand_per_kva_month": 300,
        "source": "MERC MYT Order for AEML-D, Case No. 211 of 2024, Table 6-53, FY 2026-27 (ToD not modelled)",
    },
}
DEFAULT_UTILITY = "msedcl_ht2"

# ------------------------------------------------------------------------------
# Climate (weather file) and schedules
# ------------------------------------------------------------------------------
SCHEDULES = ("office", "24x7")
DEFAULT_SCHEDULE = "office"
DEFAULT_SETPOINT = 24.0
SETPOINT_MIN, SETPOINT_MAX = 22.0, 26.0
FACADES = ("North", "East", "South", "West")
# Glass and air leaks see outdoor air temperature; opaque walls and roofs see
# the sol-air temperature of their orientation (sun on the surface).
AIR_TEMPERATURE_CLASSES = ("Window Seal", "Air Infiltration", "Glazing Degradation")

# ------------------------------------------------------------------------------
# Solar gain (glazing film / glass and cool-roof coatings)
# ------------------------------------------------------------------------------
# ASHRAE summer exterior surface film coefficient, W/m2K. A roof that absorbs
# a fraction alpha of irradiance I runs alpha x I / h_o hotter (sol-air), so a
# coating that lowers alpha by d_alpha cuts heat through the roof by
# U x d_alpha x I / h_o.
EXTERIOR_FILM_COEFF = 17.0
# How each product's catalog `shgcImprovement` is read, by defect class:
#   'shgc'        glass: drop in solar heat gain coefficient
#   'absorptance' cool roof: drop in solar absorptance
SOLAR_MODE_BY_CLASS = {
    "Glazing Degradation": "shgc",
    "Uninsulated Roof": "absorptance",
}
# Fallback when a Defect is built by hand without solar_irradiance: the
# weather file's annual (24x7) irradiance x min(1, hours / DAYLIGHT_HOURS).
DAYLIGHT_HOURS = 4380.0

# ------------------------------------------------------------------------------
# Latent (humidity) load of air leaks
# ------------------------------------------------------------------------------
# ASHRAE air-load factors per L/s of outdoor air: sensible 1.23 W/K,
# latent 3.01 W per g/kg of humidity-ratio difference. A leak whose sensible
# conductance is dU x A (W/K) carries dU x A / 1.23 L/s of air, which also
# brings in latent heat = dU x A x (3.01 / 1.23) x dW.
AIR_SENSIBLE_FACTOR = 1.23
AIR_LATENT_FACTOR = 3.01
LATENT_CLASSES = ("Air Infiltration", "Window Seal")
# Used only when a Defect is built by hand: Mumbai TMYx office-hours mean
# excess humidity at 24 C / 50% RH (8.4 g/kg).
DEFAULT_HUMIDITY_DELTA = 8.4

# City presets relative to Mumbai's weather file: (humidity scale, solar scale).
# Only Mumbai is from a weather file; the others are approximate until their
# EPW summaries are added (run build_weather_summary.py on the city's TMYx).
CLIMATES = {
    "Mumbai": (1.00, 1.00),
    "Chennai": (1.06, 1.05),
    "Kolkata": (1.00, 0.95),
    "Delhi NCR": (0.63, 0.97),
    "Ahmedabad": (0.56, 1.05),
    "Pune": (0.56, 1.00),
    "Hyderabad": (0.50, 1.05),
    "Bengaluru": (0.38, 1.00),
}

# ------------------------------------------------------------------------------
# Repository paths
# ------------------------------------------------------------------------------
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DASHBOARD_SRC = os.path.join(REPO_DIR, "joulescan-dashboard", "src")
ANOMALIES_TS = os.path.join(DASHBOARD_SRC, "data", "anomalies.ts")
RETROFITS_TS = os.path.join(DASHBOARD_SRC, "data", "retrofits.ts")
ENGINE_TS = os.path.join(DASHBOARD_SRC, "utils", "engine.ts")
WEATHER_JSON = os.path.join(DASHBOARD_SRC, "data", "weather_mumbai.json")


# ==============================================================================
# CORE PHYSICS (Part A2)
# ==============================================================================

def heat_gain_kw(delta_u: float, area_m2: float, delta_t: float) -> float:
    """Q = dU x Area x dT / 1000  (kW of extra heat)."""
    return delta_u * area_m2 * delta_t / 1000.0


def latent_heat_gain_kw(delta_u: float, area_m2: float, humidity_delta: float) -> float:
    """Latent load of the air a leak lets in: dU x A x (3.01/1.23) x dW / 1000 (kW)."""
    return delta_u * area_m2 * (AIR_LATENT_FACTOR / AIR_SENSIBLE_FACTOR) * max(0.0, humidity_delta) / 1000.0


def solar_heat_saved_kwh(mode: Optional[str], improvement: float, area_m2: float, irradiance: float, u_roof: float) -> float:
    """
    Annual heat (kWh thermal) a solar-control product keeps out, from the
    irradiance on the surface during cooled hours (kWh/m2).
      glass:      A x I x dSHGC
      cool roof:  A x I x d_alpha x U / h_o
    """
    if mode is None or improvement <= 0:
        return 0.0
    base = area_m2 * irradiance * improvement
    if mode == "shgc":
        return base
    if mode == "absorptance":
        return base * u_roof / EXTERIOR_FILM_COEFF
    raise ValueError(f"Unknown solar mode {mode!r}")


def access_overhead_for(orientation: str, facade_overhead: float = ACCESS_OVERHEAD) -> float:
    """Roof and ground-level entrance work needs no scaffold or rope access."""
    return LOW_ACCESS_OVERHEAD if orientation in LOW_ACCESS_ORIENTATIONS else facade_overhead


def payback_band(capex: float, annual_savings: float, uncertainty: float = SAVINGS_UNCERTAINTY):
    """(low, high) payback months if savings are +/- uncertainty."""
    return (
        payback_months(capex, annual_savings * (1 + uncertainty)),
        payback_months(capex, annual_savings * (1 - uncertainty)),
    )


def annual_kwh(q_kw: float, cooling_hours: float, cop: float) -> float:
    """Electricity per year to remove Q: kWh = Q x hours / COP."""
    return q_kw * cooling_hours / cop


def annual_inr(kwh: float, tariff: float) -> float:
    return kwh * tariff


def co2_tonnes(kwh: float) -> float:
    """t CO2 per year = kWh x grid factor / 1000."""
    return kwh * GRID_EMISSION_FACTOR / 1000.0


def payback_months(capex: float, annual_savings: float) -> float:
    """Simple payback in months; infinite when nothing is saved."""
    if annual_savings <= 0:
        return math.inf
    return capex / annual_savings * 12.0


def npv(
    capex: float,
    annual_savings: float,
    years: int,
    escalation: float = TARIFF_ESCALATION,
    discount: float = DISCOUNT_RATE,
) -> float:
    """
    NPV = -capex + sum_{t=1..years} savings x (1+esc)^(t-1) / (1+disc)^t
    Savings escalate with the tariff and every year is discounted.
    """
    total = -capex
    for t in range(1, int(years) + 1):
        total += annual_savings * (1 + escalation) ** (t - 1) / (1 + discount) ** t
    return total


def priority_from_payback(months: float) -> str:
    """D0-7: P1 < 12 months, P2 12-24 months, P3 > 24 months."""
    if months < P1_MAX_MONTHS:
        return PRIORITY_P1
    if months <= P2_MAX_MONTHS:
        return PRIORITY_P2
    return PRIORITY_P3


def severity_from_heat_gain(q_kw: float) -> str:
    """D0-8: High >= 6 kW, Medium 2.5-6 kW, Low < 2.5 kW."""
    if q_kw >= SEVERITY_HIGH_MIN_KW:
        return "High"
    if q_kw >= SEVERITY_MEDIUM_MIN_KW:
        return "Medium"
    return "Low"


# ==============================================================================
# WEATHER (typical year, summarised by build_weather_summary.py)
# ==============================================================================

_WEATHER_CACHE: Dict[str, Any] = {}


def load_weather(path: str = WEATHER_JSON) -> Dict[str, Any]:
    if path not in _WEATHER_CACHE:
        with open(path, encoding="utf-8") as f:
            _WEATHER_CACHE[path] = json.load(f)
    return _WEATHER_CACHE[path]


def _setpoint_value(sched: Dict[str, Any], setpoint: float, getter) -> float:
    """Linear interpolation between the integer setpoints in the weather JSON."""
    sp = min(SETPOINT_MAX, max(SETPOINT_MIN, float(setpoint)))
    lo = math.floor(sp)
    hi = min(int(SETPOINT_MAX), lo + 1)
    v_lo = getter(sched["setpoints"][str(lo)])
    if hi == lo:
        return v_lo
    v_hi = getter(sched["setpoints"][str(hi)])
    return v_lo + (v_hi - v_lo) * (sp - lo)


def surface_key(defect_type: str, orientation: str) -> str:
    """Which degree-hours apply: 'air' for glass and leaks, else the sol-air surface."""
    if defect_type in AIR_TEMPERATURE_CLASSES:
        return "air"
    if orientation == "Roof" or defect_type == "Uninsulated Roof":
        return "Roof"
    return orientation if orientation in FACADES else "air"


def surface_solar(sched: Dict[str, Any], orientation: str) -> float:
    """kWh/m2 on the surface over the schedule; facade average if unknown."""
    sol = sched["solarKwhM2"]
    if orientation in sol:
        return sol[orientation]
    return sum(sol[f] for f in FACADES) / len(FACADES)


@dataclass
class DefectClimate:
    delta_t: float            # effective dT = degree-hours / hours (C)
    cooling_hours: float      # hours in the schedule
    humidity_delta: float     # mean excess humidity over the schedule (g/kg)
    solar_irradiance: float   # kWh/m2 on the surface over the schedule


def defect_climate(
    defect_type: str,
    orientation: str,
    schedule: str = DEFAULT_SCHEDULE,
    setpoint: float = DEFAULT_SETPOINT,
    humidity_scale: float = 1.0,
    solar_scale: float = 1.0,
    weather: Optional[Dict[str, Any]] = None,
) -> DefectClimate:
    weather = weather or load_weather()
    if schedule not in weather["schedules"]:
        raise ValueError(f"Unknown schedule {schedule!r}. Valid: {', '.join(weather['schedules'])}")
    sched = weather["schedules"][schedule]
    hours = float(sched["hours"])
    key = surface_key(defect_type, orientation)
    dh = _setpoint_value(sched, setpoint, lambda x: x["degreeHours"][key])
    gh = _setpoint_value(sched, setpoint, lambda x: x["excessHumidityGh"])
    return DefectClimate(
        delta_t=dh / hours,
        cooling_hours=hours,
        humidity_delta=gh / hours * humidity_scale,
        solar_irradiance=surface_solar(sched, orientation) * solar_scale,
    )


def fallback_solar_irradiance(orientation: str, cooling_hours: float) -> float:
    """Irradiance for a hand-built Defect with no solar_irradiance given."""
    annual = surface_solar(load_weather()["schedules"]["24x7"], orientation)
    return annual * min(1.0, cooling_hours / DAYLIGHT_HOURS)


# ==============================================================================
# DRONE SCAN: forward model (synthetic scans) and inverse U estimate
# ==============================================================================
# Steady-state energy balance at the outer surface of a wall/roof patch at
# night (no sun), per m2, heat flux into the wall positive:
#   q = h_c (T_out - T_s) + eps x sigma x (F_sky T_sky^4 + F_gnd T_gnd^4 - T_s^4)
#   q = K (T_s - T_in),  K = 1 / (1/U - R_se)  (outer surface to indoor air)
# A defect (higher U, higher K) sits closer to the indoor temperature. In a
# cooled building whose outdoor environment is warmer than indoors it is a
# cold spot; when the environment is cooler (winter night, or a roof
# radiating to a clear sky) it is a warm spot.
STEFAN_BOLTZMANN = 5.670374419e-8   # W/m2K4
SCAN_EMISSIVITY = 0.90              # building surfaces (ISO 6781 / ASTM C1060 practice)
R_SE = 0.04                         # m2K/W, standard external surface resistance (ISO 6946)
CAMERA_NOISE_K = 0.30               # radiometric camera noise, 1 sigma (K)
DETECTION_FACTOR = 3.0              # contrast must exceed 3 x camera noise
MIN_SCAN_DELTA_T = 10.0             # K, |T_in - T_out| (ASTM C1060 / ISO 6781 guidance)
MAX_SCAN_WIND = 4.0                 # m/s
MIN_HOURS_AFTER_SUNSET = 3.0        # for sun-loaded surfaces
SUN_LOADED_ORIENTATIONS = ("West", "South", "Roof")
WET_RAIN_MM_3H = 0.5                # rain in the current + previous 2 hours that wets the surface
MAX_U_REL_SIGMA = 0.20              # U estimate unreliable if camera noise alone gives > +/-20%


def convective_coeff(wind_ms: float) -> float:
    """h_c = 4 + 4 v  (ISO 6946 Annex)."""
    return 4.0 + 4.0 * max(0.0, wind_ms)


def sky_view_factor(orientation: str) -> float:
    """Walls see half sky / half ground; roofs see the sky."""
    return 1.0 if orientation == "Roof" else 0.5


def sky_temperature_c(t_out: float, horizontal_ir: Optional[float] = None) -> float:
    """From the EPW horizontal infrared (W/m2); Swinbank (1963) fallback T_sky = 0.0552 T_out^1.5 (K)."""
    if horizontal_ir is not None and horizontal_ir > 0:
        return (horizontal_ir / STEFAN_BOLTZMANN) ** 0.25 - 273.15
    return 0.0552 * (t_out + 273.15) ** 1.5 - 273.15


def outer_surface_heat_flux(t_s: float, t_out: float, t_sky: float, wind_ms: float, f_sky: float,
                            emissivity: float = SCAN_EMISSIVITY) -> float:
    """W/m2 entering the wall through its outer surface (ground at outdoor air temperature)."""
    env4 = f_sky * (t_sky + 273.15) ** 4 + (1.0 - f_sky) * (t_out + 273.15) ** 4
    return convective_coeff(wind_ms) * (t_out - t_s) + emissivity * STEFAN_BOLTZMANN * (env4 - (t_s + 273.15) ** 4)


def inner_conductance(u: float) -> float:
    """Outer surface to indoor air, W/m2K: 1 / (1/U - R_se)."""
    return 1.0 / (1.0 / u - R_SE)


def forward_surface_temperature(u: float, t_in: float, t_out: float, t_sky: float, wind_ms: float,
                                f_sky: float, emissivity: float = SCAN_EMISSIVITY) -> float:
    """Solve the outer-surface energy balance for T_s (bisection; the residual falls monotonically in T_s)."""
    k = inner_conductance(u)
    lo = min(t_in, t_out, t_sky) - 5.0
    hi = max(t_in, t_out, t_sky) + 5.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        resid = outer_surface_heat_flux(mid, t_out, t_sky, wind_ms, f_sky, emissivity) - k * (mid - t_in)
        if resid > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def scan_warnings(t_in: float, t_out: float, wind_ms: float, orientation: str,
                  hours_after_sunset: Optional[float], wet: bool, contrast_k: float,
                  camera_noise: float = CAMERA_NOISE_K) -> List[Dict[str, str]]:
    """Flight-condition warnings (never block the result)."""
    w: List[Dict[str, str]] = []
    if abs(t_in - t_out) < MIN_SCAN_DELTA_T:
        w.append({"code": "small_delta_t",
                  "message": f"|T_in - T_out| = {abs(t_in - t_out):.1f} K is below {MIN_SCAN_DELTA_T:.0f} K (ASTM C1060 / ISO 6781): U estimate is less certain"})
    if wind_ms > MAX_SCAN_WIND:
        w.append({"code": "high_wind", "message": f"Wind {wind_ms:.1f} m/s is above {MAX_SCAN_WIND:.0f} m/s: convection masks the defect"})
    if (orientation in SUN_LOADED_ORIENTATIONS and hours_after_sunset is not None
            and hours_after_sunset < MIN_HOURS_AFTER_SUNSET):
        w.append({"code": "too_soon_after_sunset",
                  "message": f"Only {hours_after_sunset:.1f} h after sunset on a {orientation.lower()} surface: stored solar heat is still leaving"})
    if wet:
        w.append({"code": "wet_surface", "message": "Rain or condensation: a wet surface cools by evaporation and its emissivity changes"})
    if abs(contrast_k) < DETECTION_FACTOR * camera_noise:
        w.append({"code": "undetectable",
                  "message": f"Defect-to-sound contrast {abs(contrast_k):.2f} K is below {DETECTION_FACTOR:.0f} x camera noise ({DETECTION_FACTOR * camera_noise:.1f} K)"})
    return w


def scan_confidence(warnings: List[Dict[str, str]]) -> str:
    codes = {x["code"] for x in warnings}
    if codes & {"undetectable", "wet_surface", "high_wind", "too_soon_after_sunset", "weak_heat_flow"}:
        return "low"
    if "small_delta_t" in codes:
        return "medium"
    return "high"


def estimate_u_from_scan(
    u_specified: float, t_defect: float, t_sound: float, t_in: float, t_out: float, t_sky: float,
    wind_ms: float, orientation: str, hours_after_sunset: Optional[float] = None, wet: bool = False,
    camera_noise: float = CAMERA_NOISE_K, emissivity: float = SCAN_EMISSIVITY,
) -> Dict[str, Any]:
    """
    Inverse method: heat flux through each patch from its surface temperature.
      u_ratio           flux-ratio method, U_spec x q_defect / q_sound (textbook)
      u_ratio_corrected conductance-ratio method (used): K = q / (T_s - T_in) for each
                        patch, K_defect = K_spec x K_d / K_s with K_spec = 1/(1/U_spec - R_se),
                        U_defect = 1 / (1/K_defect + R_se). Unlike the flux ratio it is not
                        biased by the night-time outer film resistance (~0.1 m2K/W vs 0.04).
      u_absolute        q_defect / (T_out - T_in), cross-check only
    u_estimate is u_ratio_corrected when available, else u_ratio.
    """
    f_sky = sky_view_factor(orientation)

    def flux(ts: float) -> float:
        return outer_surface_heat_flux(ts, t_out, t_sky, wind_ms, f_sky, emissivity)

    def ratio(td: float, ts_: float) -> Optional[float]:
        qs = flux(ts_)
        return None if abs(qs) < 1e-6 else u_specified * flux(td) / qs

    def corrected(td: float, ts_: float) -> Optional[float]:
        if abs(td - t_in) < 0.05 or abs(ts_ - t_in) < 0.05:
            return None
        k_d, k_s = flux(td) / (td - t_in), flux(ts_) / (ts_ - t_in)
        if k_s <= 0 or k_d <= 0:
            return None
        k_def = inner_conductance(u_specified) * k_d / k_s
        return 1.0 / (1.0 / k_def + R_SE)

    q_d, q_s = flux(t_defect), flux(t_sound)
    u_ratio = ratio(t_defect, t_sound)
    u_corr = corrected(t_defect, t_sound)
    u_est = u_corr if u_corr is not None else u_ratio
    est_fn = corrected if u_corr is not None else ratio
    u_abs = q_d / (t_out - t_in) if abs(t_out - t_in) > 0.5 else None
    # 1-sigma of the used estimate from camera noise on both readings
    sigma = None
    if u_est is not None:
        parts = []
        for dd, ds in ((camera_noise, 0.0), (0.0, camera_noise)):
            r = est_fn(t_defect + dd, t_sound + ds)
            if r is not None:
                parts.append(r - u_est)
        sigma = math.sqrt(sum(x * x for x in parts)) if parts else None
    contrast = t_defect - t_sound
    warnings = scan_warnings(t_in, t_out, wind_ms, orientation, hours_after_sunset, wet, contrast, camera_noise)
    rel_sigma = None if (u_est is None or sigma is None or u_est <= 0) else sigma / u_est
    if rel_sigma is None or rel_sigma > MAX_U_REL_SIGMA:
        pct = "undefined" if rel_sigma is None else f"+/-{rel_sigma:.0%}"
        warnings.append({"code": "weak_heat_flow",
                         "message": f"U estimate {pct} from camera noise alone: too little heat flows through the sound wall at these conditions (average more pixels or frames, or scan on a cooler night)"})
    return {
        "u_estimate": u_est,
        "u_estimate_sigma": sigma,
        "u_ratio": u_ratio,
        "u_ratio_corrected": u_corr,
        "u_absolute": u_abs,
        "q_defect": q_d,
        "q_sound": q_s,
        "contrast_k": contrast,
        "spot": "cold" if contrast < 0 else "warm",
        "heat_flow": "inward" if q_s > 0 else "outward",
        "warnings": warnings,
        "confidence": scan_confidence(warnings),
    }


# ==============================================================================
# CATALOG (38 products parsed from retrofits.ts)
# ==============================================================================

_PRICE_RE = re.compile(r"₹\s*([\d,]+(?:\.\d+)?)\s*/\s*(.+)")


def _parse_price(text: str):
    """'₹480 / cartridge (600ml)' -> (480.0, 'cartridge')."""
    m = _PRICE_RE.search(text)
    if not m:
        raise ValueError(f"Cannot parse catalog price: {text!r}")
    value = float(m.group(1).replace(",", ""))
    unit_raw = m.group(2).lower()
    if "m²" in unit_raw or "m2" in unit_raw:
        unit = "m2"
    elif "door" in unit_raw:
        unit = "door_set"
    elif any(w in unit_raw for w in ("cartridge", "sausage", "tube")):
        unit = "cartridge"
    elif "meter" in unit_raw or "metre" in unit_raw:
        unit = "m"
    else:
        raise ValueError(f"Unknown catalog price unit: {text!r}")
    return value, unit


def units_per_m2(unit: str, defect_class: str) -> float:
    """How many catalog units one m2 of defect area needs."""
    linear = LINEAR_M_PER_M2_BY_CLASS.get(defect_class, JOINT_M_PER_M2)
    if unit == "m2":
        return 1.0
    if unit == "m":
        return linear
    if unit == "cartridge":
        return linear / JOINT_M_PER_CARTRIDGE
    if unit == "door_set":
        return 1.0 / M2_PER_DOOR_SET
    raise ValueError(f"Unknown unit {unit!r}")


@dataclass
class Product:
    id: str
    name: str
    brand: str
    category: str                 # product family, e.g. 'Sealants & Gaskets'
    defect_class: str             # applicableAnomalyCategory
    material_cost_text: str
    labour_cost_text: str
    cost_per_m2: float            # material + labour, Rs per m2 of defect (before overhead)
    achievable_u_reduction: float  # averageUValueDelta
    expected_life_years: int
    solar_improvement: float = 0.0  # shgcImprovement: dSHGC (glass) or d_alpha (cool roof)


def product_cost_per_m2(material_text: str, labour_text: str, defect_class: str) -> float:
    mat, mat_unit = _parse_price(material_text)
    lab, lab_unit = _parse_price(labour_text)
    return mat * units_per_m2(mat_unit, defect_class) + lab * units_per_m2(lab_unit, defect_class)


# ==============================================================================
# TypeScript literal parsing (so Python never re-types dashboard data)
# ==============================================================================

def _strip_ts_comments(src: str) -> str:
    """Remove // and /* */ comments outside string literals."""
    out = []
    i, n = 0, len(src)
    quote = None
    while i < n:
        c = src[i]
        if quote:
            out.append(c)
            if c == "\\" and i + 1 < n:
                out.append(src[i + 1])
                i += 2
                continue
            if c == quote:
                quote = None
            i += 1
            continue
        if c in ("'", '"', "`"):
            quote = c
            out.append(c)
            i += 1
            continue
        if src.startswith("//", i):
            j = src.find("\n", i)
            i = n if j == -1 else j
            continue
        if src.startswith("/*", i):
            j = src.find("*/", i + 2)
            i = n if j == -1 else j + 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def _extract_literal(src: str, export_name: str, opener: str) -> str:
    """Return the balanced [...] or {...} literal assigned to `export_name`."""
    m = re.search(rf"export\s+const\s+{export_name}\b[^=]*=\s*", src)
    if not m:
        raise ValueError(f"{export_name} not found")
    start = src.index(opener, m.end())
    closer = "]" if opener == "[" else "}"
    depth, quote = 0, None
    for i in range(start, len(src)):
        c = src[i]
        if quote:
            if c == "\\":
                continue
            if c == quote and src[i - 1] != "\\":
                quote = None
            continue
        if c in ('"', "'", "`"):
            quote = c
        elif c == opener:
            depth += 1
        elif c == closer:
            depth -= 1
            if depth == 0:
                return src[start : i + 1]
    raise ValueError(f"Unbalanced literal for {export_name}")


def _ts_literal_to_python(literal: str) -> Any:
    """Convert a plain TS object/array literal (no expressions) to Python."""
    out: List[str] = []
    i, n = 0, len(literal)
    while i < n:
        c = literal[i]
        if c in ('"', "'"):
            # copy a string literal, re-emitting it as a JSON string
            j, buf = i + 1, []
            while literal[j] != c:
                if literal[j] == "\\":
                    buf.append(literal[j + 1])
                    j += 2
                    continue
                buf.append(literal[j])
                j += 1
            out.append(json.dumps("".join(buf), ensure_ascii=False))
            i = j + 1
            continue
        m = re.match(r"[A-Za-z_][A-Za-z0-9_]*", literal[i:])
        if m and not literal[i - 1 : i].isdigit():
            word = m.group(0)
            k = i + len(word)
            while k < n and literal[k] in " \t\r\n":
                k += 1
            if k < n and literal[k] == ":":
                out.append(json.dumps(word))  # object key
            elif word in ("true", "false", "null"):
                out.append(word)
            else:
                raise ValueError(f"Unsupported expression in TS literal: {word!r}")
            i += len(word)
            continue
        if c == ",":
            k = i + 1
            while k < n and literal[k] in " \t\r\n":
                k += 1
            if k < n and literal[k] in "}]":
                i += 1  # drop trailing comma
                continue
        out.append(c)
        i += 1
    return json.loads("".join(out))


def parse_ts_export(path: str, export_name: str, opener: str = "[") -> Any:
    with open(path, encoding="utf-8") as f:
        src = _strip_ts_comments(f.read())
    return _ts_literal_to_python(_extract_literal(src, export_name, opener))


def load_catalog(path: str = RETROFITS_TS) -> List[Product]:
    """The 38-product catalog from the dashboard's retrofits.ts."""
    products = []
    for p in parse_ts_export(path, "RETROFIT_DATABASE"):
        cls = p["applicableAnomalyCategory"]
        products.append(
            Product(
                id=p["id"],
                name=p["name"],
                brand=p["brand"],
                category=p["category"],
                defect_class=cls,
                material_cost_text=p["materialCostPerUnit"],
                labour_cost_text=p["laborCostPerUnit"],
                cost_per_m2=product_cost_per_m2(p["materialCostPerUnit"], p["laborCostPerUnit"], cls),
                achievable_u_reduction=float(p["averageUValueDelta"]),
                expected_life_years=int(p["expectedLifeYears"]),
                solar_improvement=float(p.get("shgcImprovement", 0.0)),
            )
        )
    return products


def load_building_defaults(path: str = ENGINE_TS) -> Dict[str, Any]:
    """DEFAULT_BUILDING_PARAMS from engine.ts (cooling hours, COP, tariff, ...)."""
    return parse_ts_export(path, "DEFAULT_BUILDING_PARAMS", opener="{")


def load_hotspots(path: str = ANOMALIES_TS) -> List[Dict[str, Any]]:
    """The 8 dashboard hotspots (inputs only) from anomalies.ts."""
    return parse_ts_export(path, "ANOMALY_INPUTS")


# ==============================================================================
# RETROFIT DECISION (Part C)
# ==============================================================================

@dataclass
class Defect:
    """C1 inputs for one defect."""
    defect_type: str
    area_m2: float
    u_specified: float
    u_measured: float
    delta_t: float
    cooling_hours: float
    cop: float
    tariff: float
    orientation: str = ""
    floor: Any = None
    id: str = ""
    humidity_delta: float = DEFAULT_HUMIDITY_DELTA  # g/kg, mean excess outdoor over indoor in cooled hours
    solar_irradiance: Optional[float] = None         # kWh/m2 on the surface in cooled hours (None: fallback)

    def validate(self) -> None:
        if self.defect_type not in DEFECT_CLASSES:
            raise ValueError(
                f"Unknown defect type {self.defect_type!r}. Valid types: {', '.join(DEFECT_CLASSES)}"
            )


@dataclass
class DefectQuantification:
    """C2: the leak itself, before any product."""
    delta_u: float
    heat_gain_kw: float            # sensible + latent
    annual_kwh_waste: float
    annual_inr_waste: float
    co2_waste_t: float
    severity: str
    sensible_kw: float = 0.0
    latent_kw: float = 0.0


@dataclass
class ProductEvaluation:
    """C3: one candidate product applied to one defect."""
    product_id: str
    product_name: str
    brand: str
    category: str
    cost_per_m2: float
    u_post: float
    q_saved_kw: float              # conduction (sensible), average over cooling hours
    latent_saved_kw: float         # humidity load of leaks, average over cooling hours
    solar_heat_saved_kwh: float    # thermal kWh/yr of sun kept out
    kwh_saved: float
    inr_saved: float
    capex: float
    access_overhead: float
    payback_months: float
    npv_5: float
    npv_life: float
    life_years: int
    co2_saved_t: float
    economic: bool = field(default=False)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        if math.isinf(d["payback_months"]):
            d["payback_months"] = None
        return d


@dataclass
class RetrofitDecision:
    """C4 + C5 for one defect."""
    defect: Defect
    quantification: DefectQuantification
    chosen: ProductEvaluation
    ranked: List[ProductEvaluation]   # all candidates, best first
    not_economic: bool
    priority: str


def quantify_defect(d: Defect) -> DefectQuantification:
    """C2 (Step 1): Q, kWh, Rs, CO2 of the leak and its severity."""
    d.validate()
    du = d.u_measured - d.u_specified
    sensible = heat_gain_kw(du, d.area_m2, d.delta_t)
    latent = latent_heat_gain_kw(du, d.area_m2, d.humidity_delta) if d.defect_type in LATENT_CLASSES else 0.0
    q = sensible + latent
    kwh = annual_kwh(q, d.cooling_hours, d.cop)
    return DefectQuantification(
        sensible_kw=sensible,
        latent_kw=latent,
        delta_u=du,
        heat_gain_kw=q,
        annual_kwh_waste=kwh,
        annual_inr_waste=annual_inr(kwh, d.tariff),
        co2_waste_t=co2_tonnes(kwh),
        severity=severity_from_heat_gain(q),
    )


def evaluate_product(
    d: Defect,
    p: Product,
    access_overhead: float = ACCESS_OVERHEAD,
    escalation: float = TARIFF_ESCALATION,
    discount: float = DISCOUNT_RATE,
) -> ProductEvaluation:
    """C3 for a single product."""
    u_post = max(POST_U_FLOOR_FRACTION * d.u_specified, d.u_measured - p.achievable_u_reduction)
    du_saved = max(0.0, d.u_measured - u_post)
    q_saved = heat_gain_kw(du_saved, d.area_m2, d.delta_t)
    latent_saved = (
        latent_heat_gain_kw(du_saved, d.area_m2, d.humidity_delta) if d.defect_type in LATENT_CLASSES else 0.0
    )
    irradiance = (
        d.solar_irradiance if d.solar_irradiance is not None
        else fallback_solar_irradiance(d.orientation, d.cooling_hours)
    )
    solar_saved = solar_heat_saved_kwh(
        SOLAR_MODE_BY_CLASS.get(d.defect_type), p.solar_improvement, d.area_m2, irradiance, u_post,
    )
    kwh_saved = annual_kwh(q_saved + latent_saved, d.cooling_hours, d.cop) + solar_saved / d.cop
    inr_saved = annual_inr(kwh_saved, d.tariff)
    overhead = access_overhead_for(d.orientation, access_overhead)
    capex = p.cost_per_m2 * d.area_m2 * (1 + overhead)
    npv_life = npv(capex, inr_saved, p.expected_life_years, escalation, discount)
    return ProductEvaluation(
        product_id=p.id,
        product_name=p.name,
        brand=p.brand,
        category=p.category,
        cost_per_m2=p.cost_per_m2,
        u_post=u_post,
        q_saved_kw=q_saved,
        latent_saved_kw=latent_saved,
        solar_heat_saved_kwh=solar_saved,
        kwh_saved=kwh_saved,
        inr_saved=inr_saved,
        capex=capex,
        access_overhead=overhead,
        payback_months=payback_months(capex, inr_saved),
        npv_5=npv(capex, inr_saved, NPV_SHORT_YEARS, escalation, discount),
        npv_life=npv_life,
        life_years=p.expected_life_years,
        co2_saved_t=co2_tonnes(kwh_saved),
        economic=npv_life > 0,
    )


def evaluate_products(
    d: Defect,
    catalog: List[Product],
    access_overhead: float = ACCESS_OVERHEAD,
    escalation: float = TARIFF_ESCALATION,
    discount: float = DISCOUNT_RATE,
) -> List[ProductEvaluation]:
    """C3 (Step 2): every product in the defect's category, ranked best first."""
    d.validate()
    candidates = [p for p in catalog if p.defect_class == d.defect_type]
    if not candidates:
        raise ValueError(f"No catalog products for defect type {d.defect_type!r}")
    evals = [evaluate_product(d, p, access_overhead, escalation, discount) for p in candidates]
    # Shortest payback first; tie-break higher lifetime NPV.
    evals.sort(key=lambda e: (e.payback_months, -e.npv_life))
    return evals


def choose_product(
    d: Defect,
    catalog: List[Product],
    access_overhead: float = ACCESS_OVERHEAD,
    escalation: float = TARIFF_ESCALATION,
    discount: float = DISCOUNT_RATE,
) -> RetrofitDecision:
    """
    C4 (Step 3) + C5 (Step 4):
      - recommend the shortest-payback product whose lifetime NPV > 0
      - if none is economic, return the shortest-payback one and flag not_economic
      - priority from the chosen product's payback
    """
    quant = quantify_defect(d)
    ranked = evaluate_products(d, catalog, access_overhead, escalation, discount)
    economic = [e for e in ranked if e.economic]
    chosen = economic[0] if economic else ranked[0]
    return RetrofitDecision(
        defect=d,
        quantification=quant,
        chosen=chosen,
        ranked=ranked,
        not_economic=not economic,
        priority=priority_from_payback(chosen.payback_months),
    )


def decision_to_dict(dec: RetrofitDecision) -> Dict[str, Any]:
    q = dec.quantification
    c = dec.chosen
    return {
        "id": dec.defect.id,
        "defect_type": dec.defect.defect_type,
        "area_m2": dec.defect.area_m2,
        "delta_u": q.delta_u,
        "heat_gain_kw": q.heat_gain_kw,
        "sensible_kw": q.sensible_kw,
        "latent_kw": q.latent_kw,
        "annual_kwh_waste": q.annual_kwh_waste,
        "annual_inr_waste": q.annual_inr_waste,
        "co2_waste_t": q.co2_waste_t,
        "severity": q.severity,
        "priority": dec.priority,
        "not_economic": dec.not_economic,
        "chosen": c.to_dict(),
        "alternatives": [e.to_dict() for e in dec.ranked],
    }


# ==============================================================================
# BUILDING PLAN (C6)
# ==============================================================================

def building_plan(
    decisions: List[RetrofitDecision],
    budget: Optional[float] = None,
    escalation: float = TARIFF_ESCALATION,
    discount: float = DISCOUNT_RATE,
) -> Dict[str, Any]:
    """
    C6 (Step 5): rank defects by their chosen product's payback (tie-break:
    higher Rs saved), build the plan table with cumulative capex / savings,
    and report totals. With a budget, defects are funded strictly in ranked
    order until the next one no longer fits; that one and all later ones are out.

    The recommended package is the funded defects whose payback is at most
    PACKAGE_MAX_MONTHS; its totals are the headline numbers ("totals"). The
    totals for every funded defect are in "all_totals".
    """
    order = sorted(decisions, key=lambda d: (d.chosen.payback_months, -d.chosen.inr_saved))
    rows, cum_capex, cum_savings = [], 0.0, 0.0
    budget_exhausted = False
    for rank, dec in enumerate(order, start=1):
        c = dec.chosen
        in_plan = True
        if budget is not None:
            if budget_exhausted or cum_capex + c.capex > budget:
                in_plan = False
                budget_exhausted = True
        if in_plan:
            cum_capex += c.capex
            cum_savings += c.inr_saved
        pb_low, pb_high = payback_band(c.capex, c.inr_saved)
        rows.append(
            {
                "rank": rank,
                "id": dec.defect.id,
                "defect_type": dec.defect.defect_type,
                "product": c.product_name,
                "brand": c.brand,
                "capex": c.capex,
                "inr_saved": c.inr_saved,
                "kwh_saved": c.kwh_saved,
                "co2_saved_t": c.co2_saved_t,
                "payback_months": None if math.isinf(c.payback_months) else c.payback_months,
                "payback_low": None if math.isinf(pb_low) else pb_low,
                "payback_high": None if math.isinf(pb_high) else pb_high,
                "priority": dec.priority,
                "priority_range": sorted({priority_from_payback(pb_low), priority_from_payback(pb_high)}),
                "severity": dec.quantification.severity,
                "not_economic": dec.not_economic,
                "in_plan": in_plan,
                "in_package": in_plan and c.payback_months <= PACKAGE_MAX_MONTHS,
                "cumulative_capex": cum_capex if in_plan else None,
                "cumulative_savings": cum_savings if in_plan else None,
            }
        )

    def _totals(sel: List[Dict[str, Any]]) -> Dict[str, Any]:
        capex = sum(r["capex"] for r in sel)
        savings = sum(r["inr_saved"] for r in sel)
        low, high = payback_band(capex, savings)
        return {
            "capex": capex,
            "annual_savings": savings,
            "annual_kwh_saved": sum(r["kwh_saved"] for r in sel),
            "payback_months": (capex / savings * 12.0) if savings > 0 else None,
            "payback_low": None if math.isinf(low) else low,
            "payback_high": None if math.isinf(high) else high,
            "npv_5": npv(capex, savings, NPV_SHORT_YEARS, escalation, discount),
            "co2_t": sum(r["co2_saved_t"] for r in sel),
            "defects": len(sel),
        }

    funded = [r for r in rows if r["in_plan"]]
    package = [r for r in rows if r["in_package"]]
    totals = {**_totals(package), "defects_in_plan": len(funded), "defects_out_of_plan": len(rows) - len(funded)}
    return {
        "budget": budget,
        "package_max_months": PACKAGE_MAX_MONTHS,
        "rows": rows,
        "totals": totals,              # recommended package (headline)
        "all_totals": _totals(funded),  # every funded defect
    }


# ==============================================================================
# ASSUMPTIONS (every number the engine relies on, with its source)
# Mirrored in README.md and baked into ai_predictions.json for the dashboard.
# ==============================================================================

ASSUMPTIONS: List[Dict[str, str]] = [
    {"item": "Weather", "value": "Mumbai Santacruz (WMO 430030) TMYx 2011-2025",
     "source": "climate.onebuilding.org, from NOAA NCEI ISD + ECMWF ERA5; cross-checked against ISHRAE 2014 Mumbai (not redistributed)"},
    {"item": "Schedules", "value": "Office Mon-Fri 09:00-19:00 (2,600 h); 24x7 (8,760 h)", "source": "Typical Indian office hours; hospitals, hotels and data centres run continuously"},
    {"item": "Indoor condition", "value": "Setpoint 22-26 C (default 24), 50% RH", "source": "ECBC 2017 / ASHRAE 55 comfort range"},
    {"item": "Conduction", "value": "Q = dU x A x degree-hours / hours", "source": "Steady-state conduction; degree-hours from the weather file"},
    {"item": "Sol-air temperature", "value": "T_o + 0.7 x I / 17 (- 3.9 K on roofs)", "source": "ASHRAE Fundamentals Ch. 18 (alpha/h_o for medium-colour surfaces, horizontal long-wave correction)"},
    {"item": "Glass and air leaks", "value": "Outdoor air degree-hours", "source": "Glass solar gain is counted separately through SHGC"},
    {"item": "Latent load of leaks", "value": "dU x A x (3.01/1.23) x dW", "source": "ASHRAE Fundamentals air-load factors (1.23 W per L/s.K sensible, 3.01 W per L/s.(g/kg) latent)"},
    {"item": "Excess humidity", "value": "Mean max(0, W_out - W_in) over cooled hours", "source": "Weather file; W_in at setpoint and 50% RH"},
    {"item": "Solar on surfaces", "value": "Isotropic sky, ground reflectance 0.2", "source": "Weather file (DNI, DHI, GHI), standard transposition"},
    {"item": "Glass film saving", "value": "A x I x dSHGC", "source": "dSHGC = product shgcImprovement (manufacturer data, retrofits.ts)"},
    {"item": "Cool roof saving", "value": "A x I x d_alpha x U / 17", "source": "Sol-air change; d_alpha = product shgcImprovement (SRI-rated coatings)"},
    {"item": "Post-retrofit U", "value": "max(0.9 x U_spec, U_meas - product U reduction)", "source": "Product averageUValueDelta (retrofits.ts); cannot beat 90% of design U"},
    {"item": "System COP", "value": "2.8 (editable)", "source": "Chiller + chilled-water pumps + cooling tower + AHU fans; Indian commercial plants run about 0.9-1.3 kW/TR (ISHRAE / BEE audit benchmarks)"},
    {"item": "Electricity tariff", "value": "Rs 14.53/kWh: MSEDCL HT II Commercial, energy 13.72 + wheeling 0.81 (editable; AEML Mumbai HT II Rs 6.54 selectable)", "source": "MERC Order Case No. 75 of 2025 (25 Mar 2026), FY 2026-27; AEML: MERC Case No. 211 of 2024, Table 6-53"},
    {"item": "Fuel adjustment and duty", "value": "Not added (conservative)", "source": "MSEDCL FAC filing March 2025: FAC leviable nil (FAC fund in surplus); electricity duty set by the state, excluded"},
    {"item": "Pilot building", "value": "IT-park office tower, Airoli-Ghansoli corridor, Navi Mumbai (MSEDCL area)", "source": "Pilot simulation; Mumbai TMYx weather (Santacruz, ~20 km)"},
    {"item": "Tariff escalation", "value": "5% per year", "source": "D0-2"},
    {"item": "Discount rate", "value": "8% per year", "source": "D0-3"},
    {"item": "Grid emission factor", "value": "0.72 kg CO2/kWh", "source": "CEA CO2 Baseline Database"},
    {"item": "Access overhead", "value": "25% facade, 5% roof and ground-level entrance", "source": "Contractor practice: facade work needs rope access or scaffold; roof and ground do not"},
    {"item": "Catalog unit conversions", "value": "2.3 m joint/m2, 12 m per cartridge, 4 m2 per door set, 3.3 m slab edge/m2", "source": "Typical facade geometry (see constants)"},
    {"item": "Recommended package", "value": "Fixes with payback <= 36 months", "source": "Energy-audit practice: recommend measures that pay back"},
    {"item": "Uncertainty band", "value": "Savings +/- 20%", "source": "Weather-year variation (TMYx vs ISHRAE agree within ~10-20%), drone U-value error, real operating hours"},
    {"item": "Drone scan energy balance", "value": "h_c (T_out - T_s) + eps sigma (F_sky T_sky^4 + F_gnd T_out^4 - T_s^4) = K (T_s - T_in), K = 1/(1/U - 0.04)", "source": "Steady-state outer-surface balance; R_se 0.04 m2K/W (ISO 6946); ground at outdoor air temperature"},
    {"item": "Convection at scan", "value": "h_c = 4 + 4 v (EPW 10 m wind)", "source": "ISO 6946 Annex"},
    {"item": "Surface emissivity", "value": "0.90", "source": "Typical building materials (ISO 6781 / ASTM C1060 practice)"},
    {"item": "Sky temperature", "value": "(IR_horizontal / sigma)^0.25; fallback 0.0552 T_out^1.5", "source": "EPW horizontal infrared; Swinbank (1963)"},
    {"item": "View factors", "value": "Walls 0.5 sky / 0.5 ground; roofs 1.0 sky", "source": "Vertical / horizontal surface geometry"},
    {"item": "Camera noise", "value": "N(0, 0.3 K); detectable if contrast >= 3 x 0.3 K", "source": "Radiometric drone camera (typical NETD and calibration drift)"},
    {"item": "U from scan", "value": "Conductance-ratio method: K = q/(T_s - T_in) per patch, K_def = K_spec x K_d/K_s, U = 1/(1/K_def + 0.04); also flux ratio U_spec x q_d/q_s and absolute q/(T_out - T_in) as cross-checks", "source": "Sound-wall ratio method (comparative thermography); conductance form removes the night-film bias of the flux ratio"},
    {"item": "Scan warnings", "value": "|T_in - T_out| < 10 K, wind > 4 m/s, < 3 h after sunset (W/S/roof), rain >= 0.5 mm in 3 h or condensation, contrast < 0.9 K, U uncertainty from camera noise > 20% (weak heat flow)", "source": "ASTM C1060 / ISO 6781 guidance; camera-noise propagation; warnings do not block results"},
    {"item": "Scan conditions (synthetic)", "value": "Real Mumbai night hours 22:00-05:00 from the TMYx file", "source": "build_weather_summary.py -> weather_mumbai_night.json"},
    {"item": "Other cities", "value": "Humidity and solar scaled from Mumbai", "source": "APPROXIMATE until each city's TMYx is summarised"},
]


# ==============================================================================
# DASHBOARD HOTSPOTS -> Defects
# ==============================================================================

def hotspot_to_defect(h: Dict[str, Any], building: Dict[str, Any]) -> Defect:
    """Build a Defect from an anomalies.ts entry and engine.ts building params (climate from the weather file)."""
    orientation = h.get("facadeOrientation", "")
    clim = defect_climate(
        h["category"], orientation,
        schedule=building.get("schedule", DEFAULT_SCHEDULE),
        setpoint=float(building.get("tInside", DEFAULT_SETPOINT)),
        humidity_scale=float(building.get("humidityScale", 1.0)),
        solar_scale=float(building.get("solarScale", 1.0)),
    )
    return Defect(
        id=h["id"],
        defect_type=h["category"],
        area_m2=float(h["areaM2"]),
        u_specified=float(h["specifiedU"]),
        u_measured=float(h["degradedU"]),
        delta_t=clim.delta_t,
        cooling_hours=clim.cooling_hours,
        cop=float(building["chillerCop"]),
        tariff=float(building["electricityTariff"]),
        orientation=orientation,
        floor=h.get("floorLevel"),
        humidity_delta=clim.humidity_delta,
        solar_irradiance=clim.solar_irradiance,
    )


def dashboard_decisions() -> List[RetrofitDecision]:
    building = load_building_defaults()
    catalog = load_catalog()
    overhead = float(building.get("accessOverhead", ACCESS_OVERHEAD))
    esc = float(building.get("tariffEscalationRate", TARIFF_ESCALATION))
    disc = float(building.get("discountRate", DISCOUNT_RATE))
    return [
        choose_product(hotspot_to_defect(h, building), catalog, overhead, esc, disc)
        for h in load_hotspots()
    ]


if __name__ == "__main__":
    catalog = load_catalog()
    print(f"Catalog: {len(catalog)} products")
    for p in catalog:
        print(f"  {p.id:<12} {p.defect_class:<20} Rs {p.cost_per_m2:>8,.0f}/m2  dU {p.achievable_u_reduction:.2f}  life {p.expected_life_years}")
    decisions = dashboard_decisions()
    plan = building_plan(decisions)
    print("\nBuilding plan:")
    for r in plan["rows"]:
        pb = "inf" if r["payback_months"] is None else f"{r['payback_months']:.1f}"
        print(f"  #{r['rank']} {r['id']} {r['defect_type']:<20} {r['product'][:40]:<40} capex {r['capex']:>10,.0f}  Rs/yr {r['inr_saved']:>9,.0f}  {pb:>6} mo  {r['priority']}  {r['severity']}")
    for name, t in (("Recommended package", plan["totals"]), ("All defects", plan["all_totals"])):
        print(f"\n{name} ({t['defects']} defects): capex {t['capex']:,.0f}  savings {t['annual_savings']:,.0f}/yr  "
              f"payback {t['payback_months']:.1f} mo ({t['payback_low']:.1f}-{t['payback_high']:.1f})  NPV5 {t['npv_5']:,.0f}  CO2 {t['co2_t']:.1f} t/yr")
