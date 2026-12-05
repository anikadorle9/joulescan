"""
joulescan_physics.py
====================
Single source of truth for JouleScan physics, finance and retrofit decisions.

Everything numeric that a user sees (heat gain, kWh, Rs, payback, NPV, CO2, the
chosen product, priority and severity) is computed here with explicit rules.
Loads counted: conduction through the defect (dU x A x dT), the latent
(humidity) load of air leaks, and the solar gain a film or cool-roof coating
keeps out.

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

ACCESS_OVERHEAD = 0.25          # D0-1: access / installation overhead on material + labour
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
# Solar gain (glazing film / glass and cool-roof coatings)
# ------------------------------------------------------------------------------
# Approximate annual solar radiation incident on each surface, kWh/m2/yr, for
# Mumbai (19 N; global horizontal ~1,950 kWh/m2/yr). Other climates scale
# this with solar_scale. Values to calibrate with city TMY data.
SOLAR_IRRADIANCE_KWH_M2_YR = {
    "North": 450.0,
    "East": 950.0,
    "South": 1050.0,
    "West": 950.0,
    "Roof": 1950.0,      # horizontal
    "Entrance": 850.0,   # facade average
}
SOLAR_IRRADIANCE_DEFAULT = 850.0   # unknown orientation: facade average
# Sun-hours in a year. Solar gain only costs money while the building is
# cooled, so the share of a year's sun that counts is
# min(1, cooling_hours / DAYLIGHT_HOURS) (cooling hours assumed to fall in
# daylight first, true for offices).
DAYLIGHT_HOURS = 4380.0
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
# Outdoor minus indoor humidity ratio, g/kg, averaged over cooling hours.
# Mumbai default: outdoor ~17.5 g/kg vs ~9.5 g/kg at 24 C / 50% RH.
DEFAULT_HUMIDITY_DELTA = 8.0

# City climate presets: (humidity delta g/kg, solar scale vs Mumbai)
CLIMATES = {
    "Mumbai": (8.0, 1.00),
    "Chennai": (8.5, 1.05),
    "Kolkata": (8.0, 0.95),
    "Delhi NCR": (5.0, 0.97),
    "Ahmedabad": (4.5, 1.05),
    "Pune": (4.5, 1.00),
    "Hyderabad": (4.0, 1.05),
    "Bengaluru": (3.0, 1.00),
}

# ------------------------------------------------------------------------------
# Repository paths
# ------------------------------------------------------------------------------
REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DASHBOARD_SRC = os.path.join(REPO_DIR, "joulescan-dashboard", "src")
ANOMALIES_TS = os.path.join(DASHBOARD_SRC, "data", "anomalies.ts")
RETROFITS_TS = os.path.join(DASHBOARD_SRC, "data", "retrofits.ts")
ENGINE_TS = os.path.join(DASHBOARD_SRC, "utils", "engine.ts")


# ==============================================================================
# CORE PHYSICS (Part A2)
# ==============================================================================

def heat_gain_kw(delta_u: float, area_m2: float, delta_t: float) -> float:
    """Q = dU x Area x dT / 1000  (kW of extra heat)."""
    return delta_u * area_m2 * delta_t / 1000.0


def latent_heat_gain_kw(delta_u: float, area_m2: float, humidity_delta: float) -> float:
    """Latent load of the air a leak lets in: dU x A x (3.01/1.23) x dW / 1000 (kW)."""
    return delta_u * area_m2 * (AIR_LATENT_FACTOR / AIR_SENSIBLE_FACTOR) * max(0.0, humidity_delta) / 1000.0


def solar_irradiance(orientation: str, solar_scale: float = 1.0) -> float:
    """Annual irradiance on the surface, kWh/m2/yr."""
    return SOLAR_IRRADIANCE_KWH_M2_YR.get(orientation, SOLAR_IRRADIANCE_DEFAULT) * solar_scale


def solar_fraction(cooling_hours: float) -> float:
    """Share of the year's sun that falls in cooled hours."""
    return min(1.0, cooling_hours / DAYLIGHT_HOURS)


def solar_heat_saved_kwh(
    mode: Optional[str], improvement: float, area_m2: float, irradiance: float,
    cooling_hours: float, u_roof: float,
) -> float:
    """
    Annual heat (kWh thermal) a solar-control product keeps out.
      glass:      A x I x f x dSHGC
      cool roof:  A x I x f x d_alpha x U / h_o
    """
    if mode is None or improvement <= 0:
        return 0.0
    base = area_m2 * irradiance * solar_fraction(cooling_hours) * improvement
    if mode == "shgc":
        return base
    if mode == "absorptance":
        return base * u_roof / EXTERIOR_FILM_COEFF
    raise ValueError(f"Unknown solar mode {mode!r}")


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
    humidity_delta: float = DEFAULT_HUMIDITY_DELTA  # g/kg, outdoor - indoor
    solar_scale: float = 1.0                         # city irradiance vs Mumbai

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
    solar_saved = solar_heat_saved_kwh(
        SOLAR_MODE_BY_CLASS.get(d.defect_type), p.solar_improvement, d.area_m2,
        solar_irradiance(d.orientation, d.solar_scale), d.cooling_hours, u_post,
    )
    kwh_saved = annual_kwh(q_saved + latent_saved, d.cooling_hours, d.cop) + solar_saved / d.cop
    inr_saved = annual_inr(kwh_saved, d.tariff)
    capex = p.cost_per_m2 * d.area_m2 * (1 + access_overhead)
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
                "priority": dec.priority,
                "severity": dec.quantification.severity,
                "not_economic": dec.not_economic,
                "in_plan": in_plan,
                "cumulative_capex": cum_capex if in_plan else None,
                "cumulative_savings": cum_savings if in_plan else None,
            }
        )

    funded = [r for r in rows if r["in_plan"]]
    total_capex = sum(r["capex"] for r in funded)
    total_savings = sum(r["inr_saved"] for r in funded)
    totals = {
        "capex": total_capex,
        "annual_savings": total_savings,
        "annual_kwh_saved": sum(r["kwh_saved"] for r in funded),
        "payback_months": (total_capex / total_savings * 12.0) if total_savings > 0 else None,
        "npv_5": npv(total_capex, total_savings, NPV_SHORT_YEARS, escalation, discount),
        "co2_t": sum(r["co2_saved_t"] for r in funded),
        "defects_in_plan": len(funded),
        "defects_out_of_plan": len(rows) - len(funded),
    }
    return {"budget": budget, "rows": rows, "totals": totals}


# ==============================================================================
# DASHBOARD HOTSPOTS -> Defects
# ==============================================================================

def hotspot_to_defect(h: Dict[str, Any], building: Dict[str, Any]) -> Defect:
    """Build a Defect from an anomalies.ts entry and engine.ts default building params."""
    return Defect(
        id=h["id"],
        defect_type=h["category"],
        area_m2=float(h["areaM2"]),
        u_specified=float(h["specifiedU"]),
        u_measured=float(h["degradedU"]),
        delta_t=float(building["deltaT"]),
        cooling_hours=float(building["coolingHours"]),
        cop=float(building["chillerCop"]),
        tariff=float(building["electricityTariff"]),
        orientation=h.get("facadeOrientation", ""),
        floor=h.get("floorLevel"),
        humidity_delta=float(building.get("humidityDelta", DEFAULT_HUMIDITY_DELTA)),
        solar_scale=float(building.get("solarScale", 1.0)),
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
    t = plan["totals"]
    print(f"\nTotals: capex {t['capex']:,.0f}  savings {t['annual_savings']:,.0f}/yr  payback {t['payback_months']:.1f} mo  NPV5 {t['npv_5']:,.0f}  CO2 {t['co2_t']:.1f} t/yr")
