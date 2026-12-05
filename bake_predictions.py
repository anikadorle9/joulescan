"""
bake_predictions.py
===================
Writes joulescan-dashboard/public/ai_predictions.json from:
  1. The 8 hotspots parsed from joulescan-dashboard/src/data/anomalies.ts
     (never re-typed here) and the default building parameters from engine.ts.
  2. Rule-based decisions (joulescan_physics.py, Part C) for each hotspot and
     the building retrofit plan (C6). These are the numbers the dashboard shows.
  3. ML surrogate estimates, stored under `ml_estimates`, plus honest model
     metrics (accuracy next to the majority baseline, macro-F1, R2).
  4. A sensitivity grid (dT x tariff x area) for the North window hotspot,
     with surface and ambient temperatures moved consistently with dT.
"""

import datetime as _dt
import json
import math
import os
import re
import sys
import warnings

import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joulescan_physics as jp  # noqa: E402
from joulescan_inference import (  # noqa: E402
    ALL_INPUT_FEATURES,
    REGRESSION_TARGETS,
    JouleScanPredictor,
    train_and_evaluate,
)

OUTPUT_PATH = os.path.join(jp.REPO_DIR, "joulescan-dashboard", "public", "ai_predictions.json")

SETPOINT_RANGE = [22.0, 23.0, 24.0, 25.0, 26.0]                        # 5 values
SCHEDULE_RANGE = list(jp.SCHEDULES)                                    # 2 values
TARIFF_RANGE = [10.0, 11.0, 12.0, 13.0, 13.5, 14.0, 15.0, 16.0]        # 8 values
AREA_RANGE = [50, 100, 180, 250, 350, 500]                             # 6 values


def _num(v, nd=2):
    if v is None or (isinstance(v, float) and (math.isinf(v) or math.isnan(v))):
        return None
    return round(float(v), nd)


def parse_floor(text: str, top_floor: int = 11) -> int:
    """'Floors 7–9' -> 7, 'Ground Floor' -> 0, 'Terrace Slab' -> top floor."""
    t = str(text).lower()
    if "ground" in t:
        return 0
    if "terrace" in t or "roof" in t:
        return top_floor
    m = re.search(r"\d+", t)
    return int(m.group(0)) if m else 0


def ml_row(h, building, delta_t=None, area=None, tariff=None):
    """Feature row for the ML surrogate: the hotspot's drone scan from anomalies.ts plus the climate."""
    sc = h["scan"]
    t_in = float(building["tInside"])
    orient = h["facadeOrientation"]
    clim = jp.defect_climate(
        h["category"], orient, building.get("schedule", jp.DEFAULT_SCHEDULE), t_in,
        float(building.get("humidityScale", 1.0)), float(building.get("solarScale", 1.0)),
    )
    dt = clim.delta_t if delta_t is None else float(delta_t)
    return {
        "Anomaly_Type": h["category"],
        "Orientation": orient,
        "Floor_Level": parse_floor(h["floorLevel"]) if orient != "Entrance" else 0,
        "T_inside_BMS_C": t_in,
        "T_surface_defect_C": float(sc["tSurfaceDefect"]),
        "T_surface_sound_C": float(sc["tSurfaceSound"]),
        "T_outside_scan_C": float(sc["tOutside"]),
        "Wind_scan_m_s": float(sc["windMs"]),
        "T_sky_C": float(sc["tSky"]),
        "Hours_after_sunset": float(sc["hoursAfterSunset"]),
        "Delta_T_C": dt,
        "Defect_Area_m2": float(h["areaM2"] if area is None else area),
        "U_specified_W_m2K": float(h["specifiedU"]),
        "U_measured_W_m2K": float(h["degradedU"]),
        "Chiller_COP": float(building["chillerCop"]),
        "Annual_Cooling_Hrs": clim.cooling_hours,
        "Grid_Tariff_INR_kWh": float(building["electricityTariff"] if tariff is None else tariff),
        "Humidity_Delta_g_kg": clim.humidity_delta,
        "Solar_Irradiance_kWh_m2_yr": clim.solar_irradiance,
    }


def ml_predict(predictor, rows):
    df = pd.DataFrame(rows)[ALL_INPUT_FEATURES]
    prio = predictor.priority_pipeline.predict(df)
    sev = predictor.severity_pipeline.predict(df)
    reg = predictor.regressor_pipeline.predict(df)
    out = []
    for i in range(len(df)):
        out.append({
            "priority": str(prio[i]),
            "severity": str(sev[i]),
            **{t: _num(reg[i][j]) for j, t in enumerate(REGRESSION_TARGETS)},
        })
    return out


def _scan_json(h) -> dict:
    sc = h["scan"]
    e = jp.estimate_u_from_scan(
        float(h["specifiedU"]), sc["tSurfaceDefect"], sc["tSurfaceSound"], sc["tInside"], sc["tOutside"],
        sc["tSky"], sc["windMs"], h["facadeOrientation"], sc["hoursAfterSunset"], bool(sc["wet"]),
    )
    return {
        "spot": e["spot"], "contrastK": _num(e["contrast_k"], 2),
        "uEstimate": _num(e["u_estimate"], 3), "uEstimateSigma": _num(e["u_estimate_sigma"], 3),
        "uFluxRatio": _num(e["u_ratio"], 3), "uAbsolute": _num(e["u_absolute"], 3),
        "confidence": e["confidence"], "warnings": [w["code"] for w in e["warnings"]],
    }


def decision_json(dec: jp.RetrofitDecision, h) -> dict:
    q, c = dec.quantification, dec.chosen
    return {
        "id": h["id"],
        "code": h["code"],
        "category": h["category"],
        "priority": dec.priority,
        "severity": q.severity,
        "notEconomic": dec.not_economic,
        "areaM2": dec.defect.area_m2,
        "deltaU": _num(q.delta_u, 3),
        "heatGainKw": _num(q.heat_gain_kw, 3),
        "latentHeatGainKw": _num(q.latent_kw, 3),
        "annualEnergyWasteKwh": _num(q.annual_kwh_waste, 0),
        "annualWasteInr": _num(q.annual_inr_waste, 0),
        "annualEnergySavedKwh": _num(c.kwh_saved, 0),
        "solarHeatSavedKwhTh": _num(c.solar_heat_saved_kwh, 0),
        "annualSavingsInr": _num(c.inr_saved, 0),
        "paybackMonths": _num(c.payback_months, 1),
        "npv5YrInr": _num(c.npv_5, 0),
        "npvLifeInr": _num(c.npv_life, 0),
        "co2eReductionT": _num(c.co2_saved_t, 3),
        "scan": _scan_json(h),
        "retrofitProductId": c.product_id,
        "retrofitProduct": c.product_name,
        "retrofitBrand": c.brand,
        "retrofitCostInr": _num(c.capex, 0),
        "costPerM2": _num(c.cost_per_m2, 1),
        "postRetrofitU": _num(c.u_post, 3),
        "lifespan": c.life_years,
        "alternatives": [
            {
                "productId": e.product_id,
                "product": e.product_name,
                "capexInr": _num(e.capex, 0),
                "annualSavingsInr": _num(e.inr_saved, 0),
                "paybackMonths": _num(e.payback_months, 1),
                "npv5YrInr": _num(e.npv_5, 0),
                "npvLifeInr": _num(e.npv_life, 0),
                "economic": e.economic,
            }
            for e in dec.ranked
        ],
    }


def classifier_info(m):
    return {
        "accuracy": round(m["Accuracy"], 4),
        "majority_baseline_accuracy": round(m["Majority_Baseline_Accuracy"], 4),
        "majority_class": m["Majority_Class"],
        "macro_f1": round(m["Macro_F1"], 4),
        "cv_macro_f1": round(m["CV_Macro_F1_Mean"], 4),
        "per_class": m["Per_Class"],
    }


def main():
    print("[*] Training JouleScan surrogate models on synthetic data...")
    res = train_and_evaluate(verbose=True)
    predictor = JouleScanPredictor(
        priority_pipeline=res["priority_pipeline"],
        severity_pipeline=res["severity_pipeline"],
        regressor_pipeline=res["regressor_pipeline"],
        catalog=res["catalog"],
    )

    building = jp.load_building_defaults()
    hotspots = jp.load_hotspots()
    catalog = res["catalog"]
    overhead = float(building["accessOverhead"])
    esc = float(building["tariffEscalationRate"])
    disc = float(building["discountRate"])
    print(f"[+] {len(hotspots)} hotspots from anomalies.ts, {len(catalog)} products from retrofits.ts")

    # ── 1. Hotspot decisions (rule-based) + ML estimates ────────────────────
    decisions = [
        jp.choose_product(jp.hotspot_to_defect(h, building), catalog, overhead, esc, disc)
        for h in hotspots
    ]
    ml = ml_predict(predictor, [ml_row(h, building) for h in hotspots])
    anomaly_predictions = {}
    for h, dec, m in zip(hotspots, decisions, ml):
        anomaly_predictions[h["id"]] = {**decision_json(dec, h), "ml_estimates": m}
        a = anomaly_predictions[h["id"]]
        print(f"  {h['id']} {h['category']:<20} -> {a['retrofitProduct'][:38]:<38} "
              f"capex Rs {a['retrofitCostInr']:>9,.0f}  Rs {a['annualSavingsInr']:>8,.0f}/yr  "
              f"{a['paybackMonths']:>6} mo  {a['priority']:<14} {a['severity']}"
              f"{'  [not economic]' if a['notEconomic'] else ''}")

    # ── 2. Building plan (C6) ────────────────────────────────────────────────
    plan = jp.building_plan(decisions, escalation=esc, discount=disc)
    t = plan["totals"]
    a_all = plan["all_totals"]
    portfolio = {
        "scope": f"recommended package: {t['defects']} of {len(plan['rows'])} fixes with payback <= {jp.PACKAGE_MAX_MONTHS:.0f} months",
        "packageDefects": t["defects"],
        "paybackLowMonths": _num(t["payback_low"], 1),
        "paybackHighMonths": _num(t["payback_high"], 1),
        "allDefects": {
            "count": a_all["defects"],
            "capexInr": _num(a_all["capex"], 0),
            "annualSavingsInr": _num(a_all["annual_savings"], 0),
            "simplePaybackMonths": _num(a_all["payback_months"], 1),
            "npv5YrInr": _num(a_all["npv_5"], 0),
            "co2eReductionTPerYear": _num(a_all["co2_t"], 2),
        },
        "totalRetrofitCapexInr": _num(t["capex"], 0),
        "annualSavingsInr": _num(t["annual_savings"], 0),
        "annualKwhSaved": _num(t["annual_kwh_saved"], 0),
        "simplePaybackMonths": _num(t["payback_months"], 1),
        "npv5YrInr": _num(t["npv_5"], 0),
        "co2eReductionTPerYear": _num(t["co2_t"], 2),
        "totalHeatGainKw": _num(sum(d.quantification.heat_gain_kw for d in decisions), 3),
    }
    retrofit_plan = [
        {
            "rank": r["rank"],
            "id": r["id"],
            "defectType": r["defect_type"],
            "product": r["product"],
            "capexInr": _num(r["capex"], 0),
            "annualSavingsInr": _num(r["inr_saved"], 0),
            "paybackMonths": _num(r["payback_months"], 1),
            "paybackLowMonths": _num(r["payback_low"], 1),
            "paybackHighMonths": _num(r["payback_high"], 1),
            "priority": r["priority"],
            "priorityRange": r["priority_range"],
            "severity": r["severity"],
            "notEconomic": r["not_economic"],
            "inPackage": r["in_package"],
            "cumulativeCapexInr": _num(r["cumulative_capex"], 0),
            "cumulativeSavingsInr": _num(r["cumulative_savings"], 0),
        }
        for r in plan["rows"]
    ]
    print(f"\n[+] Recommended package ({t['defects']} of {len(plan['rows'])} fixes):")
    print(f"    Capex          : Rs {portfolio['totalRetrofitCapexInr']:,.0f}")
    print(f"    Annual savings : Rs {portfolio['annualSavingsInr']:,.0f}")
    print(f"    Payback        : {portfolio['simplePaybackMonths']} months ({portfolio['paybackLowMonths']}-{portfolio['paybackHighMonths']} at +/-20% savings)")
    print(f"    5-year NPV     : Rs {portfolio['npv5YrInr']:,.0f}  ({esc:.0%} escalation, {disc:.0%} discount)")
    print(f"    CO2 avoided    : {portfolio['co2eReductionTPerYear']} t/yr")
    ad = portfolio["allDefects"]
    print(f"    All {ad['count']} fixes   : Rs {ad['capexInr']:,.0f}, Rs {ad['annualSavingsInr']:,.0f}/yr, {ad['simplePaybackMonths']} months")

    # ── 3. Sensitivity grid for the North window hotspot ─────────────────────
    base = next(h for h in hotspots if h["id"] == "ANOM-01")
    grid_inputs, grid_rows = [], []
    for sched in SCHEDULE_RANGE:
      for sp in SETPOINT_RANGE:
        for tariff in TARIFF_RANGE:
            for area in AREA_RANGE:
                b = {**building, "schedule": sched, "tInside": sp, "electricityTariff": tariff}
                d = jp.hotspot_to_defect({**base, "areaM2": area}, b)
                dec = jp.choose_product(d, catalog, overhead, esc, disc)
                grid_rows.append({
                    "schedule": sched,
                    "setpoint": sp,
                    "effectiveDeltaT": _num(d.delta_t, 2),
                    "tariff": tariff,
                    "area": area,
                    "heatGainKw": _num(dec.quantification.heat_gain_kw, 3),
                    "annualSavingsInr": _num(dec.chosen.inr_saved, 0),
                    "retrofitCostInr": _num(dec.chosen.capex, 0),
                    "paybackMonths": _num(dec.chosen.payback_months, 1),
                    "npv5YrInr": _num(dec.chosen.npv_5, 0),
                    "priority": dec.priority,
                    "severity": dec.quantification.severity,
                    "retrofitProduct": dec.chosen.product_name,
                })
                grid_inputs.append(ml_row(base, b, area=area, tariff=tariff))
    for row, m in zip(grid_rows, ml_predict(predictor, grid_inputs)):
        row["mlPriority"] = m["priority"]
    print(f"[+] Sensitivity grid: {len(grid_rows)} points")

    # ── 4. Write JSON ────────────────────────────────────────────────────────
    cm, rm = res["classification_metrics"], res["regression_metrics"]
    payload = {
        "generated_at": _dt.datetime.now(_dt.timezone.utc).isoformat().replace("+00:00", "Z"),
        "source_of_truth": "Rule-based physics and decision rules (joulescan_physics.py). ML values are surrogate estimates only.",
        "model_info": {
            "trained_on": "synthetic data",
            "n_rows": res["n_rows"],
            "n_test": res["n_test"],
            "features": ALL_INPUT_FEATURES,
            "priority": classifier_info(cm["Priority"]),
            "severity": classifier_info(cm["Severity"]),
            "regression_r2": {k: round(rm[k]["R2"], 4) for k in REGRESSION_TARGETS},
            "regression_mean_r2": round(rm["Mean_R2"], 4),
        },
        "assumptions": {
            "accessOverhead": overhead,
            "tariffEscalationRate": esc,
            "discountRate": disc,
            "gridEmissionFactorKgPerKwh": jp.GRID_EMISSION_FACTOR,
            "priorityRule": "P1 < 12, P2 12-24, P3 > 24 months (chosen product payback)",
            "severityRule": "High >= 6 kW, Medium 2.5-6 kW, Low < 2.5 kW (heat gain incl. latent)",
            "latentLoad": "Window Seal, Air Infiltration: dU x A x (3.01/1.23) x dW / 1000 kW",
            "solarGain": "Glass: A x I x dSHGC; cool roof: A x I x d_alpha x U / 17; I over cooled hours (weather file)",
            "weather": jp.load_weather()["source"],
            "packageMaxMonths": jp.PACKAGE_MAX_MONTHS,
            "savingsUncertainty": jp.SAVINGS_UNCERTAINTY,
            "climates": {k: {"humidityScale": v[0], "solarScale": v[1]} for k, v in jp.CLIMATES.items()},
        },
        "assumptions_table": jp.ASSUMPTIONS,
        "building": building,
        "portfolio": portfolio,
        "retrofit_plan": retrofit_plan,
        "anomaly_predictions": anomaly_predictions,
        "sensitivity_grid": grid_rows,
    }
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"\n[✓] Wrote {OUTPUT_PATH} ({os.path.getsize(OUTPUT_PATH) / 1024:.1f} KB)")
    print("[✓] Next: cd joulescan-dashboard && npm run build\n")


if __name__ == "__main__":
    main()
