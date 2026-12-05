"""
generate_training_data.py
=========================
Regenerates JouleScan_Synthetic_AI_Training_Data.xlsx (synthetic, seeded).

- Equal rows per defect class (the dashboard's 7 classes).
- Per-class realistic ranges for design U, U degradation (dU), area and
  orientation. Roofs only for the roof class; Entrance only for air
  infiltration.
- Facility mix sets the cooling schedule: offices / IT parks run weekdays
  09:00-19:00, hospitals / hotels and data centres run 24x7. The climate
  (effective dT by surface, excess humidity, solar) comes from the Mumbai
  TMYx weather summary for that schedule and setpoint.
- Each row gets a city (joulescan_physics.CLIMATES): Mumbai uses the weather
  file as is; other cities scale its humidity and solar (approximate).
- Drone scans are simulated with the steady-state outer-surface energy
  balance (joulescan_physics.forward_surface_temperature) for two patches of
  the same wall: the defect (U_measured) and a sound patch (U_specified),
  under real Mumbai night hours (22:00-05:00) sampled from the TMYx file
  (weather_mumbai_night.json): outdoor temperature, wind, sky temperature,
  rain and hours after sunset. Camera noise N(0, 0.3 K) is added to each
  reading. A defect comes out as a cold spot when the outdoor environment is
  warmer than indoors and as a warm spot when it is cooler. The scan is then
  inverted with the sound-wall ratio method (estimate_u_from_scan) and its
  flight-condition warnings are recorded. Energy still uses U_measured and
  the weather file, so the money labels do not depend on the scan.
- Labels come from the rules in joulescan_physics.py: the product is chosen
  by the C4 rule over the 38-product catalog (no random pick, no cost or U
  noise), priority from the chosen product's payback, severity from heat gain.

Sheets: Anomaly_Training_Data, Retrofit_Product_Catalog (38), Assumptions.
The previous 250-row workbook is kept as JouleScan_Synthetic_AI_Training_Data_v1.xlsx.

Usage:  python generate_training_data.py [--rows-per-class 286] [--seed 42]
"""

import argparse
import json
import math
import os

import numpy as np
import pandas as pd

import joulescan_physics as jp

OUTPUT_PATH = os.path.join(jp.REPO_DIR, "JouleScan_Synthetic_AI_Training_Data.xlsx")

NIGHT_JSON = os.path.join(jp.DASHBOARD_SRC, "data", "weather_mumbai_night.json")

FACILITIES = {
    # name: (share, schedule, system COP range, setpoint range)
    # System COP covers chiller + pumps + cooling tower + AHU fans.
    "Office / IT Park":   (0.50, "office", (2.5, 3.2), (23.0, 25.0)),
    "Hospital / Hotel":   (0.30, "24x7", (2.4, 3.1), (22.0, 24.0)),
    "24/7 Data Centre":   (0.20, "24x7", (2.6, 3.4), (22.0, 26.0)),
}

# Target market: MSEDCL supply area. "Mumbai" climate covers the Mumbai
# Metropolitan Region outside the city licensees (Navi Mumbai, Thane);
# Pune uses the approximate Pune scaling.
CITIES = {"Mumbai": 0.70, "Pune": 0.30}

FACADES = ["North", "South", "East", "West"]

# Per-class ranges: design U (W/m2K), dU (W/m2K), area (m2), orientations
CLASS_RANGES = {
    "Window Seal":         {"u_spec": (1.8, 3.3), "du": (0.6, 2.2), "area": (40, 300),  "orient": FACADES},
    "Thermal Bridge":      {"u_spec": (0.5, 1.5), "du": (0.8, 2.6), "area": (15, 150),  "orient": FACADES},
    "Air Infiltration":    {"u_spec": (1.2, 3.0), "du": (1.0, 3.0), "area": (20, 150),  "orient": FACADES + ["Entrance"]},
    "Insulation Gap":      {"u_spec": (0.4, 0.9), "du": (0.6, 1.6), "area": (60, 350),  "orient": FACADES},
    "Glazing Degradation": {"u_spec": (1.8, 3.0), "du": (0.5, 1.6), "area": (80, 450),  "orient": FACADES},
    "Moisture Ingress":    {"u_spec": (0.8, 1.6), "du": (0.8, 2.0), "area": (30, 150),  "orient": FACADES},
    "Uninsulated Roof":    {"u_spec": (0.4, 1.0), "du": (0.4, 1.2), "area": (200, 900), "orient": ["Roof"]},
}

# Target market: commercial buildings in MSEDCL's area (MERC Case 75 of 2025,
# FY 2026-27). HT II for large buildings, LT II(C) for smaller ones.
TARIFF_MIX = {"msedcl_ht2": 0.75, "msedcl_lt2c": 0.25}
FLOORS_RANGE = (4, 25)           # building height in floors


def _u(rng, lo_hi):
    return float(rng.uniform(*lo_hi))


def generate(rows_per_class: int = 286, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    scan_rng = np.random.default_rng(seed + 1000)   # separate stream for scan nights and camera noise
    catalog = jp.load_catalog()
    with open(NIGHT_JSON, encoding="utf-8") as f:
        nights = json.load(f)["samples"]
    fac_names = list(FACILITIES)
    fac_p = [FACILITIES[f][0] for f in fac_names]
    city_names = list(CITIES)
    city_p = [CITIES[c] for c in city_names]

    records = []
    n = 0
    for cls in jp.DEFECT_CLASSES:
        r = CLASS_RANGES[cls]
        made = 0
        while made < rows_per_class:
            fac = fac_names[rng.choice(len(fac_names), p=fac_p)]
            _, schedule, cop_rng, tin_rng = FACILITIES[fac]
            cop = round(_u(rng, cop_rng), 2)
            t_inside = round(_u(rng, tin_rng), 1)
            utility = list(TARIFF_MIX)[rng.choice(len(TARIFF_MIX), p=list(TARIFF_MIX.values()))]
            tariff = jp.TARIFFS[utility]["rate"]
            city = city_names[rng.choice(len(city_names), p=city_p)]
            humidity_scale, solar_scale = jp.CLIMATES[city]

            u_spec = round(_u(rng, r["u_spec"]), 2)
            du = round(_u(rng, r["du"]), 2)
            u_meas = round(u_spec + du, 2)
            area = round(_u(rng, r["area"]), 1)
            orient = str(rng.choice(r["orient"]))
            floors = int(rng.integers(FLOORS_RANGE[0], FLOORS_RANGE[1] + 1))
            if orient == "Roof":
                floor = floors
            elif orient == "Entrance":
                floor = 0
            else:
                floor = int(rng.integers(0, floors))

            # --- simulated drone scan (does not affect energy) ---
            night = nights[int(scan_rng.integers(len(nights)))]
            f_sky = jp.sky_view_factor(orient)
            args_ = (t_inside, night["tOut"], night["tSky"], night["wind"], f_sky)
            t_sound = round(jp.forward_surface_temperature(u_spec, *args_) + scan_rng.normal(0, jp.CAMERA_NOISE_K), 2)
            t_defect = round(jp.forward_surface_temperature(u_meas, *args_) + scan_rng.normal(0, jp.CAMERA_NOISE_K), 2)
            wet = night["rain3h"] >= jp.WET_RAIN_MM_3H or t_sound <= night["tDew"]
            est = jp.estimate_u_from_scan(
                u_spec, t_defect, t_sound, t_inside, night["tOut"], night["tSky"], night["wind"], orient,
                night["hrsAfterSunset"], wet,
            )
            clim = jp.defect_climate(cls, orient, schedule, t_inside, humidity_scale, solar_scale)

            n += 1
            defect = jp.Defect(
                id=f"JS-SYN-{n:05d}", defect_type=cls, area_m2=area, u_specified=u_spec,
                u_measured=u_meas, delta_t=clim.delta_t, cooling_hours=clim.cooling_hours, cop=cop,
                tariff=tariff, orientation=orient, floor=floor,
                humidity_delta=clim.humidity_delta, solar_irradiance=clim.solar_irradiance,
            )
            dec = jp.choose_product(defect, catalog)
            q, c = dec.quantification, dec.chosen
            records.append({
                "Anomaly_ID": defect.id,
                "Facility_Type": fac,
                "City": city,
                "Utility": utility,
                "Schedule": schedule,
                "Orientation": orient,
                "Floor_Level": floor,
                "Anomaly_Type": cls,
                "T_inside_BMS_C": t_inside,
                "T_surface_defect_C": t_defect,
                "T_surface_sound_C": t_sound,
                "T_outside_scan_C": night["tOut"],
                "Wind_scan_m_s": night["wind"],
                "T_sky_C": night["tSky"],
                "Hours_after_sunset": night["hrsAfterSunset"],
                "Scan_Month": night["m"],
                "Wet_surface": wet,
                "Spot": est["spot"],
                "U_scan_est": None if est["u_estimate"] is None else round(est["u_estimate"], 3),
                "U_scan_sigma": None if est["u_estimate_sigma"] is None else round(est["u_estimate_sigma"], 3),
                "U_flux_ratio_est": None if est["u_ratio"] is None else round(est["u_ratio"], 3),
                "U_absolute_est": None if est["u_absolute"] is None else round(est["u_absolute"], 3),
                "Scan_Confidence": est["confidence"],
                "Scan_Warnings": ";".join(w["code"] for w in est["warnings"]),
                "Delta_T_C": round(clim.delta_t, 2),
                "Defect_Area_m2": area,
                "U_specified_W_m2K": u_spec,
                "U_measured_W_m2K": u_meas,
                "Delta_U_W_m2K": round(du, 2),
                "Chiller_COP": cop,
                "Annual_Cooling_Hrs": clim.cooling_hours,
                "Grid_Tariff_INR_kWh": tariff,
                "Humidity_Delta_g_kg": round(clim.humidity_delta, 3),
                "Solar_Irradiance_kWh_m2_yr": round(clim.solar_irradiance, 1),
                "Extra_Heat_Gain_kW": round(q.heat_gain_kw, 3),
                "Annual_Energy_Waste_kWh": round(q.annual_kwh_waste, 0),
                "Annual_Waste_Cost_INR": round(q.annual_inr_waste, 0),
                "Severity": q.severity,
                "Recommended_Retrofit_ID": c.product_id,
                "Recommended_Retrofit": c.product_name,
                "Retrofit_Cost_INR": round(c.capex, 0),
                "Post_Retrofit_U_W_m2K": round(c.u_post, 3),
                "Latent_Heat_Gain_kW": round(q.latent_kw, 3),
                "Solar_Heat_Saved_kWh_th": round(c.solar_heat_saved_kwh, 0),
                "Annual_Energy_Saved_kWh": round(c.kwh_saved, 0),
                "Annual_Savings_INR": round(c.inr_saved, 0),
                "Payback_Period_Months": round(c.payback_months, 1) if math.isfinite(c.payback_months) else 9999.0,
                "NPV_5Yr_INR": round(c.npv_5, 0),
                "NPV_Life_INR": round(c.npv_life, 0),
                "BRSR_CO2e_Reduction_t_yr": round(c.co2_saved_t, 3),
                "Not_Economic": dec.not_economic,
                "In_Package": c.payback_months <= jp.PACKAGE_MAX_MONTHS,
                "Retrofit_Priority": dec.priority,
            })
            made += 1
    return pd.DataFrame.from_records(records)


def catalog_frame() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Product_ID": p.id,
            "Defect_Class": p.defect_class,
            "Product_Family": p.category,
            "Product_Name": p.name,
            "Brand": p.brand,
            "Material_Cost": p.material_cost_text,
            "Labour_Cost": p.labour_cost_text,
            "Installed_Cost_INR_per_m2_defect": round(p.cost_per_m2, 1),
            "Achievable_U_Reduction_W_m2K": p.achievable_u_reduction,
            "Expected_Life_Years": p.expected_life_years,
            "Solar_Improvement": p.solar_improvement,
            "Solar_Mode": jp.SOLAR_MODE_BY_CLASS.get(p.defect_class, "none"),
        }
        for p in jp.load_catalog()
    ])


def assumptions_frame(seed: int, rows_per_class: int) -> pd.DataFrame:
    rows = [
        ("Data", "Synthetic", "Every row is generated; no real buildings or scans."),
        ("Seed", seed, "numpy default_rng seed"),
        ("Rows per class", rows_per_class, "Equal rows for each of the 7 defect classes"),
        ("Defect classes", ", ".join(jp.DEFECT_CLASSES), "Dashboard classes (D0-6)"),
        ("Catalog", "38 products from joulescan-dashboard/src/data/retrofits.ts", "D2"),
        ("Access overhead", f"{jp.ACCESS_OVERHEAD} facade, {jp.LOW_ACCESS_OVERHEAD} roof / entrance", "On material + labour"),
        ("Tariff escalation", jp.TARIFF_ESCALATION, "Per year (D0-2)"),
        ("Discount rate", jp.DISCOUNT_RATE, "D0-3"),
        ("Grid emission factor (kg CO2/kWh)", jp.GRID_EMISSION_FACTOR, "CEA (D0-5)"),
        ("Priority rule", "P1 < 12, P2 12-24, P3 > 24 months", "Chosen product's payback (D0-7)"),
        ("Severity rule", "High >= 6 kW, Medium 2.5-6, Low < 2.5", "Heat gain (D0-8)"),
        ("Product choice", "Shortest payback with lifetime NPV > 0, tie-break higher lifetime NPV", "C4"),
        ("Post-retrofit U", "max(0.9 x U_spec, U_meas - achievable reduction)", "C3"),
        ("Drone scan", "Outer-surface energy balance for defect and sound patches, real Mumbai night hours", f"Camera noise N(0, {jp.CAMERA_NOISE_K} K); see Engine rows below"),
        ("Tariff (Rs/kWh)", ", ".join(f"{k} {jp.TARIFFS[k]['rate']} ({v:.0%})" for k, v in TARIFF_MIX.items()), "MERC Case 75 of 2025, FY 2026-27 (energy + wheeling)"),
        ("Latent load (air leaks)", "dU x A x (3.01/1.23) x dW / 1000 kW", "Window Seal and Air Infiltration; ASHRAE air-load factors"),
        ("Solar gain, glass", "A x I x dSHGC (kWh thermal/yr), I over cooled hours", "Glazing Degradation; dSHGC = catalog shgcImprovement"),
        ("Solar gain, cool roof", f"A x I x d_alpha x U_post / {jp.EXTERIOR_FILM_COEFF}", "Uninsulated Roof; d_alpha = catalog shgcImprovement"),
        ("Weather", "Mumbai Santacruz TMYx 2011-2025", "climate.onebuilding.org; summarised by build_weather_summary.py"),
        ("Effective dT", "degree-hours / schedule hours", "Air for glass and leaks; sol-air (alpha 0.7, h_o 17) for walls and roofs"),
        ("Joint metres per m2 of window", jp.JOINT_M_PER_M2, "Converts per-metre prices"),
        ("Joint metres per cartridge", jp.JOINT_M_PER_CARTRIDGE, "600 ml in a 10 x 5 mm joint"),
        ("m2 per door set", jp.M2_PER_DOOR_SET, ""),
        ("Slab-edge metres per m2", jp.SLAB_EDGE_M_PER_M2, "Thermal bridge per-metre prices"),
    ]
    for fac, (share, sched, cop, tin) in FACILITIES.items():
        rows.append((f"Facility: {fac}", f"share {share:.0%}", f"schedule {sched}, system COP {cop[0]}-{cop[1]}, setpoint {tin[0]}-{tin[1]} C"))
    for city, share in CITIES.items():
        hs, sc = jp.CLIMATES[city]
        rows.append((f"City: {city}", f"share {share:.0%}", f"humidity x{hs}, solar x{sc} vs Mumbai weather file"))
    for cls, r in CLASS_RANGES.items():
        rows.append((f"Class: {cls}", f"U_spec {r['u_spec'][0]}-{r['u_spec'][1]}, dU {r['du'][0]}-{r['du'][1]}, area {r['area'][0]}-{r['area'][1]} m2", "orientations: " + ", ".join(r["orient"])))
    for item in jp.ASSUMPTIONS:
        rows.append((f"Engine: {item['item']}", item["value"], item["source"]))
    return pd.DataFrame(rows, columns=["Assumption", "Value", "Note"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows-per-class", type=int, default=286)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=OUTPUT_PATH)
    args = ap.parse_args()

    df = generate(args.rows_per_class, args.seed)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        df.to_excel(xw, sheet_name="Anomaly_Training_Data", index=False)
        catalog_frame().to_excel(xw, sheet_name="Retrofit_Product_Catalog", index=False)
        assumptions_frame(args.seed, args.rows_per_class).to_excel(xw, sheet_name="Assumptions", index=False)

    print(f"[+] Wrote {len(df)} rows -> {args.out}")
    print("\nRows per defect class:")
    print(df["Anomaly_Type"].value_counts().to_string())
    print("\nPriority distribution:")
    print(df["Retrofit_Priority"].value_counts().sort_index().to_string())
    print("\nSeverity distribution:")
    print(df["Severity"].value_counts().to_string())
    print("\nMedian payback (months) per class:")
    print(df.groupby("Anomaly_Type")["Payback_Period_Months"].median().round(1).to_string())
    print("\nShare of rows with payback <= 24 months (class x facility):")
    ok = df["Retrofit_Priority"] != jp.PRIORITY_P3
    print(pd.crosstab(df["Anomaly_Type"], df["Facility_Type"], values=ok, aggfunc="mean").round(2).to_string())
    print("\nMedian payback (months) per facility:")
    print(df.groupby("Facility_Type")["Payback_Period_Months"].median().round(1).to_string())
    print(f"\nNot economic: {df['Not_Economic'].mean():.1%} of rows; negative 5-yr NPV: {(df['NPV_5Yr_INR'] < 0).mean():.1%}")
    print("\nSimulated scans:")
    print(f"  spots: {df['Spot'].value_counts().to_dict()}")
    for col in ("U_scan_est", "U_flux_ratio_est", "U_absolute_est"):
        for label, mask in (("all", df[col].notna()), ("confidence medium/high", df[col].notna() & (df["Scan_Confidence"] != "low"))):
            if mask.sum() == 0:
                continue
            err = (df.loc[mask, col] - df.loc[mask, "U_measured_W_m2K"]).abs() / df.loc[mask, "U_measured_W_m2K"]
            print(f"  {col:<17} {label:<23} n={mask.sum():>4}  median error {err.median():.1%}  within 10%: {(err <= 0.10).mean():.1%}")
    codes = df["Scan_Warnings"].str.split(";").explode()
    print("  warnings (% of rows):", (codes[codes != ""].value_counts() / len(df)).round(3).to_dict())
    print(f"  confidence: {df['Scan_Confidence'].value_counts().to_dict()}")
    print("Priority x severity crosstab (they are independent labels):")
    print(pd.crosstab(df["Retrofit_Priority"], df["Severity"]).to_string())


if __name__ == "__main__":
    main()
