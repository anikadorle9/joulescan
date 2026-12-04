"""
bake_predictions.py
===================
Pre-runs the JouleScan sklearn ML engine against:
  1. The 8 real anomaly hotspots (structured data matching anomalies.ts)
  2. A 200-point sensitivity grid (ΔT × tariff × area combinations)
Outputs → joulescan-dashboard/public/ai_predictions.json
"""

import os, sys, json, warnings
import numpy as np

warnings.filterwarnings("ignore")

# Ensure script can import joulescan_inference from the same dir
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from joulescan_inference import JouleScanPredictor, train_and_evaluate

EXCEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "JouleScan_Synthetic_AI_Training_Data.xlsx")
OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "joulescan-dashboard", "public", "ai_predictions.json")

# ─── 8 Real Anomaly Hotspots (matching anomalies.ts) ───────────────────────────
HOTSPOTS = [
    {
        "id": "ANOM-01",
        "code": "ANOM-N79-GS",
        "input": {
            "Anomaly_Type": "Window Seal",
            "Orientation": "North",
            "Floor_Level": 6,
            "T_inside_BMS_C": 23.0,
            "T_ambient_C": 38.0,
            "T_surface_Drone_C": 42.0,
            "Delta_T_C": 19.0,
            "Defect_Area_m2": 180.0,
            "U_specified_W_m2K": 2.8,
            "Chiller_COP": 3.5,
            "Annual_Cooling_Hrs": 3000,
            "Grid_Tariff_INR_kWh": 11.0,
        },
    },
    {
        "id": "ANOM-02",
        "code": "ANOM-R45-RM",
        "input": {
            "Anomaly_Type": "Roof Membrane",
            "Orientation": "North",
            "Floor_Level": 10,
            "T_inside_BMS_C": 23.0,
            "T_ambient_C": 40.0,
            "T_surface_Drone_C": 44.5,
            "Delta_T_C": 21.5,
            "Defect_Area_m2": 320.0,
            "U_specified_W_m2K": 0.5,
            "Chiller_COP": 3.5,
            "Annual_Cooling_Hrs": 3000,
            "Grid_Tariff_INR_kWh": 11.0,
        },
    },
    {
        "id": "ANOM-03",
        "code": "ANOM-E22-AL",
        "input": {
            "Anomaly_Type": "Air Leak",
            "Orientation": "East",
            "Floor_Level": 3,
            "T_inside_BMS_C": 23.0,
            "T_ambient_C": 37.0,
            "T_surface_Drone_C": 39.5,
            "Delta_T_C": 16.5,
            "Defect_Area_m2": 45.0,
            "U_specified_W_m2K": 1.2,
            "Chiller_COP": 3.5,
            "Annual_Cooling_Hrs": 3000,
            "Grid_Tariff_INR_kWh": 11.0,
        },
    },
    {
        "id": "ANOM-04",
        "code": "ANOM-W31-WI",
        "input": {
            "Anomaly_Type": "Wall Insulation",
            "Orientation": "West",
            "Floor_Level": 4,
            "T_inside_BMS_C": 23.0,
            "T_ambient_C": 36.5,
            "T_surface_Drone_C": 38.0,
            "Delta_T_C": 15.0,
            "Defect_Area_m2": 210.0,
            "U_specified_W_m2K": 0.45,
            "Chiller_COP": 3.5,
            "Annual_Cooling_Hrs": 3000,
            "Grid_Tariff_INR_kWh": 11.0,
        },
    },
    {
        "id": "ANOM-05",
        "code": "ANOM-S14-SB",
        "input": {
            "Anomaly_Type": "Spandrel Band",
            "Orientation": "South",
            "Floor_Level": 2,
            "T_inside_BMS_C": 23.0,
            "T_ambient_C": 36.0,
            "T_surface_Drone_C": 37.8,
            "Delta_T_C": 14.8,
            "Defect_Area_m2": 95.0,
            "U_specified_W_m2K": 1.8,
            "Chiller_COP": 3.5,
            "Annual_Cooling_Hrs": 3000,
            "Grid_Tariff_INR_kWh": 11.0,
        },
    },
    {
        "id": "ANOM-06",
        "code": "ANOM-N58-TC",
        "input": {
            "Anomaly_Type": "Thermal Bridge",
            "Orientation": "North",
            "Floor_Level": 8,
            "T_inside_BMS_C": 23.0,
            "T_ambient_C": 37.5,
            "T_surface_Drone_C": 39.0,
            "Delta_T_C": 16.0,
            "Defect_Area_m2": 28.0,
            "U_specified_W_m2K": 3.5,
            "Chiller_COP": 3.5,
            "Annual_Cooling_Hrs": 3000,
            "Grid_Tariff_INR_kWh": 11.0,
        },
    },
    {
        "id": "ANOM-07",
        "code": "ANOM-R10-DF",
        "input": {
            "Anomaly_Type": "Duct Flange",
            "Orientation": "East",
            "Floor_Level": 9,
            "T_inside_BMS_C": 23.0,
            "T_ambient_C": 38.5,
            "T_surface_Drone_C": 41.0,
            "Delta_T_C": 18.0,
            "Defect_Area_m2": 12.0,
            "U_specified_W_m2K": 4.0,
            "Chiller_COP": 3.5,
            "Annual_Cooling_Hrs": 3000,
            "Grid_Tariff_INR_kWh": 11.0,
        },
    },
    {
        "id": "ANOM-08",
        "code": "ANOM-E67-GK",
        "input": {
            "Anomaly_Type": "Glazing Gap",
            "Orientation": "East",
            "Floor_Level": 5,
            "T_inside_BMS_C": 23.0,
            "T_ambient_C": 36.8,
            "T_surface_Drone_C": 38.5,
            "Delta_T_C": 15.5,
            "Defect_Area_m2": 60.0,
            "U_specified_W_m2K": 2.4,
            "Chiller_COP": 3.5,
            "Annual_Cooling_Hrs": 3000,
            "Grid_Tariff_INR_kWh": 11.0,
        },
    },
]

# ─── Sensitivity Grid Parameters ──────────────────────────────────────────────
DELTA_T_RANGE = list(range(5, 26, 2))          # 5,7,9,...25 °C  (11 values)
TARIFF_RANGE  = [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]  # 9 values
AREA_RANGE    = [50, 100, 180, 250, 350, 500]  # 6 values


def safe_float(v, default=0.0):
    try:
        f = float(v)
        return f if np.isfinite(f) else default
    except Exception:
        return default


def prediction_to_dict(pred):
    """Strip non-JSON-safe values."""
    p = pred["Predictions"]
    r = pred["Recommended_Retrofit"]
    return {
        "priority":          pred["Predictions"]["Retrofit_Priority"],
        "severity":          pred["Predictions"]["Severity"],
        "heatGainKw":        safe_float(p["Extra_Heat_Gain_kW"]),
        "annualEnergyKwh":   safe_float(p["Annual_Energy_Waste_kWh"]),
        "annualSavingsInr":  safe_float(p["Annual_Savings_INR"]),
        "paybackMonths":     safe_float(p["Payback_Period_Months"]),
        "npv5YrInr":         safe_float(p["NPV_5Yr_INR"]),
        "co2eReductionT":    safe_float(p["BRSR_CO2e_Reduction_t_yr"]),
        "retrofitProduct":   str(r.get("Product_Name", "")),
        "retrofitBrand":     str(r.get("Brand", "")),
        "retrofitCostInr":   safe_float(r.get("Total_Estimated_Retrofit_Cost_INR", 0)),
        "costPerM2":         safe_float(r.get("Avg_Installed_Cost_INR_m2", 0)),
        "lifespan":          int(r.get("Expected_Lifespan_Years", 15)),
    }


def main():
    print("[*] Training JouleScan ML pipelines on synthetic dataset...")
    eval_results = train_and_evaluate(excel_path=EXCEL_PATH, verbose=True)

    predictor = JouleScanPredictor(
        excel_path=EXCEL_PATH,
        priority_pipeline=eval_results["priority_pipeline"],
        severity_pipeline=eval_results["severity_pipeline"],
        regressor_pipeline=eval_results["regressor_pipeline"],
        catalog_df=eval_results["catalog_df"],
    )
    print("[+] Models trained. Running inference on 8 hotspot anomalies...")

    # ── 1. Hotspot anomaly predictions ──────────────────────────────────────
    anomaly_predictions = {}
    for hs in HOTSPOTS:
        try:
            pred = predictor.predict(hs["input"])
            anomaly_predictions[hs["id"]] = {
                "id":   hs["id"],
                "code": hs["code"],
                **prediction_to_dict(pred),
            }
            print(f"  ✓ {hs['id']} ({hs['input']['Anomaly_Type']}) → "
                  f"Priority: {pred['Predictions']['Retrofit_Priority']}, "
                  f"Heat Gain: {pred['Predictions']['Extra_Heat_Gain_kW']} kW, "
                  f"Savings: ₹{pred['Predictions']['Annual_Savings_INR']:,.0f}/yr")
        except Exception as e:
            print(f"  ✗ {hs['id']} failed: {e}")

    # ── 2. Sensitivity grid (Window Seal, North face baseline) ───────────────
    print("\n[*] Computing sensitivity grid (ΔT × Tariff × Area)...")
    sensitivity_grid = []
    base_input = HOTSPOTS[0]["input"].copy()

    for dt in DELTA_T_RANGE:
        for tariff in TARIFF_RANGE:
            for area in AREA_RANGE:
                inp = {**base_input, "Delta_T_C": dt, "Grid_Tariff_INR_kWh": tariff,
                       "Defect_Area_m2": float(area),
                       "T_surface_Drone_C": base_input["T_inside_BMS_C"] + dt}
                try:
                    pred = predictor.predict(inp)
                    sensitivity_grid.append({
                        "deltaT":  dt,
                        "tariff":  tariff,
                        "area":    area,
                        **prediction_to_dict(pred),
                    })
                except Exception:
                    pass

    print(f"[+] Sensitivity grid: {len(sensitivity_grid)} data points.")

    # ── 3. Portfolio summary (sum of anomaly predictions) ────────────────────
    total_capex  = sum(v["retrofitCostInr"]  for v in anomaly_predictions.values())
    total_saving = sum(v["annualSavingsInr"] for v in anomaly_predictions.values())
    total_co2e   = sum(v["co2eReductionT"]   for v in anomaly_predictions.values())
    avg_payback  = (total_capex / total_saving * 12) if total_saving > 0 else 0

    # 5-year NPV with 11% tariff escalation
    npv_5yr = sum(
        total_saving * ((1.11 ** yr) - 1) / 0.11
        for yr in range(1, 6)
    ) - total_capex

    portfolio = {
        "totalRetrofitCapexInr": round(total_capex, 0),
        "annualSavingsInr":      round(total_saving, 0),
        "simplePaybackMonths":   round(avg_payback, 1),
        "npv5YrInr":             round(npv_5yr, 0),
        "co2eReductionTPerYear": round(total_co2e, 2),
    }

    print(f"\n[+] Portfolio Summary:")
    print(f"    Total CapEx       : ₹{portfolio['totalRetrofitCapexInr']:,.0f}")
    print(f"    Annual Savings    : ₹{portfolio['annualSavingsInr']:,.0f}")
    print(f"    Payback           : {portfolio['simplePaybackMonths']} months")
    print(f"    5-Year NPV        : ₹{portfolio['npv5YrInr']:,.0f}")
    print(f"    CO2e Reduction    : {portfolio['co2eReductionTPerYear']} tCO2e/yr")

    # ── 4. Assemble and write JSON ────────────────────────────────────────────
    payload = {
        "generated_at": __import__("datetime").datetime.utcnow().isoformat() + "Z",
        "model_info": {
            "priority_accuracy": round(
                eval_results["classification_metrics"]["Priority"]["Accuracy"] * 100, 2),
            "severity_accuracy": round(
                eval_results["classification_metrics"]["Severity"]["Accuracy"] * 100, 2),
            "regression_mean_r2": round(
                eval_results["regression_metrics"]["Mean_R2"], 4),
        },
        "portfolio": portfolio,
        "anomaly_predictions": anomaly_predictions,
        "sensitivity_grid": sensitivity_grid,
    }

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    size_kb = os.path.getsize(OUTPUT_PATH) / 1024
    print(f"\n[✓] ai_predictions.json written → {OUTPUT_PATH}")
    print(f"    File size: {size_kb:.1f} KB | {len(sensitivity_grid)} sensitivity points | {len(anomaly_predictions)} anomalies")
    print("\n[✓] Bake complete. Run `npm run build` in joulescan-dashboard/ next.\n")


if __name__ == "__main__":
    main()
