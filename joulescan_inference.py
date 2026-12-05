"""
JouleScan Retrofit Prediction Engine
====================================
Rule-based retrofit decisions (joulescan_physics.py) plus ML surrogate models.

What is the source of truth (Part C7 of JOULESCAN_CONTEXT_AND_FIXES.md):
  - Heat gain, kWh, Rs, CO2, the chosen product, capex, payback, NPV, priority
    and severity always come from the physics + decision rules in
    joulescan_physics.py. They cannot contradict each other.
  - The classifier and regressor below are SURROGATES trained on synthetic data
    (generate_training_data.py). They are useful later for noisy real drone
    inputs. Their outputs are returned under a separate `ml_estimates` key and
    never override the rule-based numbers.

Trained on: JouleScan_Synthetic_AI_Training_Data.xlsx (synthetic)
"""

import os
import sys
import json
import math
import warnings
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
    confusion_matrix,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)
import joblib

import joulescan_physics as jp

if sys.platform.startswith("win"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

DEFAULT_EXCEL = os.path.join(jp.REPO_DIR, "JouleScan_Synthetic_AI_Training_Data.xlsx")

# Scan inputs (drone flight). When a caller gives U_measured but no scan, a
# scan is simulated for the ML features at the pilot scan night (Mumbai TMYx,
# 15 Jan 02:00-03:00: 15.8 C outdoors, calm, sky -0.8 C, 8.2 h after sunset).
DEFAULT_SCAN_NIGHT = {"tOut": 15.8, "tSky": -0.79, "wind": 0.0, "hrsAfterSunset": 8.23, "tDew": 10.9}
SCAN_FEATURES = [
    "T_surface_defect_C",
    "T_surface_sound_C",
    "T_outside_scan_C",
    "Wind_scan_m_s",
    "T_sky_C",
    "Hours_after_sunset",
]


# ==============================================================================
# SCHEMA & FEATURE DEFINITIONS
# ==============================================================================

CATEGORICAL_FEATURES = [
    "Anomaly_Type",
    "Orientation",
]

NUMERICAL_FEATURES = [
    "Floor_Level",
    "T_inside_BMS_C",
    *SCAN_FEATURES,
    "Delta_T_C",
    "Defect_Area_m2",
    "U_specified_W_m2K",
    "U_measured_W_m2K",
    "Chiller_COP",
    "Annual_Cooling_Hrs",
    "Grid_Tariff_INR_kWh",
    "Humidity_Delta_g_kg",
    "Solar_Irradiance_kWh_m2_yr",
]

ALL_INPUT_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

CLASSIFICATION_TARGET_PRIORITY = "Retrofit_Priority"
CLASSIFICATION_TARGET_SEVERITY = "Severity"

REGRESSION_TARGETS = [
    "Extra_Heat_Gain_kW",
    "Annual_Energy_Waste_kWh",
    "Annual_Savings_INR",
    "Payback_Period_Months",
    "NPV_5Yr_INR",
    "BRSR_CO2e_Reduction_t_yr",
]


# ==============================================================================
# PREPROCESSING & PIPELINE FACTORY
# ==============================================================================

def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ("num", StandardScaler(), NUMERICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=10,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


# Kept for backwards compatibility with callers of the old API.
build_priority_classifier = build_classifier
build_severity_classifier = build_classifier


def build_impact_regressor() -> Pipeline:
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "regressor",
                MultiOutputRegressor(
                    GradientBoostingRegressor(
                        n_estimators=150,
                        learning_rate=0.08,
                        max_depth=4,
                        subsample=0.9,
                        random_state=42,
                    ),
                    n_jobs=-1,
                ),
            ),
        ]
    )


# ==============================================================================
# DATA LOADER & TRAINING ENGINE
# ==============================================================================

def load_training_data(excel_path: str = DEFAULT_EXCEL) -> Tuple[pd.DataFrame, List[jp.Product]]:
    """Anomaly training rows from the workbook; product catalog from retrofits.ts."""
    if not os.path.exists(excel_path):
        raise FileNotFoundError(
            f"Training dataset not found at: {excel_path}. Run `python generate_training_data.py` first."
        )
    df_anomalies = pd.read_excel(excel_path, sheet_name="Anomaly_Training_Data")
    return df_anomalies, jp.load_catalog()


def _classification_report(y_true, y_pred, labels) -> Dict[str, Any]:
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        lab: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(s)}
        for lab, p, r, f, s in zip(labels, prec, rec, f1, sup)
    }


def _evaluate_classifier(pipe, X_train, y_train, X_test, y_test, cv) -> Dict[str, Any]:
    preds = pipe.predict(X_test)
    labels = sorted(set(y_train) | set(y_test))
    majority = pd.Series(y_train).value_counts().idxmax()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cv_f1 = cross_val_score(build_classifier(), X_train, y_train, cv=cv, scoring="f1_macro")
    return {
        "Accuracy": float(accuracy_score(y_test, preds)),
        "Majority_Class": str(majority),
        "Majority_Baseline_Accuracy": float((pd.Series(y_test) == majority).mean()),
        "Macro_F1": float(f1_score(y_test, preds, average="macro", zero_division=0)),
        "CV_Macro_F1_Mean": float(cv_f1.mean()),
        "CV_Macro_F1_Std": float(cv_f1.std()),
        "Per_Class": _classification_report(y_test, preds, labels),
        "Confusion_Matrix": confusion_matrix(y_test, preds, labels=labels).tolist(),
        "Classes": labels,
    }


def train_and_evaluate(excel_path: str = DEFAULT_EXCEL, verbose: bool = True) -> Dict[str, Any]:
    """
    Trains the surrogate models with an 80/20 split (stratified on priority)
    and reports honest metrics: accuracy next to the majority-class baseline,
    macro-F1, per-class precision/recall and 5-fold CV macro-F1.
    """
    df, catalog = load_training_data(excel_path)

    X = df[ALL_INPUT_FEATURES].copy()
    y_priority = df[CLASSIFICATION_TARGET_PRIORITY].astype(str)
    y_severity = df[CLASSIFICATION_TARGET_SEVERITY].astype(str)
    Y_regression = df[REGRESSION_TARGETS].copy()

    (
        X_train, X_test,
        y_prio_train, y_prio_test,
        y_sev_train, y_sev_test,
        Y_reg_train, Y_reg_test,
    ) = train_test_split(
        X, y_priority, y_severity, Y_regression,
        test_size=0.20, random_state=42, stratify=y_priority,
    )

    priority_pipeline = build_classifier().fit(X_train, y_prio_train)
    severity_pipeline = build_classifier().fit(X_train, y_sev_train)
    regressor_pipeline = build_impact_regressor().fit(X_train, Y_reg_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    classification_metrics = {
        "Priority": _evaluate_classifier(priority_pipeline, X_train, y_prio_train, X_test, y_prio_test, cv),
        "Severity": _evaluate_classifier(severity_pipeline, X_train, y_sev_train, X_test, y_sev_test, cv),
    }

    reg_preds = regressor_pipeline.predict(X_test)
    regression_metrics: Dict[str, Any] = {}
    for idx, target in enumerate(REGRESSION_TARGETS):
        actual = Y_reg_test[target].values
        pred = reg_preds[:, idx]
        regression_metrics[target] = {
            "R2": float(r2_score(actual, pred)),
            "MAE": float(mean_absolute_error(actual, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, pred))),
            "Mean_Actual": float(actual.mean()),
        }
    regression_metrics["Mean_R2"] = float(np.mean([regression_metrics[t]["R2"] for t in REGRESSION_TARGETS]))

    results = {
        "priority_pipeline": priority_pipeline,
        "severity_pipeline": severity_pipeline,
        "regressor_pipeline": regressor_pipeline,
        "catalog": catalog,
        "classification_metrics": classification_metrics,
        "regression_metrics": regression_metrics,
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }
    if verbose:
        print_performance_summary(classification_metrics, regression_metrics, len(df))
    return results


def print_performance_summary(clf_metrics: Dict[str, Any], reg_metrics: Dict[str, Any], n_rows: int = 0) -> None:
    print("\n" + "=" * 84)
    print("     JOULESCAN SURROGATE MODELS: REPORT CARD (synthetic data, %d rows)" % n_rows)
    print("=" * 84)
    print("\n1. CLASSIFIERS (80/20 stratified test set, 5-fold CV on the training set)")
    print("-" * 84)
    for name in ("Priority", "Severity"):
        m = clf_metrics[name]
        print(f"  Target: {name}")
        print(f"    - Test accuracy            : {m['Accuracy'] * 100:6.2f}%")
        print(f"    - Majority-class baseline  : {m['Majority_Baseline_Accuracy'] * 100:6.2f}%  (always '{m['Majority_Class']}')")
        print(f"    - Test macro-F1            : {m['Macro_F1']:.4f}")
        print(f"    - 5-fold CV macro-F1       : {m['CV_Macro_F1_Mean']:.4f} +/- {m['CV_Macro_F1_Std']:.4f}")
        print(f"      {'class':<16} {'precision':>9} {'recall':>8} {'f1':>6} {'n':>5}")
        for lab, pc in m["Per_Class"].items():
            print(f"      {lab:<16} {pc['precision']:>9.3f} {pc['recall']:>8.3f} {pc['f1']:>6.3f} {pc['support']:>5}")
        print()
    print("2. REGRESSOR (surrogate for the physics chain; not used for displayed numbers)")
    print("-" * 84)
    print(f"  {'Target':<30} | {'R2':>8} | {'MAE':>14} | {'RMSE':>14}")
    for col in REGRESSION_TARGETS:
        m = reg_metrics[col]
        print(f"  {col:<30} | {m['R2']:>8.4f} | {m['MAE']:>14.2f} | {m['RMSE']:>14.2f}")
    print(f"  {'Mean R2':<30} | {reg_metrics['Mean_R2']:>8.4f} |")
    print("=" * 84 + "\n")


# ==============================================================================
# INFERENCE WRAPPER
# ==============================================================================

def _round(v: Optional[float], nd: int = 2) -> Optional[float]:
    if v is None or (isinstance(v, float) and (math.isinf(v) or math.isnan(v))):
        return None
    return round(float(v), nd)


class JouleScanPredictor:
    """
    predict(): rule-based decision for one defect (+ ML surrogate estimates).
    predict_batch(): decisions for many defects + the building retrofit plan (C6).
    """

    def __init__(
        self,
        excel_path: str = DEFAULT_EXCEL,
        priority_pipeline: Optional[Pipeline] = None,
        severity_pipeline: Optional[Pipeline] = None,
        regressor_pipeline: Optional[Pipeline] = None,
        catalog: Optional[List[jp.Product]] = None,
        use_ml: bool = True,
        access_overhead: float = jp.ACCESS_OVERHEAD,
        escalation: float = jp.TARIFF_ESCALATION,
        discount: float = jp.DISCOUNT_RATE,
    ):
        self.excel_path = excel_path
        self.catalog = catalog if catalog is not None else jp.load_catalog()
        self.access_overhead = access_overhead
        self.escalation = escalation
        self.discount = discount
        self.priority_pipeline = priority_pipeline
        self.severity_pipeline = severity_pipeline
        self.regressor_pipeline = regressor_pipeline
        if use_ml and None in (priority_pipeline, severity_pipeline, regressor_pipeline):
            results = train_and_evaluate(excel_path=self.excel_path, verbose=False)
            self.priority_pipeline = results["priority_pipeline"]
            self.severity_pipeline = results["severity_pipeline"]
            self.regressor_pipeline = results["regressor_pipeline"]

    @property
    def has_ml(self) -> bool:
        return None not in (self.priority_pipeline, self.severity_pipeline, self.regressor_pipeline)

    # ------------------------------------------------------------------ inputs
    @staticmethod
    def _normalize_input(raw_input: Dict[str, Any]) -> Dict[str, Any]:
        """
        Accepts snake_case / PascalCase keys. Anomaly_Type is required and must
        be one of the 7 defect classes. Scan inputs: T_surface_defect_C,
        T_surface_sound_C, T_outside_scan_C, Wind_scan_m_s, T_sky_C (or
        IR_horizontal_W_m2), Hours_after_sunset, Wet_surface; T_inside_BMS_C is
        the indoor temperature during the scan. If U_measured is omitted it is
        estimated from the scan (joulescan_physics.estimate_u_from_scan); if the
        scan is omitted it is simulated from U_measured at DEFAULT_SCAN_NIGHT.
        The energy climate comes from the weather file: Schedule ('office' or
        '24x7'; default from Annual_Cooling_Hrs, >= 6,000 h means 24x7),
        setpoint T_inside_BMS_C, and City (a key of
        joulescan_physics.CLIMATES, default Mumbai). Delta_T_C, cooling hours,
        humidity and solar are then the weather-file values for the surface.
        """
        cleaned = {k.strip().replace(" ", "_").lower(): v for k, v in raw_input.items()}

        def get(names: List[str], default: Any = None) -> Any:
            for n in names:
                if n.lower() in cleaned and cleaned[n.lower()] is not None:
                    return cleaned[n.lower()]
            return default

        anomaly_type = get(["Anomaly_Type", "defect_type", "category", "type"])
        if anomaly_type is None:
            raise ValueError(f"Anomaly_Type is required. Valid types: {', '.join(jp.DEFECT_CLASSES)}")
        anomaly_type = str(anomaly_type).strip()
        if anomaly_type not in jp.DEFECT_CLASSES:
            raise ValueError(
                f"Unknown defect type {anomaly_type!r}. Valid types: {', '.join(jp.DEFECT_CLASSES)}"
            )

        t_inside = float(get(["T_inside_BMS_C", "t_inside", "t_bms"], 24.0))
        u_spec = float(get(["U_specified_W_m2K", "u_specified", "u_spec"], 2.0))
        u_meas_raw = get(["U_measured_W_m2K", "u_measured", "u_meas", "u_degraded", "degradedU"])
        orientation = str(get(["Orientation", "facade_orientation", "facing"], "North"))

        # --- scan ---
        t_def_raw = get(["T_surface_defect_C", "t_defect"])
        t_snd_raw = get(["T_surface_sound_C", "t_sound"])
        has_scan = t_def_raw is not None and t_snd_raw is not None
        night = DEFAULT_SCAN_NIGHT
        t_out = float(get(["T_outside_scan_C", "t_outside", "t_out"], night["tOut"]))
        wind = float(get(["Wind_scan_m_s", "wind"], night["wind"]))
        ir = get(["IR_horizontal_W_m2", "horizontal_ir"])
        t_sky_raw = get(["T_sky_C", "t_sky"])
        if t_sky_raw is not None:
            t_sky = float(t_sky_raw)
        elif ir is not None or get(["T_outside_scan_C", "t_outside", "t_out"]) is not None:
            t_sky = jp.sky_temperature_c(t_out, float(ir) if ir is not None else None)   # EPW IR or Swinbank
        else:
            t_sky = night["tSky"]
        hrs = float(get(["Hours_after_sunset", "hours_after_sunset"], night["hrsAfterSunset"]))
        wet = bool(get(["Wet_surface", "wet"], False))
        if not has_scan and u_meas_raw is None:
            raise ValueError("Give U_measured_W_m2K or a scan (T_surface_defect_C and T_surface_sound_C).")
        if has_scan:
            t_def, t_snd = float(t_def_raw), float(t_snd_raw)
            scan_source = "drone scan"
        else:
            f_sky = jp.sky_view_factor(orientation)
            args_ = (t_inside, t_out, t_sky, wind, f_sky)
            t_snd = jp.forward_surface_temperature(u_spec, *args_)
            t_def = jp.forward_surface_temperature(float(u_meas_raw), *args_)
            scan_source = "simulated (no scan given)"
        scan = jp.estimate_u_from_scan(u_spec, t_def, t_snd, t_inside, t_out, t_sky, wind, orientation, hrs, wet)
        if u_meas_raw is not None:
            u_meas = float(u_meas_raw)
            u_meas_source = "measured"
        elif scan["u_estimate"] is not None and scan["u_estimate"] > 0:
            u_meas = scan["u_estimate"]
            u_meas_source = "drone scan (conductance-ratio method)"
        else:
            raise ValueError("U could not be estimated from this scan (no measurable heat flow); give U_measured_W_m2K.")

        city = str(get(["City", "climate"], "Mumbai"))
        if city not in jp.CLIMATES:
            raise ValueError(f"Unknown city {city!r}. Valid cities: {', '.join(jp.CLIMATES)}")
        hum_scale, solar_scale = jp.CLIMATES[city]
        hours_raw = get(["Annual_Cooling_Hrs", "cooling_hrs", "hours"])
        schedule = str(get(["Schedule", "schedule"],
                           "24x7" if hours_raw is not None and float(hours_raw) >= 6000 else jp.DEFAULT_SCHEDULE))
        if schedule not in jp.SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Valid: {', '.join(jp.SCHEDULES)}")
        clim = jp.defect_climate(anomaly_type, orientation, schedule, t_inside, hum_scale, solar_scale)

        return {
            "Anomaly_Type": anomaly_type,
            "Orientation": orientation,
            "Floor_Level": int(get(["Floor_Level", "floor"], 5)),
            "T_inside_BMS_C": t_inside,
            "T_surface_defect_C": t_def,
            "T_surface_sound_C": t_snd,
            "T_outside_scan_C": t_out,
            "Wind_scan_m_s": wind,
            "T_sky_C": t_sky,
            "Hours_after_sunset": hrs,
            "_scan": scan,
            "_scan_source": scan_source,
            "Delta_T_C": clim.delta_t,
            "Defect_Area_m2": float(get(["Defect_Area_m2", "area_m2", "area"], 100.0)),
            "U_specified_W_m2K": u_spec,
            "U_measured_W_m2K": u_meas,
            "Chiller_COP": float(get(["Chiller_COP", "cop"], 2.8)),
            "Annual_Cooling_Hrs": clim.cooling_hours,
            "Grid_Tariff_INR_kWh": float(get(["Grid_Tariff_INR_kWh", "tariff"], jp.TARIFFS[jp.DEFAULT_UTILITY]["rate"])),
            "Humidity_Delta_g_kg": clim.humidity_delta,
            "Solar_Irradiance_kWh_m2_yr": clim.solar_irradiance,
            "_city": city,
            "_schedule": schedule,
            "_u_measured_source": u_meas_source,
            "_id": str(get(["id", "Anomaly_ID"], "")),
        }

    @staticmethod
    def _to_defect(row: Dict[str, Any]) -> jp.Defect:
        return jp.Defect(
            id=row["_id"],
            defect_type=row["Anomaly_Type"],
            area_m2=row["Defect_Area_m2"],
            u_specified=row["U_specified_W_m2K"],
            u_measured=row["U_measured_W_m2K"],
            delta_t=row["Delta_T_C"],
            cooling_hours=row["Annual_Cooling_Hrs"],
            cop=row["Chiller_COP"],
            tariff=row["Grid_Tariff_INR_kWh"],
            orientation=row["Orientation"],
            floor=row["Floor_Level"],
            humidity_delta=row["Humidity_Delta_g_kg"],
            solar_irradiance=row["Solar_Irradiance_kWh_m2_yr"],
        )

    def _ml_estimates(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not self.has_ml:
            return None
        df = pd.DataFrame([{k: row[k] for k in ALL_INPUT_FEATURES}])
        reg = self.regressor_pipeline.predict(df)[0]
        return {
            "note": "Surrogate ML estimates trained on synthetic data. Not used for displayed numbers.",
            "Retrofit_Priority": str(self.priority_pipeline.predict(df)[0]),
            "Severity": str(self.severity_pipeline.predict(df)[0]),
            **{t: _round(v) for t, v in zip(REGRESSION_TARGETS, reg)},
        }

    def _decide(self, row: Dict[str, Any]) -> jp.RetrofitDecision:
        return jp.choose_product(
            self._to_defect(row), self.catalog, self.access_overhead, self.escalation, self.discount
        )

    # ----------------------------------------------------------------- outputs
    def _format(self, row: Dict[str, Any], dec: jp.RetrofitDecision) -> Dict[str, Any]:
        q, c = dec.quantification, dec.chosen
        return {
            "Status": "Success",
            "Input_Summary": {
                "Anomaly_Type": row["Anomaly_Type"],
                "Orientation": row["Orientation"],
                "Defect_Area_m2": row["Defect_Area_m2"],
                "Delta_T_C": row["Delta_T_C"],
                "U_specified_W_m2K": row["U_specified_W_m2K"],
                "U_measured_W_m2K": _round(row["U_measured_W_m2K"], 3),
                "U_measured_source": row["_u_measured_source"],
                "U_confidence": row["_scan"]["confidence"] if row["_u_measured_source"].startswith("drone") else "measured",
                "City": row["_city"],
                "Schedule": row["_schedule"],
                "Effective_Delta_T_C": _round(row["Delta_T_C"], 2),
                "Cooling_Hours": row["Annual_Cooling_Hrs"],
                "Humidity_Delta_g_kg": row["Humidity_Delta_g_kg"],
                "Solar_Irradiance_kWh_m2_yr": _round(row["Solar_Irradiance_kWh_m2_yr"], 0),
            },
            # Rule-based (joulescan_physics.py): the numbers to show users.
            "Predictions": {
                "Retrofit_Priority": dec.priority,
                "Severity": q.severity,
                "Extra_Heat_Gain_kW": _round(q.heat_gain_kw, 3),
                "Latent_Heat_Gain_kW": _round(q.latent_kw, 3),
                "Annual_Energy_Waste_kWh": _round(q.annual_kwh_waste, 0),
                "Annual_Waste_Cost_INR": _round(q.annual_inr_waste, 0),
                "Annual_Energy_Saved_kWh": _round(c.kwh_saved, 0),
                "Solar_Heat_Saved_kWh_th": _round(c.solar_heat_saved_kwh, 0),
                "Annual_Savings_INR": _round(c.inr_saved, 0),
                "Payback_Period_Months": _round(c.payback_months, 1),
                "NPV_5Yr_INR": _round(c.npv_5, 0),
                "NPV_Life_INR": _round(c.npv_life, 0),
                "BRSR_CO2e_Reduction_t_yr": _round(c.co2_saved_t, 2),
                "Not_Economic": dec.not_economic,
            },
            "Recommended_Retrofit": {
                "Product_ID": c.product_id,
                "Product_Name": c.product_name,
                "Brand": c.brand,
                "Category": c.category,
                "Installed_Cost_INR_m2": _round(c.cost_per_m2, 0),
                "Access_Overhead": c.access_overhead,
                "Total_Estimated_Retrofit_Cost_INR": _round(c.capex, 0),
                "Post_Retrofit_U_W_m2K": _round(c.u_post, 3),
                "Expected_Lifespan_Years": c.life_years,
            },
            "Alternatives": [
                {
                    "Rank": i + 1,
                    "Product_ID": e.product_id,
                    "Product_Name": e.product_name,
                    "Brand": e.brand,
                    "Capex_INR": _round(e.capex, 0),
                    "Annual_Savings_INR": _round(e.inr_saved, 0),
                    "Payback_Months": _round(e.payback_months, 1),
                    "NPV_5Yr_INR": _round(e.npv_5, 0),
                    "NPV_Life_INR": _round(e.npv_life, 0),
                    "Economic": e.economic,
                }
                for i, e in enumerate(dec.ranked)
            ],
            "Financial_Metrics": {
                "Payback_Years": _round(c.payback_months / 12.0, 2),
                "Estimated_CapEx_INR": _round(c.capex, 0),
                "NPV_5Yr_INR": _round(c.npv_5, 0),
                "NPV_Life_INR": _round(c.npv_life, 0),
                "Tariff_Escalation": self.escalation,
                "Discount_Rate": self.discount,
            },
            "Scan": {
                "Source": row["_scan_source"],
                "Spot": row["_scan"]["spot"],
                "Contrast_K": _round(row["_scan"]["contrast_k"], 2),
                "U_scan_estimate": _round(row["_scan"]["u_estimate"], 3),
                "U_scan_sigma": _round(row["_scan"]["u_estimate_sigma"], 3),
                "U_flux_ratio": _round(row["_scan"]["u_ratio"], 3),
                "U_absolute": _round(row["_scan"]["u_absolute"], 3),
                "Confidence": row["_scan"]["confidence"],
                "Warnings": [w["message"] for w in row["_scan"]["warnings"]],
            },
            "ml_estimates": self._ml_estimates(row),
        }

    def predict(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """One defect: rule-based numbers + ranked alternatives (+ ML estimates)."""
        row = self._normalize_input(input_data)
        return self._format(row, self._decide(row))

    def predict_batch(self, inputs: List[Dict[str, Any]], budget: Optional[float] = None) -> Dict[str, Any]:
        """Many defects in one building: per-defect results + the C6 building plan."""
        rows = [self._normalize_input(i) for i in inputs]
        decisions = [self._decide(r) for r in rows]
        for i, d in enumerate(decisions):
            if not d.defect.id:
                d.defect.id = f"D{i + 1:02d}"
        return {
            "predictions": [self._format(r, d) for r, d in zip(rows, decisions)],
            "building_plan": jp.building_plan(decisions, budget, self.escalation, self.discount),
        }

    def save_models(self, export_dir: str = "models") -> None:
        if not self.has_ml:
            raise RuntimeError("No trained models to save.")
        os.makedirs(export_dir, exist_ok=True)
        joblib.dump(self.priority_pipeline, os.path.join(export_dir, "joulescan_priority_classifier.joblib"))
        joblib.dump(self.severity_pipeline, os.path.join(export_dir, "joulescan_severity_classifier.joblib"))
        joblib.dump(self.regressor_pipeline, os.path.join(export_dir, "joulescan_impact_regressor.joblib"))
        print(f"[+] Model artifacts saved to: {export_dir}")


# ==============================================================================
# HANDOVER DEMO
# ==============================================================================

HANDOVER_SCENARIOS = [
    {
        "Scenario_Name": "Scenario 1: Entrance air infiltration (24/7 data centre)",
        "Input": {
            "Anomaly_Type": "Air Infiltration",
            "Orientation": "Entrance",
            "Floor_Level": 0,
            "T_inside_BMS_C": 23.0,
            "Defect_Area_m2": 35.0,
            "U_specified_W_m2K": 1.5,
            "U_measured_W_m2K": 4.0,
            "Chiller_COP": 2.8,
            "Schedule": "24x7",
            "Grid_Tariff_INR_kWh": 14.53,
        },
    },
    {
        "Scenario_Name": "Scenario 2: North window seal (Navi Mumbai IT office)",
        "Input": {
            "Anomaly_Type": "Window Seal",
            "Orientation": "North",
            "Floor_Level": 8,
            "T_inside_BMS_C": 23.0,
            "Defect_Area_m2": 180.0,
            "U_specified_W_m2K": 2.8,
            "U_measured_W_m2K": 4.5,
            "Chiller_COP": 2.8,
            "Schedule": "office",
            "Grid_Tariff_INR_kWh": 14.53,
        },
    },
    {
        "Scenario_Name": "Scenario 3: Spandrel insulation gap (Pune IT office, U from a drone scan; true U 1.4)",
        "Input": {
            "Anomaly_Type": "Insulation Gap",
            "Orientation": "West",
            "Floor_Level": 3,
            "T_inside_BMS_C": 24.0,
            "T_surface_defect_C": 13.35,
            "T_surface_sound_C": 12.37,
            "T_outside_scan_C": 15.8,
            "Wind_scan_m_s": 0.0,
            "T_sky_C": -0.79,
            "Hours_after_sunset": 8.2,
            "Defect_Area_m2": 150.0,
            "U_specified_W_m2K": 0.6,
            "Chiller_COP": 2.8,
            "Schedule": "office",
            "Grid_Tariff_INR_kWh": 14.53,
            "City": "Pune",
        },
    },
    {
        "Scenario_Name": "Scenario 4: West glazing, solar film (Pune hotel)",
        "Input": {
            "Anomaly_Type": "Glazing Degradation",
            "Orientation": "West",
            "Floor_Level": 6,
            "T_inside_BMS_C": 23.0,
            "Defect_Area_m2": 260.0,
            "U_specified_W_m2K": 2.4,
            "U_measured_W_m2K": 3.3,
            "Chiller_COP": 2.8,
            "Schedule": "24x7",
            "Grid_Tariff_INR_kWh": 14.53,
            "City": "Pune",
        },
    },
]


def run_handover_test(predictor: JouleScanPredictor) -> None:
    print("=" * 84)
    print("      JOULESCAN PREDICTOR: HANDOVER DEMO")
    print("=" * 84)
    for sc in HANDOVER_SCENARIOS:
        print(f"\n>>> [{sc['Scenario_Name']}]")
        res = predictor.predict(sc["Input"])
        json.dumps(res)  # must be JSON-serialisable
        p, r = res["Predictions"], res["Recommended_Retrofit"]
        print(f"  * Priority / Severity   : {p['Retrofit_Priority']} | {p['Severity']}")
        print(f"  * Heat gain             : {p['Extra_Heat_Gain_kW']} kW (waste {p['Annual_Energy_Waste_kWh']:,.0f} kWh/yr, Rs {p['Annual_Waste_Cost_INR']:,.0f}/yr)")
        sc = res["Scan"]
        print(f"  * Scan                  : {sc['Spot']} spot ({sc['Contrast_K']:+.2f} K, {sc['Source']}); U from scan {sc['U_scan_estimate']} +/- {sc['U_scan_sigma']} "
              f"(U used: {res['Input_Summary']['U_measured_W_m2K']}, {res['Input_Summary']['U_measured_source']}); confidence {sc['Confidence']}, {len(sc['Warnings'])} warning(s)")
        print(f"  * Chosen product        : {r['Product_Name']} ({r['Brand']})")
        print(f"  * Capex                 : Rs {r['Total_Estimated_Retrofit_Cost_INR']:,.0f} (Rs {r['Installed_Cost_INR_m2']:,.0f}/m2 + {r['Access_Overhead']:.0%} access)")
        print(f"  * Savings               : Rs {p['Annual_Savings_INR']:,.0f}/yr -> payback {p['Payback_Period_Months']} months")
        print(f"  * NPV (5 yr / life)     : Rs {p['NPV_5Yr_INR']:,.0f} / Rs {p['NPV_Life_INR']:,.0f}{'  [NOT ECONOMIC]' if p['Not_Economic'] else ''}")
        print(f"  * CO2 avoided           : {p['BRSR_CO2e_Reduction_t_yr']} t/yr")
        print(f"  * Alternatives ranked   : " + ", ".join(
            f"{a['Product_Name'][:28]} ({a['Payback_Months']} mo)" for a in res["Alternatives"][:4]))
        if res["ml_estimates"]:
            m = res["ml_estimates"]
            print(f"  * ML surrogate says     : {m['Retrofit_Priority']} / {m['Severity']}, payback ~{m['Payback_Period_Months']} mo (not used)")

    batch = predictor.predict_batch([s["Input"] for s in HANDOVER_SCENARIOS])
    t = batch["building_plan"]["totals"]
    print(f"\n  Building plan for the {len(HANDOVER_SCENARIOS)} scenarios:")
    for row in batch["building_plan"]["rows"]:
        print(f"    #{row['rank']} {row['defect_type']:<18} {row['product'][:36]:<36} {row['payback_months']:.1f} mo  cum capex Rs {row['cumulative_capex']:,.0f}")
    print(f"    Recommended package: capex Rs {t['capex']:,.0f}, Rs {t['annual_savings']:,.0f}/yr, payback {t['payback_months']:.1f} mo, NPV5 Rs {t['npv_5']:,.0f}")
    print("=" * 84 + "\n")


if __name__ == "__main__":
    print(f"[*] Reading dataset: {DEFAULT_EXCEL}")
    res = train_and_evaluate(excel_path=DEFAULT_EXCEL, verbose=True)
    predictor = JouleScanPredictor(
        priority_pipeline=res["priority_pipeline"],
        severity_pipeline=res["severity_pipeline"],
        regressor_pipeline=res["regressor_pipeline"],
        catalog=res["catalog"],
    )
    run_handover_test(predictor)
