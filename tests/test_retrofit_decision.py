"""C8 worked example and the Part C decision rules."""

import math
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joulescan_physics as jp  # noqa: E402
from joulescan_inference import JouleScanPredictor  # noqa: E402

NORTH_WINDOW = jp.Defect(
    id="C8",
    defect_type="Window Seal",
    area_m2=180.0,
    u_specified=2.8,
    u_measured=4.5,
    delta_t=19.0,
    cooling_hours=3000.0,
    cop=3.5,
    tariff=11.0,
    orientation="North",
    humidity_delta=0.0,  # C8 is the conduction-only worked example (dry air, no latent load)
)


@pytest.fixture(scope="module")
def catalog():
    return jp.load_catalog()


def test_catalog_has_38_products_in_7_classes(catalog):
    assert len(catalog) == 38
    assert {p.defect_class for p in catalog} == set(jp.DEFECT_CLASSES)


def test_c8_quantification():
    q = jp.quantify_defect(NORTH_WINDOW)
    assert q.heat_gain_kw == pytest.approx(5.814)
    assert q.annual_kwh_waste == pytest.approx(4983.43, abs=0.01)
    assert q.annual_inr_waste == pytest.approx(54817.7, abs=0.1)
    assert q.severity == "Medium"  # 2.5 <= 5.814 < 6


def test_c8_chosen_product_has_minimum_payback(catalog):
    dec = jp.choose_product(NORTH_WINDOW, catalog)
    window_seal = [p for p in catalog if p.defect_class == "Window Seal"]
    evals = [jp.evaluate_product(NORTH_WINDOW, p) for p in window_seal]
    assert len(dec.ranked) == len(window_seal)

    # Every candidate follows the C3 formulas.
    for e, p in zip(evals, window_seal):
        u_post = max(0.9 * 2.8, 4.5 - p.achievable_u_reduction)
        q_saved = (4.5 - u_post) * 180 * 19 / 1000
        inr = q_saved * 3000 / 3.5 * 11
        capex = p.cost_per_m2 * 180 * 1.25
        assert e.u_post == pytest.approx(u_post)
        assert e.inr_saved == pytest.approx(inr)
        assert e.capex == pytest.approx(capex)
        assert e.payback_months == pytest.approx(capex / inr * 12)

    economic = [e for e in evals if e.npv_life > 0]
    assert economic, "at least one window seal product should be economic"
    assert not dec.not_economic
    assert dec.chosen.payback_months == pytest.approx(min(e.payback_months for e in economic))
    assert dec.priority == jp.priority_from_payback(dec.chosen.payback_months)
    # ranked list is sorted by payback
    paybacks = [e.payback_months for e in dec.ranked]
    assert paybacks == sorted(paybacks)


def test_npv_is_escalated_and_discounted():
    # 1 year, savings 100, no escalation in year 1, 8% discount
    assert jp.npv(0, 100, 1) == pytest.approx(100 / 1.08)
    expected = -1000 + sum(300 * 1.05 ** (t - 1) / 1.08 ** t for t in range(1, 6))
    assert jp.npv(1000, 300, 5) == pytest.approx(expected)


def test_priority_and_severity_thresholds():
    assert jp.priority_from_payback(11.9) == jp.PRIORITY_P1
    assert jp.priority_from_payback(12.0) == jp.PRIORITY_P2
    assert jp.priority_from_payback(24.0) == jp.PRIORITY_P2
    assert jp.priority_from_payback(24.1) == jp.PRIORITY_P3
    assert jp.priority_from_payback(math.inf) == jp.PRIORITY_P3
    assert jp.severity_from_heat_gain(6.0) == "High"
    assert jp.severity_from_heat_gain(2.5) == "Medium"
    assert jp.severity_from_heat_gain(2.49) == "Low"


def test_not_economic_flag_when_no_product_pays_back(catalog):
    tiny = jp.Defect(id="X", defect_type="Glazing Degradation", area_m2=100, u_specified=2.2,
                     u_measured=2.3, delta_t=5, cooling_hours=1000, cop=4.0, tariff=8.0)
    dec = jp.choose_product(tiny, catalog)
    assert dec.not_economic
    assert dec.chosen is dec.ranked[0]


def test_unknown_defect_type_raises(catalog):
    bad = jp.Defect(id="X", defect_type="Duct Flange", area_m2=12, u_specified=4.0,
                    u_measured=5.0, delta_t=18, cooling_hours=3000, cop=3.5, tariff=11)
    with pytest.raises(ValueError, match="Valid types"):
        jp.choose_product(bad, catalog)
    with pytest.raises(ValueError, match="Valid types"):
        JouleScanPredictor(use_ml=False).predict({"Anomaly_Type": "Duct Flange"})


def test_predict_output_is_self_consistent():
    res = JouleScanPredictor(use_ml=False).predict(
        {
            "Anomaly_Type": "Window Seal",
            "Defect_Area_m2": 180,
            "U_specified_W_m2K": 2.8,
            "U_measured_W_m2K": 4.5,
            "Delta_T_C": 19,
            "Chiller_COP": 3.5,
            "Annual_Cooling_Hrs": 3000,
            "Grid_Tariff_INR_kWh": 11,
        }
    )
    p = res["Predictions"]
    capex = res["Recommended_Retrofit"]["Total_Estimated_Retrofit_Cost_INR"]
    assert p["Payback_Period_Months"] == pytest.approx(capex / p["Annual_Savings_INR"] * 12, abs=0.1)
    assert res["Financial_Metrics"]["Estimated_CapEx_INR"] == capex


def test_building_plan_ranks_by_payback_and_respects_budget(catalog):
    decisions = jp.dashboard_decisions()
    plan = jp.building_plan(decisions)
    paybacks = [r["payback_months"] for r in plan["rows"]]
    assert paybacks == sorted(paybacks)
    assert plan["all_totals"]["capex"] == pytest.approx(sum(d.chosen.capex for d in decisions))
    t = plan["totals"]
    assert t["npv_5"] == pytest.approx(jp.npv(t["capex"], t["annual_savings"], 5))

    first_two = sum(r["capex"] for r in plan["rows"][:2])
    budget_plan = jp.building_plan(decisions, budget=first_two)
    assert [r["in_plan"] for r in budget_plan["rows"]][:3] == [True, True, False]
    assert budget_plan["totals"]["capex"] == pytest.approx(first_two)


# ------------------------------------------------------------------------------
# Latent load of air leaks and solar gain
# ------------------------------------------------------------------------------

def test_latent_load_adds_to_leak_classes_only(catalog):
    humid = jp.Defect(**{**NORTH_WINDOW.__dict__, "humidity_delta": 8.0})
    q = jp.quantify_defect(humid)
    latent = 1.7 * 180 * (3.01 / 1.23) * 8.0 / 1000
    assert q.sensible_kw == pytest.approx(5.814)
    assert q.latent_kw == pytest.approx(latent)
    assert q.heat_gain_kw == pytest.approx(5.814 + latent)
    dsc = jp.choose_product(humid, catalog)
    e = dsc.chosen
    du_saved = 4.5 - e.u_post
    expected = (du_saved * 180 * 19 / 1000 + du_saved * 180 * (3.01 / 1.23) * 8 / 1000) * 3000 / 3.5 * 11
    assert e.inr_saved == pytest.approx(expected)
    assert e.solar_heat_saved_kwh == 0.0
    # A wall defect gets no latent load even in humid air.
    wall = jp.Defect(**{**humid.__dict__, "defect_type": "Insulation Gap", "u_specified": 0.6, "u_measured": 1.8})
    assert jp.quantify_defect(wall).latent_kw == 0.0


def test_solar_film_saving(catalog):
    west = jp.Defect(
        id="G", defect_type="Glazing Degradation", area_m2=320, u_specified=2.2, u_measured=3.45,
        delta_t=6.3, cooling_hours=2600, cop=2.8, tariff=13.5, orientation="West", solar_irradiance=665.0,
    )
    film = next(p for p in catalog if p.defect_class == "Glazing Degradation" and "Garware" in p.brand)
    e = jp.evaluate_product(west, film)
    solar_th = 320 * 665.0 * film.solar_improvement
    assert e.solar_heat_saved_kwh == pytest.approx(solar_th)
    u_post = max(0.9 * 2.2, 3.45 - film.achievable_u_reduction)
    kwh = (3.45 - u_post) * 320 * 6.3 / 1000 * 2600 / 2.8 + solar_th / 2.8
    assert e.kwh_saved == pytest.approx(kwh)
    assert e.capex == pytest.approx(film.cost_per_m2 * 320 * 1.25)   # facade: 25% access


def test_cool_roof_uses_sol_air_and_low_access(catalog):
    roof = jp.Defect(
        id="R", defect_type="Uninsulated Roof", area_m2=550, u_specified=0.9, u_measured=1.8,
        delta_t=22.3, cooling_hours=2600, cop=2.8, tariff=13.5, orientation="Roof", solar_irradiance=1255.0,
    )
    coat = next(p for p in catalog if p.defect_class == "Uninsulated Roof")
    e = jp.evaluate_product(roof, coat)
    assert e.solar_heat_saved_kwh == pytest.approx(550 * 1255.0 * coat.solar_improvement * e.u_post / 17)
    assert e.access_overhead == jp.LOW_ACCESS_OVERHEAD
    assert e.capex == pytest.approx(coat.cost_per_m2 * 550 * 1.05)


# ------------------------------------------------------------------------------
# Weather file
# ------------------------------------------------------------------------------

def test_weather_summary_schedules():
    w = jp.load_weather()
    assert w["schedules"]["office"]["hours"] == 2600
    assert w["schedules"]["24x7"]["hours"] == 8760
    assert "TMYx" in w["source"]["dataset"]


def test_effective_delta_t_by_surface():
    # glass and leaks see air temperature; walls and roof see sol-air
    air = jp.defect_climate("Window Seal", "North", "office", 24)
    north_wall = jp.defect_climate("Insulation Gap", "North", "office", 24)
    roof = jp.defect_climate("Uninsulated Roof", "Roof", "office", 24)
    assert 5.5 < air.delta_t < 7.0          # Mumbai office hours average ~30 C outdoors
    assert north_wall.delta_t > air.delta_t
    assert roof.delta_t > north_wall.delta_t
    assert 7.5 < air.humidity_delta < 9.5   # ~8.4 g/kg excess humidity
    assert air.cooling_hours == 2600
    w = jp.load_weather()["schedules"]["office"]
    assert roof.delta_t == pytest.approx(w["setpoints"]["24"]["degreeHours"]["Roof"] / 2600)


def test_setpoint_interpolation():
    lo = jp.defect_climate("Window Seal", "North", "office", 24)
    hi = jp.defect_climate("Window Seal", "North", "office", 25)
    mid = jp.defect_climate("Window Seal", "North", "office", 24.5)
    assert mid.delta_t == pytest.approx((lo.delta_t + hi.delta_t) / 2)
    assert hi.delta_t < lo.delta_t   # warmer setpoint, less heat gain


def test_unknown_schedule_raises():
    with pytest.raises(ValueError):
        jp.defect_climate("Window Seal", "North", "weekends", 24)


# ------------------------------------------------------------------------------
# Plan: recommended package and uncertainty band
# ------------------------------------------------------------------------------

def test_dashboard_plan_package_and_band():
    plan = jp.building_plan(jp.dashboard_decisions())
    t, a = plan["totals"], plan["all_totals"]
    pkg = [r for r in plan["rows"] if r["in_package"]]
    assert t["defects"] == len(pkg)
    assert all(r["payback_months"] <= jp.PACKAGE_MAX_MONTHS for r in pkg)
    assert t["capex"] == pytest.approx(sum(r["capex"] for r in pkg))
    assert a["defects"] == len(plan["rows"])
    assert t["payback_months"] <= a["payback_months"]
    assert t["payback_low"] == pytest.approx(t["payback_months"] / 1.2)
    assert t["payback_high"] == pytest.approx(t["payback_months"] / 0.8)
    first_two = {r["defect_type"] for r in plan["rows"][:2]}
    assert first_two == {"Air Infiltration", "Window Seal"}
    assert all(r["priority"] == jp.PRIORITY_P1 for r in plan["rows"][:2])


def test_assumptions_have_sources():
    assert len(jp.ASSUMPTIONS) >= 15
    assert all(x["item"] and x["value"] and x["source"] for x in jp.ASSUMPTIONS)


# ------------------------------------------------------------------------------
# Tariffs (MERC orders)
# ------------------------------------------------------------------------------

def test_default_tariff_is_cited_msedcl_ht2():
    b = jp.load_building_defaults()
    t = jp.TARIFFS[jp.DEFAULT_UTILITY]
    assert b["utility"] == jp.DEFAULT_UTILITY
    assert b["electricityTariff"] == t["rate"]
    assert t["rate"] == pytest.approx(t["energy"] + t["wheeling"])


def test_tariffs_match_engine_ts():
    ts = jp.parse_ts_export(jp.ENGINE_TS, "TARIFFS", opener="{")
    assert {k: v["rate"] for k, v in ts.items()} == {k: v["rate"] for k, v in jp.TARIFFS.items()}


# ------------------------------------------------------------------------------
# Drone scan: forward model, inverse U, warnings
# ------------------------------------------------------------------------------

GOOD_NIGHT = dict(t_in=24.0, t_out=15.8, t_sky=-0.79, wind=0.0, hrs=8.2)   # pilot scan night (Jan)


def _scan(u_spec, u_meas, t_in, t_out, t_sky, wind, orientation="North"):
    f = jp.sky_view_factor(orientation)
    ts = jp.forward_surface_temperature(u_spec, t_in, t_out, t_sky, wind, f)
    td = jp.forward_surface_temperature(u_meas, t_in, t_out, t_sky, wind, f)
    return td, ts


def test_forward_model_satisfies_energy_balance():
    td, _ = _scan(1.0, 2.5, 24, 29, 18, 2)
    q_out = jp.outer_surface_heat_flux(td, 29, 18, 2, 0.5)
    assert q_out == pytest.approx(jp.inner_conductance(2.5) * (td - 24), abs=1e-6)


def test_cooled_building_defect_is_cold_spot():
    # warm humid night, outdoor environment warmer than the cooled interior
    td, ts = _scan(1.0, 2.5, 24, 30, jp.sky_temperature_c(30, 420), 1.5)
    assert td < ts
    e = jp.estimate_u_from_scan(1.0, td, ts, 24, 30, jp.sky_temperature_c(30, 420), 1.5, "North", 5)
    assert e["spot"] == "cold" and e["heat_flow"] == "inward"


def test_cool_night_defect_is_warm_spot():
    td, ts = _scan(1.0, 2.5, 24, 16, 0, 0.5)
    assert td > ts
    assert jp.estimate_u_from_scan(1.0, td, ts, 24, 16, 0, 0.5, "North", 6)["spot"] == "warm"


@pytest.mark.parametrize("u_spec,u_meas,orientation", [(2.8, 4.5, "North"), (0.6, 3.0, "West"), (0.9, 1.8, "Roof"), (1.5, 4.2, "Entrance")])
def test_ratio_method_recovers_u_in_good_conditions(u_spec, u_meas, orientation):
    n = GOOD_NIGHT
    td, ts = _scan(u_spec, u_meas, n["t_in"], n["t_out"], n["t_sky"], n["wind"], orientation)
    e = jp.estimate_u_from_scan(u_spec, td, ts, n["t_in"], n["t_out"], n["t_sky"], n["wind"], orientation, n["hrs"])
    assert e["u_estimate"] == pytest.approx(u_meas, rel=0.10)          # conductance ratio (used)
    assert e["u_ratio_corrected"] == pytest.approx(u_meas, rel=1e-6)   # exact under the model
    assert e["u_ratio"] == pytest.approx(u_meas, rel=0.20)             # textbook flux ratio: biased low at calm nights


def _codes(**kw):
    base = dict(t_in=24.0, t_out=10.0, wind_ms=1.0, orientation="North", hours_after_sunset=6.0, wet=False, contrast_k=2.0)
    base.update(kw)
    return {w["code"] for w in jp.scan_warnings(**base)}


def test_each_warning_fires_on_its_case():
    assert _codes() == set()
    assert _codes(t_out=20.0) == {"small_delta_t"}
    assert _codes(wind_ms=5.0) == {"high_wind"}
    assert _codes(orientation="West", hours_after_sunset=2.0) == {"too_soon_after_sunset"}
    assert _codes(orientation="North", hours_after_sunset=2.0) == set()   # north walls hold little solar heat
    assert _codes(wet=True) == {"wet_surface"}
    assert _codes(contrast_k=0.5) == {"undetectable"}


def test_weak_heat_flow_warning():
    # outdoor environment close to indoor: almost no heat flow through the sound wall
    td, ts = _scan(1.0, 2.5, 24, 24.5, 20, 1)
    e = jp.estimate_u_from_scan(1.0, td, ts, 24, 24.5, 20, 1, "North", 6)
    assert "weak_heat_flow" in {w["code"] for w in e["warnings"]}
    assert e["confidence"] == "low"


def test_hotspot_scans_reproduce_degraded_u():
    for h in jp.load_hotspots():
        sc = h["scan"]
        f = jp.sky_view_factor(h["facadeOrientation"])
        args = (sc["tInside"], sc["tOutside"], sc["tSky"], sc["windMs"], f)
        assert jp.forward_surface_temperature(h["degradedU"], *args) == pytest.approx(sc["tSurfaceDefect"], abs=0.006)
        assert jp.forward_surface_temperature(h["specifiedU"], *args) == pytest.approx(sc["tSurfaceSound"], abs=0.006)
        e = jp.estimate_u_from_scan(h["specifiedU"], sc["tSurfaceDefect"], sc["tSurfaceSound"], sc["tInside"],
                                    sc["tOutside"], sc["tSky"], sc["windMs"], h["facadeOrientation"], sc["hoursAfterSunset"])
        assert e["u_estimate"] == pytest.approx(h["degradedU"], rel=0.05)   # 0.01 K rounding only


def test_predictor_estimates_u_from_scan_when_missing():
    n = GOOD_NIGHT
    td, ts = _scan(0.6, 1.4, n["t_in"], n["t_out"], n["t_sky"], n["wind"], "West")
    res = JouleScanPredictor(use_ml=False).predict({
        "Anomaly_Type": "Insulation Gap", "Orientation": "West", "Defect_Area_m2": 150, "U_specified_W_m2K": 0.6,
        "T_inside_BMS_C": n["t_in"], "T_surface_defect_C": td, "T_surface_sound_C": ts, "T_outside_scan_C": n["t_out"],
        "T_sky_C": n["t_sky"], "Wind_scan_m_s": n["wind"], "Hours_after_sunset": n["hrs"],
    })
    assert res["Input_Summary"]["U_measured_source"].startswith("drone scan")
    assert res["Input_Summary"]["U_measured_W_m2K"] == pytest.approx(1.4, rel=0.01)
    assert res["Scan"]["Spot"] == "warm"
    with pytest.raises(ValueError):
        JouleScanPredictor(use_ml=False).predict({"Anomaly_Type": "Insulation Gap"})
