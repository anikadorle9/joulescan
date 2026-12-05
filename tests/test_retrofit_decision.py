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
    assert plan["totals"]["capex"] == pytest.approx(sum(d.chosen.capex for d in decisions))
    t = plan["totals"]
    assert t["npv_5"] == pytest.approx(jp.npv(t["capex"], t["annual_savings"], 5))

    first_two = sum(r["capex"] for r in plan["rows"][:2])
    budget_plan = jp.building_plan(decisions, budget=first_two)
    assert [r["in_plan"] for r in budget_plan["rows"]][:3] == [True, True, False]
    assert budget_plan["totals"]["capex"] == pytest.approx(first_two)
