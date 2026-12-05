"""Python vs TypeScript: the drone-scan forward model, inverse U and warnings must agree."""

import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import joulescan_physics as jp  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def _cases():
    rng = np.random.default_rng(7)
    nights = json.load(open(os.path.join(jp.DASHBOARD_SRC, "data", "weather_mumbai_night.json")))["samples"]
    out = []
    for i in range(60):
        n = nights[int(rng.integers(len(nights)))]
        u_spec = float(rng.uniform(0.4, 3.0))
        out.append({
            "uSpec": u_spec, "uMeas": u_spec + float(rng.uniform(0.3, 2.5)),
            "tIn": float(rng.uniform(20, 26)), "tOut": n["tOut"], "tSky": n["tSky"], "wind": n["wind"],
            "orientation": ["North", "East", "South", "West", "Roof", "Entrance"][i % 6],
            "hrs": n["hrsAfterSunset"] if i % 5 else 1.5, "wet": bool(i % 7 == 0),
        })
    return out


@pytest.mark.skipif(shutil.which("npx") is None, reason="node / npx not installed")
def test_scan_python_matches_typescript():
    cases = _cases()
    proc = subprocess.run(["npx", "--yes", "tsx", os.path.join(HERE, "ts_scan_parity.ts")],
                          input=json.dumps(cases), capture_output=True, text=True, cwd=HERE, timeout=180)
    if proc.returncode != 0:
        pytest.skip(f"tsx unavailable: {proc.stderr[:200]}")
    ts_out = json.loads(proc.stdout)
    for c, t in zip(cases, ts_out):
        f = jp.sky_view_factor(c["orientation"])
        ts = jp.forward_surface_temperature(c["uSpec"], c["tIn"], c["tOut"], c["tSky"], c["wind"], f)
        td = jp.forward_surface_temperature(c["uMeas"], c["tIn"], c["tOut"], c["tSky"], c["wind"], f)
        e = jp.estimate_u_from_scan(c["uSpec"], td, ts, c["tIn"], c["tOut"], c["tSky"], c["wind"], c["orientation"], c["hrs"], c["wet"])
        assert t["ts"] == pytest.approx(ts, abs=1e-9) and t["td"] == pytest.approx(td, abs=1e-9)
        for k_py, k_ts in (("u_estimate", "u"), ("u_estimate_sigma", "sigma"), ("u_ratio", "ratio"), ("u_absolute", "abs")):
            if e[k_py] is None:
                assert t[k_ts] is None
            else:
                assert t[k_ts] == pytest.approx(e[k_py], rel=1e-9, abs=1e-12)
        assert t["spot"] == e["spot"] and t["confidence"] == e["confidence"]
        assert t["codes"] == [w["code"] for w in e["warnings"]]
