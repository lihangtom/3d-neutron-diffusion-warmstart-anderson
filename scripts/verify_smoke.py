"""Recheck archived power metrics, physical residuals, and matched timings."""
import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import tempfile
import os

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src"))
start = time.perf_counter()
with tempfile.TemporaryDirectory(prefix="neutron_smoke_") as cache:
    os.environ["NUMBA_CACHE_DIR"] = cache
    from runtime import np
    from iaea import IAEASolver, assembly_powers
    from iteration import residual, acceptance
    from gate3_solver import solve, Settings
    from paired import layout_means, compare
    def rows(name):
        with (root / "data" / (name + ".csv")).open(newline="", encoding="utf-8-sig") as file:
            return list(csv.DictReader(file))

    refs = rows("iaea_reference_power_anl11a1")
    assert len(refs) == 29 and next(r for r in refs if r["assembly_id"] == "33")["iqsbox_corrected"] == "0.6080"
    recorded = rows("iaea_assembled_power")
    print("Audited reference table and assembly keys", flush=True)
    benchmark = []
    for row in rows("iaea_corrected_metrics"):
        h = int(row["h_cm"])
        path = root / "data" / f"iaea_official_h{h}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == row["frozen_sha256"]
        with np.load(path) as z:
            x, f, active = z["inputs"], z["flux"], z["active"]
            k = float(z["keff"])
        engine = IAEASolver(x, active, h, "cpu")
        r = float(residual(engine, f, k))
        assert r < 1e-10
        power = assembly_powers(x, f, active, h)
        values = power[power > 0]
        ids = [int(ref["assembly_id"]) for ref in refs]
        metrics = {}
        for prefix, col in (("iqsbox", "iqsbox_corrected"), ("venture_coarse", f"venture_{h}cm_xy_{2*h}cm_z"),
                            ("venture_extrapolated", "venture_extrapolated")):
            q = np.array([float(ref[col]) for ref in refs])
            vals = np.array([power[i,j] for i,last in enumerate((8,8,8,7,7,6)) for j in range(i,last)])
            errors = np.abs(vals/q - 1)
            l2 = 100*np.linalg.norm(vals-q)/np.linalg.norm(q)
            np.testing.assert_allclose([l2,100*errors.max()], [float(row[prefix+"_l2_pct"]), float(row[prefix+"_max_pct"])], rtol=1e-12)
            metrics[prefix] = [float(l2), float(100*errors.max())]
        out = dict(h_cm=h, k=k, residual=r, power_errors_pct=metrics)
        if h == 10:
            start_field = np.stack((active, active)).astype(np.float64)
            candidate, kc, rc, work, _, _ = solve(engine,start_field,Settings(algorithm="aa",period=4,keep=7))
            verdict = acceptance(candidate,kc,x,f,k,rc)
            assert verdict["accepted"] == 1
            out["aa"] = {field: float(verdict[field]) for field in ("final_flux_l2","final_k_rel","final_residual","accepted")}
        benchmark.append(out)
    all_rows = {s: rows(s+"_timing") for s in ("blind","ood","iaea")}
    assert sum(map(len,all_rows.values())) == 5116
    assert all(int(row["accepted"])==1 and float(row["final_residual"])<=1e-8 for rs in all_rows.values() for row in rs)
    retiming = {}
    for backend in ("cpu","gpu"):
        data = [r for r in all_rows["blind"] if r["backend"]==backend]
        a = layout_means([r for r in data if r["method"]=="D2-AA-Matched"])
        b = layout_means([r for r in data if r["method"]=="B3-Fast"])
        retiming[backend] = compare(a,b)
        raw = next(r for r in rows("blind_paired") if (r["scope"],r["backend"],r["method"],r["baseline"])==("pooled",backend,"D2-AA-Matched","B3-Fast"))
        np.testing.assert_allclose(retiming[backend]["ratio"],float(raw["baseline_over_method"]),rtol=1e-12)
    print(json.dumps(dict(passed=True, iaea=benchmark, retiming=retiming, retained_requests=5116, elapsed_s=time.perf_counter()-start),indent=2))
