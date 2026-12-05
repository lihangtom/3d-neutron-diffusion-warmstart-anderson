"""Recompute the staged timing progression from archived measurements, without running solvers."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean

DEVICES = ("cpu","gpu")
METHODS = ("B0","D2-Plain","UNet3D-Plain","B3-Fast","B1-AA-Fast","D2-AA-Matched","UNet3D-AA-Matched")
HYBRIDS = METHODS[-2:]
SEEDS = {"29101","29102","29103"}

def rows(path):
    with path.open(newline="",encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

def write(out,data):
    assert data
    with out.open("w",encoding="utf8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)

def layout_means(records, field, registry, name):
    samples=defaultdict(dict)
    for r in records:
        ref=registry[r["case_id"]]
        assert str(ref["family"])==r["family"]
        assert not r.get("parent_id") or r["parent_id"]==ref["parent_id"]
        assert r["accepted"]=="1" and float(r["final_residual"])<=1e-8, (name,r)
        key=(r["backend"],r["method"],ref["parent_id"],r.get("seed") or "0")
        assert r["rep"] not in samples[key], (name,key,r["rep"])
        samples[key][r["rep"]]=float(r[field])
    reduced=defaultdict(dict)
    for (device,method,parent,seed), vals in samples.items():
        reduced[device,method,parent][seed]=mean(vals.values())
    result=defaultdict(dict)
    for (device,method,parent),vals in reduced.items():
        assert set(vals) in ({"0"},SEEDS,{"28101"}),(name,method,vals)
        result[device,method][parent]=mean(vals.values())
    return result

def compare(m,b):
    common=sorted(m.keys() & b.keys())
    assert len(common)==len(m)==len(b), (len(m),len(b),len(common))
    reference=mean(b[k] for k in common)
    measured=mean(m[k] for k in common)
    delta=[b[k]-m[k] for k in common]
    return dict(n=len(common),reference_ms=reference,method_ms=measured,speedup=reference/measured,
                faster=sum(d>0 for d in delta),tied=sum(d==0 for d in delta),slower=sum(d<0 for d in delta))

def pick(group, parents):
    return {p: group[p] for p in parents}

def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    archive=args.inputs
    id_rows=json.loads((archive/"layout_identity.json").read_text(encoding="utf8"))
    history={r["case_id"]:r for r in id_rows if r["cohort"]=="historic"}
    new={r["case_id"]:r for r in id_rows if r["cohort"]=="blind64"}
    old_early=rows(archive/"historic_timing.csv")
    old_lu=rows(archive/"historic_lu.csv")
    inputs_confirm=rows(archive/"confirmation_timing.csv")
    inputs_arch=rows(archive/"architecture_retiming.csv")
    early=layout_means(old_early,"total_ms",history,"early")
    lu=layout_means(old_lu,"total_ms",history,"direct")
    confirm=layout_means(inputs_confirm,"deployable_ms",new,"confirmation")
    arch=layout_means(inputs_arch,"deployable_ms",new,"retiming")
    group_a=set(lu["cpu","Arnoldi/LU"])
    group_b=set(early["cpu","A"])
    group_c={r["parent_id"] for r in new.values()}
    assert group_a==set(lu["cpu","PI/LU"]) and len(group_a)==2
    assert len(group_b)==8 and group_b==set(early["gpu","A"])==set(early["cpu","C"])==set(early["gpu","C"])
    assert len(group_c)==64
    assert not (group_a|group_b)&group_c
    by_parent={r["parent_id"]:r for r in id_rows}
    c_macro={by_parent[p]["macro_id"] for p in group_c}
    audit=dict(overlap_A_C=sorted(group_a&group_c),overlap_B_C=sorted(group_b&group_c),
               overlap_A_B=sorted(group_a&group_b),
               macro_overlap_A_C=sorted({by_parent[p]["macro_id"] for p in group_a}&c_macro),
               macro_overlap_B_C=sorted({by_parent[p]["macro_id"] for p in group_b}&c_macro),
               parents={name:[by_parent[p] for p in sorted(group)] for name,group in (("A",group_a),("B",group_b),("C",group_c))},
               unavailable=["later hybrids on historical A and B layouts","any direct-vs-hybrid ratio",
                            "any first-generation-vs-hybrid ratio"])
    output=[]
    per_layout=[]
    comparisons=[]
    def record(group,panel,device,method,measured,baseline=None):
        for parent,time_ms in sorted(measured.items()):
            per_layout.append(dict(tier=group,timing_panel=panel,device=device,method=method,
                               parent_id=parent,case_id=by_parent[parent]["case_id"],
                               family=by_parent[parent]["family"],elapsed_ms=time_ms))
        contrast=compare(measured,baseline) if baseline is not None else {}
        output.append(dict(tier=group,timing_panel=panel,n=len(measured),device=device,
                           method=method,mean_ms=mean(measured.values()),
                           speed_vs_uniform_si=contrast.get("speedup",""),
                           faster_vs_uniform_si=contrast.get("faster","")))
    record("A","historical iteration on LU layouts","cpu","B0",pick(early["cpu","uniform"],group_a))
    record("A","historical iteration on LU layouts","gpu","B0",pick(early["gpu","uniform"],group_a))
    for method in ("Arnoldi/LU","PI/LU"):
        record("A","historical cold factorization","cpu",method,lu["cpu",method])
    for dev in DEVICES:
        for method in ("uniform","A","C"):
            record("B","historical restricted initializer",dev,"B0" if method=="uniform" else method,
                    pick(early[dev,method],group_b),pick(early[dev,"uniform"],group_b))
        for method in METHODS:
            if method=="D2-Plain":
                panel="locked confirmation"
                estimates=confirm[dev,method]
                base=confirm[dev,"B0"]
            else:
                panel="matched architecture retiming"
                estimates=arch[dev,method]
                base=arch[dev,"B0"]
            assert set(estimates)==set(base)==group_c
            record("C",panel,dev,method,estimates,base)
        record("C","locked confirmation",dev,"B0",confirm[dev,"B0"],confirm[dev,"B0"])
        for method in HYBRIDS:
            for ref in ("B0","B3-Fast","B1-AA-Fast"):
                comparisons.append(dict(device=dev,reference_device=dev,method=method,baseline=ref,
                                         **compare(arch[dev,method],arch[dev,ref])))
    for method in HYBRIDS:
        comparisons.append(dict(device="gpu",reference_device="cpu",method=method,baseline="B0",
                                **compare(arch["gpu",method],arch["cpu","B0"])))
    known={(r["backend"],r["method"],r["baseline"]):r for r in rows(archive/"blind_paired_frozen.csv")
           if r["scope"]=="pooled" and r["family"]=="all"}
    for r in comparisons:
        if r["device"]==r["reference_device"]:
            source=known[r["device"],r["method"],r["baseline"]]
            assert math.isclose(float(source["baseline_over_method"]),r["speedup"],rel_tol=1e-12)
            assert int(source["matched_parents"])==r["n"]==int(source["accepted_pairs"])
            assert int(source["method_faster"])==r["faster"]
            r.update(ci_low=float(source["ci_low"]),ci_high=float(source["ci_high"]))
        else:
            r.update(ci_low="",ci_high="")
    for key in ("overlap_A_C","overlap_B_C","macro_overlap_A_C","macro_overlap_B_C"):
        assert not audit[key]
    audit.update(
        integrity="Registered parent IDs verified against canonical 3-D material-array keys. Identical file stems across cohorts were never joined.",
        raw_requests={"A":len(old_lu),"B":len(old_early),"C_confirmation":len(inputs_confirm),
                      "C_retiming":len(inputs_arch)},
        mean_rule="Arithmetic mean of retained repeats within seed and layout, then of seeds, then of layouts.",
        direct_peak_rss_mib=mean(float(r["increment_peak_mib"]) for r in old_lu),
        restricted_controls=[r for r in output if r["tier"]=="B"],
    )
    work=[r for r in rows(archive/"confirmation_work_frozen.csv") if r["scope"]=="pooled" and
          r["method"]=="D2-AA-Matched" and r["baseline"] in ("B0","B3-Fast") and
          r["tolerance"] in ("0.001","1e-08")]
    assert len(work)==8
    write(args.out/"tier_means.csv",output)
    write(args.out/"layout_means.csv",per_layout)
    write(args.out/"blind_hybrid_contrasts.csv",comparisons)
    write(args.out/"tolerance_key_points.csv",work)
    (args.out/"layout_pairing_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf8")
    print("Exact same-layout joins:",len(group_a),len(group_b),len(group_c),"with cross-cohort overlap 0")

if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs",type=Path,default=root/"data/inputs")
    parser.add_argument("--out",type=Path,default=root/"data/tables")
    main(parser.parse_args())

