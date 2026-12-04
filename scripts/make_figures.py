"""Regenerate the corrected figures and graphical abstract from release data."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

root=Path(__file__).resolve().parents[1]
out=root/"figures"
out.mkdir(exist_ok=True)
plt.rcParams.update({"font.size":9.5,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
blue="#244b74"; teal="#087a70"; amber="#ad593c"
devices=("cpu","gpu")

def rows(name):
    with (root/"data"/(name+".csv")).open(newline="",encoding="utf-8-sig") as file:
        return list(csv.DictReader(file))

def get(items,**key):
    return next(row for row in items if all(row[k]==v for k,v in key.items()))

def summary(items,backend,method,family="all"):
    return get(items,backend=backend,method=method,scope="pooled",family=family)

def save(fig,name,tif=False):
    for ext in ("png","pdf","tif") if tif else ("png","pdf"):
        fig.savefig(out/f"{name}.{ext}",dpi=300,facecolor=fig.get_facecolor())
    plt.close(fig)

blind=rows("blind_summary")
architecture=rows("architecture_profile")
fig,ax=plt.subplots(1,3,figsize=(9.4,3.1),layout="constrained")
for j,(field,divider,label) in enumerate((("parameters",1e6,"Parameters (millions)"),("approx_arithmetic_flops",1e9,"Estimated arithmetic (GFLOP)"))):
    vals=[float(get(architecture,model=m,backend="gpu")[field])/divider for m in ("D2","UNet3D")]
    bars=ax[j].bar(("FNO","3D U-Net"),vals,color=[blue,teal],width=.55)
    ax[j].bar_label(bars,fmt="%.3f",padding=3)
    ax[j].set(ylabel=label,ylim=(0,max(vals)*1.2))
for j,d in enumerate(devices):
    vals=[float(summary(blind,d,m)["deployable_ms_mean"]) for m in ("D2-AA-Matched","UNet3D-AA-Matched")]
    bars=ax[2].bar(np.arange(2)+(j-.5)*.32,vals,width=.30,color=[blue,teal][j],label=d.upper())
    ax[2].bar_label(bars,fmt="%.0f",padding=2,fontsize=8)
ax[2].set(xticks=[0,1],xticklabels=["FNO","3D U-Net"],ylabel="End-to-end time (ms)",ylim=(0,535))
ax[2].legend(loc="upper center",ncol=2,frameon=False,bbox_to_anchor=(.53,1.00))
save(fig,"fig8_architecture_counterfactual")

w=rows("wielandt_matched_work")
fig,ax=plt.subplots(2,2,figsize=(9.4,5.2),layout="constrained")
for i,d in enumerate(devices):
    labels=("Uniform AA","Uniform Chebyshev","FNO Chebyshev","FNO AA")
    methods=("B3-Fast","B4-Cheb","D2-Cheb","D2-AA-Matched")
    ax[i,0].barh(labels,[float(summary(blind,d,m)["deployable_ms_mean"]) for m in methods],color=(blue,amber,amber,teal))
    ax[i,1].barh(("Uniform SI","Uniform AA","Uniform Wielandt"),
       [float(get(w,backend=d,method=m)["time_ms"]) for m in ("B0","B3-Fast","B5-Wielandt")],color=(blue,blue,amber),log=True)
    for j,n in enumerate((64,32)):
        ax[i,j].invert_yaxis()
        ax[i,j].set(title=f"{d.upper()} · {n} matched layouts",
            xlabel="End-to-end time (ms)" + (" · log scale" if j else ""))
save(fig,"fig9_classical_acceleration")

metrics=rows("iaea_corrected_metrics")
iaea=rows("iaea_paired")
times=rows("iaea_summary")
fig,ax=plt.subplots(1,3,figsize=(11.5,3.65),layout="constrained")
for j,(label,key) in enumerate((("IQSBOX","iqsbox"),("VENTURE, same radial spacing","venture_coarse"))):
    y=[float(r[key+"_max_pct"]) for r in metrics]
    ax[0].plot([10,5],y,"o-",color=[amber,teal][j],label=label)
    for h,v in zip((10,5),y):
        ax[0].annotate(f"{v:.3f}%",(h,v),xytext=(0,7),textcoords="offset points",ha="center",fontsize=8)
ax[0].set(title="Official case, assembly power",xlabel="Cell size (cm)",ylabel="Maximum relative error (%)",
          xticks=[10,5],xlim=(11,4),ylim=(0,31))
ax[0].legend(frameon=False,fontsize=7.4,loc="upper right")
short=("FNO transfer","U-Net transfer","FNO adapted","U-Net adapted")
methods=("FNO-zero-shot","UNet3D-zero-shot","IAEA-FNO-AA","IAEA-UNet3D-AA")
for j,d in enumerate(devices):
    color=[blue,teal][j]
    for k,m in enumerate(methods):
        p=get(iaea,backend=d,scope="pooled",family="rod-perturbations",method=m,baseline="B3-Fast")
        v,lo,hi=(float(p[x]) for x in ("baseline_over_method","ci_low","ci_high"))
        y=k+(j-.5)*.26
        ax[1].errorbar(v,y,xerr=[[v-lo],[hi-v]],fmt="o",color=color,capsize=2)
        ms=float(summary(times,d,m,"official")["deployable_ms_mean"])
        ax[2].barh(y,ms,height=.22,color=color)
    ms=float(summary(times,d,"B3-Fast","official")["deployable_ms_mean"])
    ax[2].axvline(ms,color=color,ls="--",lw=1.2)
ax[1].axvline(1,color=".35",ls=":")
for panel in ax[1:]:
    panel.set(yticks=range(4),yticklabels=short)
    panel.invert_yaxis()
ax[1].set(title="Rod variants (23 layouts)",xlabel="B3-Fast / hybrid time (95% CI)")
ax[2].set(title="Official case (1 layout)",xlabel="End-to-end time (ms)")
ax[2].legend(handles=[Line2D([0],[0],color=blue,ls="--",label="CPU B3-Fast"),
    Line2D([0],[0],color=teal,ls="--",label="GPU B3-Fast")],
    loc="upper center",bbox_to_anchor=(.50,-.19),frameon=False,fontsize=7.5,ncol=2)
save(fig,"fig10_public_iaea_benchmark")

fig=plt.figure(figsize=(6.25,2.5),facecolor="#f3f7f9")
fig.text(.05,.88,"Neural warm starts for 3D neutron diffusion",fontsize=12,color=blue,weight="bold")
headings=("Slow error survives","Predict, then refine","Measure at fixed accuracy")
bodies=("A slow mode can survive\nan accurate initial field.\nPlain iteration retains\nits asymptotic rate.",
        "Fourier or 3D U-Net\nwarm start, followed by\nsafeguarded ring-buffer\nAnderson acceleration.",
        "64 layouts · 3 seeds\nSame timing panel\nAcross CPU and GPU")
for x,heading,body in zip((.05,.365,.673),headings,bodies):
    fig.text(x,.69,heading,fontsize=8.4,weight="bold",color=teal)
    fig.text(x,.59,body,fontsize=8.0,va="top",color="#17344b",linespacing=1.48)
D=[float(summary(blind,d,"D2-AA-Matched")["deployable_ms_mean"]) for d in devices]
speed=lambda m:[float(summary(blind,d,m)["deployable_ms_mean"])/v for d,v in zip(devices,D)]
orig,aa=speed("B0"),speed("B3-Fast")
fig.text(.05,.225,f"FNO hybrid   {orig[0]:.2f}× CPU / {orig[1]:.2f}× GPU vs plain iteration",color=blue,fontsize=9.2,weight="bold")
fig.text(.05,.125,f"{aa[0]:.2f}× CPU / {aa[1]:.2f}× GPU vs uniform Anderson · 64 of 64 faster",color=blue,fontsize=8.6)
save(fig,"Graphical_Abstract_EAAI",tif=True)
