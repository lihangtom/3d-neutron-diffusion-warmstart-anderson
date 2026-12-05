"""Build the isolated timing progression and graphical abstract from verified data."""
import argparse
import csv
import json
from pathlib import Path

from eaai_style import (EDGE, FAINT, GRID, INK, MINT, NAVY, OCHRE, PLUM, RUST,
                        SLATE, TEAL, TINT, MAIN_WIDTH, label, panel, plt, save)

COLORS={"B0":SLATE,"A":RUST,"C":OCHRE,"Arnoldi/LU":PLUM,"PI/LU":RUST,
        "D2-Plain":NAVY,"UNet3D-Plain":TEAL,"B3-Fast":SLATE,"B1-AA-Fast":OCHRE,
        "D2-AA-Matched":NAVY,"UNet3D-AA-Matched":TEAL}
METHOD_NAMES={"B0":"Uniform SI","A":"Restricted FNO A + SI","C":"Restricted FNO C + SI",
              "Arnoldi/LU":"Arnoldi/LU","PI/LU":"PI/LU","D2-Plain":"D2 FNO + SI*",
              "UNet3D-Plain":"3D U-Net + SI","B3-Fast":"Uniform AA","B1-AA-Fast":"Half-grid AA",
              "D2-AA-Matched":"D2 FNO + AA","UNet3D-AA-Matched":"3D U-Net + AA"}

def rows(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))

def progression(means,out):
    figure=plt.figure(figsize=(MAIN_WIDTH,7.02),layout="constrained")
    grid=figure.add_gridspec(3,1,height_ratios=[.83,.96,1.62],hspace=.15)
    ax_a,ax_b,ax_c=(figure.add_subplot(grid[i]) for i in range(3))
    ledger=[]
    panels=[
        ("a",ax_a,"Cold CPU factorization and SI (same 2 layouts)","A",("B0","Arnoldi/LU","PI/LU"),("cpu",),"s"),
        ("b",ax_b,"Restricted initializer and uniform SI (same 8 layouts)","B",("B0","A","C"),("cpu","gpu"),"s"),
        ("c",ax_c,"Stepwise resolution on the blind panel (same 64 layouts)","C",
         ("B0","D2-Plain","UNet3D-Plain","B3-Fast","B1-AA-Fast","D2-AA-Matched","UNet3D-AA-Matched"),("cpu","gpu"),"ms"),
    ]
    for l,ax,title,tier,methods,devices,unit in panels:
        div=1000 if unit=="s" else 1
        base={"A":.8,"B":.58,"C":63}[tier]
        maxv={"A":120,"B":8.5,"C":9200}[tier]
        ax.set_xscale("log")
        ax.set_xlim(base,maxv)
        ax.set_ylim(len(methods)-.42,-.62)
        ax.set_yticks(list(range(len(methods))),[METHOD_NAMES[m] for m in methods])
        ax.set_xlabel("End-to-end time ("+unit+", log scale)",labelpad=4)
        ax.grid(axis="y",alpha=.35)
        panel(ax,l,title,grid="x",minor="x")
        if tier=="A":
            ax.set_xticks([1,2,5,10,20,50,100],[1,2,5,10,20,50,100])
        elif tier=="B":
            ax.set_xticks([.75,1,2,3,5,8],[.75,1,2,3,5,8])
        else:
            ax.set_xticks([100,200,500,1000,2000,5000],["100","200","500","1,000","2,000","5,000"])
            ax.axvspan(base,100,color=TEAL,alpha=.12)
        for i,method in enumerate(methods):
            for j,device in enumerate(devices):
                q=[v for v in means if v["tier"]==tier and v["method"]==method and v["device"]==device]
                row=next(v for v in q if v["timing_panel"]!="locked confirmation" or method=="D2-Plain")
                x=float(row["mean_ms"])/div
                y=i+((-.155,.155)[j] if len(devices)==2 else 0)
                color=COLORS[method]
                ax.plot([base,x],[y,y],color=color,alpha=.35,lw=2.2,solid_capstyle="round")
                marker="o" if device=="cpu" else "D"
                ax.plot(x,y,marker=marker,ls="none",color=color,markeredgecolor=EDGE,markeredgewidth=.42,
                        markerfacecolor=color if device=="cpu" else "white",markersize=4.8,zorder=6)
                fmt=".2f" if unit=="s" else ".0f"
                value=format(x,fmt)
                obj=label(ax,x,y,value,dx=6,dy=-.7,ha="left",color=INK)
                ledger.append(dict(figure="Figure 5",panel=l,tier=tier,method=method,device=device,
                                   timing_panel=row["timing_panel"],file="tier_means.csv",field="mean_ms",
                                   unit=unit,format=fmt,value=x,display=value))
    from matplotlib.lines import Line2D
    handles=[Line2D([],[],marker=m,ls="none",markerfacecolor=c,color=INK,markersize=4.8,label=n)
             for m,c,n in (("o",INK,"CPU"),("D","white","GPU"))]
    ax_a.legend(handles=handles,loc="upper right",ncol=2,borderaxespad=.30)
    ax_c.text(.99,.04,"*Earlier clock",ha="right",va="bottom",fontsize=7.5,
              color=SLATE,transform=ax_c.transAxes)
    save(figure,out,"fig5_timing_progression")
    return ledger

def main(args):
    from make_figures import FigureInputs
    from narrative_framework import graphical
    data=args.inputs
    means=rows(data/"tables/tier_means.csv")
    ledger=progression(means,args.figures)
    ctx=FigureInputs(data,args.figures)
    ctx.progression=means
    ctx.contrasts=rows(data/"tables/blind_hybrid_contrasts.csv")
    graphical(ctx)
    ledger.extend(ctx.measures)
    args.audit.write_text(json.dumps(ledger,ensure_ascii=False,indent=2),encoding="utf8")

if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs",type=Path,default=root/"data")
    p.add_argument("--figures",type=Path,default=root/"figures")
    p.add_argument("--audit",type=Path,default=root/"data/narrative_figure_labels.json")
    main(p.parse_args())

