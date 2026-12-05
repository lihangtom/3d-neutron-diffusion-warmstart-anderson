"""Publication artwork from the frozen scale, validation and deployment panels."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
from eaai_style import *

FAMILY={4:(NAVY,"o"),6:(RUST,"s")}
DEVICES=("cpu","gpu")
DEVCOL=(NAVY,TEAL)
BLIND_BASE=("B0","B1","D2-Plain","B3-Fast","B1-AA-Fast")
AA_MODELS=("D2-AA-Matched","UNet3D-AA-Matched")
TOY=("Unseen 5×5","Deep rods","5% XS bound","10% XS bound")
OOD=("unseen_5x5_layout","deep_rod_asymmetry","xs_shift_5pct","xs_shift_10pct")
METHOD_SHORT={"B0":"B0","B1":"B1","B3-Fast":"B3-Fast","B1-AA-Fast":"B1-AA-Fast",
              "D2-Plain":"D2 + SI","A2-AA-Matched":"A2 + AA","C2-AA-Matched":"C2 + AA","D2-AA-Matched":"D2 + AA"}

def scale(ctx):
    data=ctx.read("paired_scale.csv")
    archive=json.loads((ctx.art/"archival_2d.json").read_text(encoding="utf8"))
    rank=ctx.read("ranking.csv").query('metric=="d3" and endpoint=="nstar"').iloc[0]
    lu=ctx.read("lu.csv").groupby("method").mean(numeric_only=True).loc[["Arnoldi/LU","PI/LU"]]
    fig,aa=subplots(4.53,2,2)
    a,b,c,d=aa.flat
    for row in data.itertuples():
        a.plot([0,1],[row.rho_mini,row.rho_cm],color=FAMILY[row.family][0],alpha=.31,lw=.65)
    vals=data[["rho_mini","rho_cm"]].mean().to_numpy()
    a.plot([0,1],vals,color=NAVY,marker="o",lw=1.60,ms=3.5)
    for j,v in enumerate(vals):
        s=ctx.record("Figure 2",f"mean dominance {j}",v,".3f","paired_scale.csv")
        label(a,j,v,s,dy=9,color=NAVY,fontweight="bold")
    a.set(xticks=[0,1],xticklabels=["Miniature","Physical scale"],xlim=(-.22,1.22),ylim=(.50,1.055),
          ylabel=r"Dominance ratio $|\lambda_2/\lambda_1|$")
    panel(a,"a","Scale intervention",minor="y")
    r=[100*archive["eight_network_accuracy"]["observed_source_delta_3"],100*rank.estimate]
    b.bar([0,1],r,color=[SLATE,TEAL],width=.48,**BAR)
    b.errorbar(1,r[1],[[r[1]-100*rank.lo],[100*rank.hi-r[1]]],color=EDGE,capsize=3,lw=1,zorder=4)
    b.axhline(50,ls="--",color=SLATE,lw=.8,zorder=4)
    label(b,-.3,50,"50% random",dx=1,dy=-9,ha="left",color=INK)
    v0=ctx.record("Figure 2","2D ranking (%)",r[0],".1f","archival_2d.json")
    v1=ctx.record("Figure 2","3D ranking (%)",r[1],".1f","ranking.csv")
    lo=ctx.record("Figure 2","3D ranking lower (%)",100*rank.lo,".1f","ranking.csv")
    hi=ctx.record("Figure 2","3D ranking upper (%)",100*rank.hi,".1f","ranking.csv")
    label(b,0,r[0],v0+"%",dy=8,fontweight="bold")
    label(b,1,100*rank.hi,f"{v1}%\n[{lo}, {hi}]%",dy=14,fontweight="bold")
    b.set(xticks=[0,1],xticklabels=["Archived 2D","Physical 3D"],ylim=(0,109),ylabel="Concordant pairs (%)")
    panel(b,"b",r"Ranking by adjacent change $d_3$",minor="y")
    factor,back,total=[lu[k].to_numpy()/1000 for k in ("factor_ms","backsolve_ms","total_ms")]
    offset=np.zeros(2)
    for vals_,color,hatch,key in ((factor,SLATE,"///","Factorization"),(back,NAVY,"","Backsolves"),
                                  (total-factor-back,OCHRE,"...","Other")):
        c.bar([0,1],vals_,bottom=offset,width=.53,color=color,hatch=hatch,**BAR)
        offset+=vals_
    for j,v in enumerate(total):
        s=ctx.record("Figure 2",f"LU wall time {lu.index[j]}",v,".1f","lu.csv")
        label(c,j,v,s+" s",dy=7,fontweight="bold")
    c.set(xticks=[0,1],xticklabels=lu.index,ylim=(0,78),ylabel="Cold wall time (s)")
    c.legend(handles=[proxy(SLATE,"Factorization","///"),proxy(NAVY,"Backsolves"),proxy(OCHRE,"Other","...")],
             loc="upper left",fontsize=7.9)
    panel(c,"c","Fine-grid direct solve",minor="y")
    for j,(method,row) in enumerate(lu.iterrows()):
        val=row.increment_peak_mib
        d.bar(j,val,width=.53,color=(SLATE,NAVY)[j],hatch=("///","")[j],**BAR)
        s=ctx.record("Figure 2",f"LU memory {method}",val,",.0f","lu.csv")
        label(d,j,val,s,dy=7,fontweight="bold")
    d.set(xticks=[0,1],xticklabels=lu.index,ylim=(0,1500),ylabel="Peak RSS increase (MiB)")
    panel(d,"d","Direct-solve memory",minor="y")
    save(fig,ctx.out,"fig2_scale_and_false_convergence")

def ceiling(ctx):
    ids=["uniform","Round1-ArmC","D2"]
    d=ctx.read("scores.csv")
    m=d.groupby("method")[["source_l2","mode2","nstop"]].mean().loc[ids]
    fig=plt.figure(figsize=(MAIN_WIDTH,5.04),layout="constrained")
    g=fig.add_gridspec(2,2,height_ratios=(1,1.02))
    a,b,c=fig.add_subplot(g[0,0]),fig.add_subplot(g[0,1]),fig.add_subplot(g[1,:])
    for ax,col,low,high,units,mult,fmt,pan,title,ticks in (
      (a,"source_l2",1,134,"Relative error (%)",100,".2f","a","Initial fission-source error",[1,10,100]),
      (b,"mode2",.002,.106,r"Adjoint ratio $|c_2/c_1|$",1,".4f","b","Second slow-mode amplitude",[.002,.005,.01,.02,.05,.1])):
        z=m[col].to_numpy()*mult
        ax.set_yscale("log")
        ax.set(ylim=(low,high),ylabel=units,xticks=[0,1,2],xticklabels=["Uniform","Restricted\nFNO","D2"])
        for j,v in enumerate(z):
            ax.bar(j,v-low,bottom=low,width=.48,color=(SLATE,RUST,TEAL)[j],hatch=("///","...","")[j],**BAR)
            s=ctx.record("Figure 3",ids[j]+" "+col,v,fmt,"scores.csv")
            label(ax,j,v,s+("%" if mult==100 else ""),dy=7,fontweight="bold")
        ax.set_yticks(ticks,[f"{v:g}" for v in ticks])
        panel(ax,pan,title,minor="y")
    b0=d.query('method=="uniform"').set_index("case_id")
    hybrid=d.query('method=="D2"').join(b0[["mode2","nstop"]],on="case_id",rsuffix="_base")
    x=np.log10(hybrid.mode2_base/hybrid.mode2)
    y=hybrid.nstop_base-hybrid.nstop
    low=min(-14,y.min()*1.13)
    c.axhspan(low,0,color=SLATE,alpha=.10,zorder=0)
    for fam,(color,mk) in FAMILY.items():
        chosen=hybrid.family==fam
        c.scatter(x[chosen],y[chosen],s=10,edgecolors="none",marker=mk,color=color,alpha=.55,label=f"{fam}×{fam}")
    line=np.linspace(max(x.min(),-.22),x.max(),160)
    c.plot(line,line*np.log(10)/(-np.log(hybrid.rho2.median())),color=EDGE,ls="--",label="Single-mode estimate")
    c.axhline(0,color=SLATE,ls=":",lw=.8)
    c.set(xlabel=r"$\log_{10}(|c_2/c_1|_{\mathrm{uniform}}/|c_2/c_1|_{\mathrm{D2}})$",
          ylabel="SI steps saved",ylim=(low,max(y.max(),line[-1]*np.log(10)/(-np.log(hybrid.rho2.median())))*1.09))
    c.legend(loc="upper left",ncol=3,fontsize=8)
    label(c,.99,.045,"Steps saved < 0",ha="right",xycoords="axes fraction",color=SLATE)
    panel(c,"c","Observed savings and single-mode estimate",grid="both")
    save(fig,ctx.out,"fig3_single_vector_ceiling")

def subspace(ctx):
    g=ctx.read("subspace_summary.csv")
    fig=plt.figure(figsize=(MAIN_WIDTH,5.27),layout="constrained")
    gs=fig.add_gridspec(3,2,height_ratios=(1,.12,1))
    a,b,c=(fig.add_subplot(gs[0,0]),fig.add_subplot(gs[0,1]),fig.add_subplot(gs[2,:]))
    key=fig.add_subplot(gs[1,:]);key.set_axis_off()
    for ax,column,letter,title,ylabel_ in (
       (a,"nstop_equiv","a","Fine-grid applications","Mean applications"),
       (b,"pcg_total","b","Inner PCG operator calls",r"Mean calls ($10^3$)")):
        k=1000 if column=="pcg_total" else 1
        for tag,color,mark,ls,caption in (("G1-Noisy-PG",TEAL,"o","-","Biorthogonal PG"),
                ("G1-Noisy-LS",PLUM,"s","--","Right-only LS")):
            d=g.query("tag==@tag").sort_values("noise")
            ax.plot(d.noise*100,d[column]/k,marker=mark,color=color,ls=ls,ms=4,label=caption)
            val=d.loc[np.isclose(d.noise,.15),column].item()
            s=ctx.record("Figure 4",f"{caption} 15% {column}",val/k,".0f" if k==1 else ".2f","subspace_summary.csv")
            label(ax,15,val/k,s,dx=5,dy=7,ha="left",color=color,fontweight="bold")
        q=g.query('tag=="G1-Oracle-PG"').iloc[0]
        ax.scatter(0,q[column]/k,s=18,color=NAVY,marker="D",label="Exact PG",zorder=4)
        ax.set(xlabel="Noise per column (%)",ylabel=ylabel_,xticks=[0,5,10,15,25],xlim=(-1.2,26.9),
               ylim=(0,445 if k==1 else 15.0))
        panel(ax,letter,title,minor="y")
    key.legend(*a.get_legend_handles_labels(),loc="center",ncol=3)
    t2=ctx.read("gate2_trajectories.csv")
    t3=ctx.read("gate3_trajectories.csv")
    for source,method,caption,color,ls in ((t2,"B0","Uniform SI",SLATE,"-"),(t2,"FNO-PG","Calibrated PG",TEAL,"--"),
                                          (t3,"FNO-AA","D2 + trajectory AA",RUST,"-")):
        p=source.loc[(source.method==method)&(np.isfinite(source.joint))&(source.joint>0)]
        c.semilogy(p.equiv,p.joint,label=caption,color=color,ls=ls,lw=1.17)
    c.axhspan(3e-10,1e-8,color=TEAL,alpha=.08,zorder=0)
    c.axhline(1e-8,color=EDGE,ls="--",lw=.8)
    label(c,294,1e-8,r"Joint stop $10^{-8}$",ha="right",dy=7)
    c.set(xlim=(0,305),ylim=(2e-9,2),xlabel="Fine-grid applications including setup",ylabel="Joint physical-stop metric",
          yticks=[1e0,1e-2,1e-4,1e-6,1e-8])
    c.legend(loc="upper right",ncol=2,fontsize=7.9)
    panel(c,"c","Convergence on validation layout 000",grid="both")
    save(fig,ctx.out,"fig4_subspace_pg_vs_ls_and_tail")

def tolerance(ctx):
    rows=ctx.read("confirmation_blind_tolerance_profile.csv").query('scope=="pooled"')
    fig=plt.figure(figsize=(MAIN_WIDTH,4.95),layout="constrained")
    grid=fig.add_gridspec(3,2,height_ratios=(1,1,.13))
    axes=np.array([fig.add_subplot(grid[i,j]) for i in range(2) for j in range(2)]).reshape(2,2)
    key=fig.add_subplot(grid[2,:]);key.set_axis_off()
    for i,base in enumerate(("B0","B3-Fast")):
        for j,metric in enumerate(("steps","pcg")):
            ax=axes[i,j]
            hi=0.
            for arm,color,marker,ls in (("A2",SLATE,"o",":"),("C2",OCHRE,"s","--"),("D2",TEAL,"D","-")):
                out=rows.loc[(rows.baseline==base)&(rows.metric==metric)&(rows.method==arm+"-AA-Matched")]
                out=out.sort_values("tolerance",ascending=False)
                x=-np.log10(out.tolerance)
                ax.fill_between(x,out.lo95,out.hi95,color=color,alpha=.113,linewidth=0)
                ax.plot(x,out.speedup_x,marker=marker,ms=3.9,color=color,ls=ls,label=arm+" + AA")
                hi=max(hi,out.hi95.max())
                if arm=="D2":
                    for n in (0,-1):
                        y=out.iloc[n].speedup_x
                        s=ctx.record("Figure 5",f"D2 / {base} {metric} at {out.iloc[n].tolerance:g}",y,".2f","confirmation_blind_tolerance_profile.csv")
                        label(ax,x.iloc[n],y,s+"×",dx=0,dy=8,color=color,fontweight="bold")
            if i==1:
                ax.axhline(1,color=SLATE,ls="--",lw=.8)
            ax.set(xlim=(2.64,8.36),ylim=(.90 if i else 6,hi*(1.20 if i else 1.16)),ylabel="Paired mean work ratio")
            ax.set_xticks(range(3,9),[rf"$10^{{-{p}}}$" for p in range(3,9)])
            ax.set_xlabel("Joint tolerance" if i==1 else "")
            panel(ax,chr(97+i*2+j),f"{'Steps' if j==0 else 'PCG calls'} vs {base}",minor="y")
    key.legend(*axes[0,0].get_legend_handles_labels(),title="Locked confirmation · paired 95% intervals",loc="center",
               title_fontsize=8.1,ncol=3,borderpad=.1,labelspacing=.32)
    save(fig,ctx.out,"fig5_blind64_convergence_and_tolerance")

def walltime(ctx):
    d=ctx.read("confirmation_blind_timing_summary.csv").query('scope=="pooled"')
    names=("B0","B1","B3-Fast","B1-AA-Fast","D2-Plain","A2-AA-Matched","C2-AA-Matched","D2-AA-Matched")
    fig=plt.figure(figsize=(MAIN_WIDTH,5.75),layout="constrained")
    g=fig.add_gridspec(3,2,height_ratios=(1,1,.10),width_ratios=(1.18,1))
    key=fig.add_subplot(g[2,:]);key.set_axis_off()
    for i,device in enumerate(DEVICES):
        a,b=fig.add_subplot(g[i,0]),fig.add_subplot(g[i,1])
        data=d.loc[(d.backend==device)&(d.baseline=="B0")].pivot(index="method",columns="metric",values="mean").loc[list(names)]
        pos=np.arange(len(data))
        offset=np.zeros(len(data))
        for metric,col,h in (("operator_ms","#D7DFE5","..."),("initializer_ms",RUST,"///"),("solver_ms",NAVY,"")):
            a.barh(pos,data[metric],left=offset,height=.54,color=col,hatch=h,**BAR)
            offset+=data[metric].to_numpy()
        for j,(method,val) in enumerate(data.deployable_ms.items()):
            s=ctx.record("Figure 6",f"{method} {device} ms",val,".0f","confirmation_blind_timing_summary.csv")
            label(a,val,j,s,dx=4,ha="left",color=TEAL if method=="D2-AA-Matched" else INK,fontweight="bold" if method=="D2-AA-Matched" else "normal")
        a.set(xlim=(0,data.deployable_ms.max()*1.23),ylim=(7.61,-.61),yticks=pos,
              yticklabels=[METHOD_SHORT[x] for x in names],xlabel="End-to-end time (ms)")
        panel(a,chr(97+i*2),f"{device.upper()} time breakdown",grid="x",minor="x")
        f=d.loc[(d.backend==device)&(d.metric=="deployable_ms")&(d.method=="D2-AA-Matched")].set_index("baseline").loc[list(BLIND_BASE)]
        b.set(xscale="log",xlim=(.94,28.0),ylim=(4.67,-.64),xlabel="Baseline / D2 + AA",yticks=range(5),yticklabels=[METHOD_SHORT[x] for x in BLIND_BASE])
        b.set_xticks([1,2,5,10],["1","2","5","10"])
        accelerated(b,28.0)
        for j,(baseline,row) in enumerate(f.iterrows()):
            b.hlines(j,1,27,color=GRID,lw=.62,linestyle="--")
            b.hlines(j,1,row.speedup_x,color=TEAL,lw=.6,alpha=.5)
            interval(b,row.speedup_x,j,row.lo95,row.hi95,TEAL)
            v=ctx.record("Figure 6",f"D2 vs {baseline} {device}",row.speedup_x,".2f","confirmation_blind_timing_summary.csv")
            label(b,26.1,j,v+"×",ha="right",color=NAVY,fontweight="bold",
                  bbox=dict(fc=MINT,ec="none",pad=0.35))
        panel(b,chr(98+i*2),f"{device.upper()} paired speedup",grid=None,minor="")
        b.xaxis.set_minor_locator(FixedLocator([1.25,1.5,3,4,6,8,12,15]))
        b.xaxis.set_minor_formatter(NullFormatter())
    key.legend(handles=[proxy("#D7DFE5","Operator","..."),proxy(RUST,"Initializer","///"),
                        proxy(NAVY,"Solver"),Line2D([],[],color=TEAL,marker="o",label="Paired 95% CI")],loc="center",ncol=4,fontsize=8)
    save(fig,ctx.out,"fig6_blind64_walltime_cpu_gpu")

def scatter(ctx):
    d=ctx.read("confirmation_blind_timing.csv")
    s=ctx.read("confirmation_blind_timing_summary.csv")
    fig=plt.figure(figsize=(MAIN_WIDTH,4.86),layout="constrained")
    g=fig.add_gridspec(3,2,height_ratios=(1,.13,.98))
    axes=[fig.add_subplot(g[0,j]) for j in range(2)]
    k=fig.add_subplot(g[1,:]);k.set_axis_off()
    for i,(ax,b) in enumerate(zip(axes,DEVICES)):
        pts=d.loc[(d.backend==b)&(d.method.isin(["B3-Fast","D2-AA-Matched"]))].groupby(["family","case_id","method"]).deployable_ms.mean().unstack()
        low,high=float(pts.min().min()*.90),float(pts.max().max()*1.04)
        ax.fill_between([low,high],[low,low],[low,high],color=TEAL,alpha=.075,zorder=0)
        ax.plot([low,high],[low,high],color=SLATE,ls="--",lw=.8)
        for fam,(color,mk) in FAMILY.items():
            sub=pts.xs(fam,level="family")
            ax.scatter(sub["B3-Fast"],sub["D2-AA-Matched"],s=13,marker=mk,color=color,alpha=.73,label=f"{fam}×{fam}",
                       edgecolors="white",linewidths=.25,zorder=3)
        win=int((pts["D2-AA-Matched"]<pts["B3-Fast"]).sum())
        ctx.record("Figure 7",f"faster layouts ({b})",win,"d","confirmation_blind_timing.csv")
        ax.text(.96,.041,f"{win}/{len(pts)} faster",transform=ax.transAxes,ha="right",va="bottom",
                fontsize=8,weight="bold",color=TEAL,bbox=dict(fc=MINT,ec="none",pad=1.9))
        ax.set(xlim=(low,high),ylim=(low,high),xlabel="Uniform AA (ms)",ylabel="D2 + AA (ms)")
        ax.set_aspect("equal",adjustable="box")
        panel(ax,chr(97+i),f"{b.upper()} layout pairs",grid="both")
    k.legend(*axes[0].get_legend_handles_labels(),loc="center",ncol=2,title="Synthetic layout families",title_fontsize=8.1)
    ax=fig.add_subplot(g[2,:])
    z=s.query('metric=="deployable_ms" and baseline=="B3-Fast" and method=="D2-AA-Matched" and scope!="pooled"')
    seeds=sorted(z.scope.unique())
    for j,b in enumerate(DEVICES):
        for i,seed in enumerate(seeds):
            row=z.loc[(z.backend==b)&(z.scope==seed)].iloc[0]
            y=i+(.16 if j else -.16)
            interval(ax,row.speedup_x,y,row.lo95,row.hi95,DEVCOL[j],("o","s")[j])
            out=[ctx.record("Figure 7",f"{b} {seed} {f}",row[f],".3f","confirmation_blind_timing_summary.csv")
                 for f in ("speedup_x","lo95","hi95")]
            label(ax,1.545,y,f"{b.upper()} {out[0]} [{out[1]}, {out[2]}]",ha="right",color=DEVCOL[j])
    ax.set(xlim=(.985,1.56),ylim=(2.54,-.52),yticks=range(3),yticklabels=seeds,
           xlabel="Uniform AA / D2 + AA",ylabel="Training seed",xticks=[1.0,1.1,1.2,1.3,1.4,1.5])
    accelerated(ax,1.56)
    panel(ax,"c","Seed estimates · locked confirmation · paired 95% CI",grid="y",minor="x")
    save(fig,ctx.out,"fig7_blind64_scatter_and_seed_consistency")
