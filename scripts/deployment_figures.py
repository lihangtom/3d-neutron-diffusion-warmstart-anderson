"""Architecture, distribution shift, classical control and public benchmark figures."""
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullFormatter
from eaai_style import *
from experimental_figures import DEVICES, DEVCOL, AA_MODELS, OOD, TOY

def ood(ctx):
    fig=plt.figure(figsize=(MAIN_WIDTH,5.09),layout="constrained")
    g=fig.add_gridspec(3,2,height_ratios=(.11,1,1),width_ratios=(1.45,1))
    key=fig.add_subplot(g[0,:]);key.set_axis_off()
    key.legend(handles=[Line2D([],[],color=NAVY,marker="o",label="FNO + AA"),
                        Line2D([],[],color=TEAL,marker="s",label="3D U-Net + AA")],loc="center",ncol=2)
    for i,dev in enumerate(DEVICES):
        a,b=fig.add_subplot(g[i+1,0]),fig.add_subplot(g[i+1,1])
        a.set(xlim=(.925,1.645),ylim=(3.61,-.62),yticks=range(4),yticklabels=TOY,xlabel="Uniform AA / hybrid")
        b.set(xlim=(0,42),ylim=(3.61,-.62),yticks=range(4),yticklabels=[],xlabel="Slower layouts (%)")
        accelerated(a,1.645)
        for j,method in enumerate(AA_MODELS):
            model=("FNO","U-Net")[j]
            col=(NAVY,TEAL)[j]
            for k,f in enumerate(OOD):
                y=k+(.155 if j else -.155)
                row=ctx.pair("ood",dev,method,family=f)
                v=row.baseline_over_method
                interval(a,v,y,row.ci_low,row.ci_high,col,mark=("o","s")[j])
                s=ctx.record("Figure 8",f"{dev} {f} {model} speedup",v,".2f","ood_paired.csv")
                label(a,row.ci_high,y,s+"×",dx=4,ha="left",color=col)
                value=100*row.slower_rate
                b.barh(y,value,height=.245,color=(NAVY,TEAL)[j],hatch=("///","...")[j],**BAR)
                s=ctx.record("Figure 8",f"{dev} {f} {model} slower",int(row.method_slower),"d","ood_paired.csv")
                label(b,value,y,f"{s}/{int(row.accepted_pairs)}",dx=4,ha="left",color=col)
        panel(a,chr(97+i*2),f"{dev.upper()} speedup (95% CI)",grid="both",minor="x")
        panel(b,chr(98+i*2),f"{dev.upper()} slowdown",grid="x",minor="x")
    save(fig,ctx.out,"fig8_ood_matched_boundary")

def architecture(ctx):
    fig=plt.figure(figsize=(MAIN_WIDTH,4.94),layout="constrained")
    g=fig.add_gridspec(3,2,height_ratios=(1,.12,1.3))
    a,b,c=fig.add_subplot(g[0,0]),fig.add_subplot(g[0,1]),fig.add_subplot(g[2,:])
    key=fig.add_subplot(g[1,:]);key.set_axis_off()
    key.legend(handles=[proxy(RUST,"Initializer","///"),proxy(NAVY,"FNO refinement"),proxy(TEAL,"U-Net refinement")],
               loc="center",ncol=3,fontsize=8.0)
    for ax,f,div,unit,l,title in ((a,"parameters",1e3,"Parameters (thousands)","a","Trainable parameters"),
                                   (b,"approx_arithmetic_flops",1e9,"Estimated GFLOP","b","Forward arithmetic")):
        vals=[ctx.profile[m][f]/div for m in ("D2","UNet3D")]
        for j,v in enumerate(vals):
            ax.bar(j,v,color=(NAVY,TEAL)[j],width=.43,hatch=("","...")[j],**BAR)
            s=ctx.record("Figure 9",f"{f} {j}",v,".0f" if l=="a" else ".3f","architecture_profile.csv")
            label(ax,j,v,s,dy=8,fontweight="bold")
        ax.set(xticks=[0,1],xticklabels=["FNO","3D U-Net"],ylim=(0,1.25*max(vals)),ylabel=unit)
        panel(ax,l,title,minor="y")
    c.set(xlim=(0,535),ylim=(4.24,-1.13),yticks=[0,1,2.45,3.45],
          yticklabels=["FNO","3D U-Net","FNO","3D U-Net"],xlabel="Wall time (ms)")
    c.axhline(1.73,color=GRID,lw=.8)
    for i,dev in enumerate(DEVICES):
        offset=2.45*i
        for j,method in enumerate(AA_MODELS):
            row=ctx.summary("blind",dev,method)
            v1,v2,setup=[row[k+"_ms_mean"] for k in ("initializer","solver","operator")]
            total=row.deployable_ms_mean
            c.barh(j+offset,setup,color="#D7DFE5",height=.48,**BAR)
            c.barh(j+offset,v1,left=setup,color=RUST,hatch="///",height=.48,**BAR)
            c.barh(j+offset,v2,left=setup+v1,color=(NAVY,TEAL)[j],height=.48,**BAR)
            p=[ctx.record("Figure 9",f"{dev} {method} {kind}",v,".1f","blind_summary.csv")
               for v,kind in ((v1,"start"),(v2,"solver"),(total,"total"))]
            label(c,total,j+offset,f"{p[0]} + {p[1]}\n({p[2]} total)",dx=4,ha="left",color=INK)
        s=ctx.record("Figure 9",f"{dev} full request FNO/U-Net",ctx.pair("blind",dev,AA_MODELS[1],AA_MODELS[0]).baseline_over_method,".3f","blind_paired.csv")
        label(c,524,offset-(.50 if i else .68),f"{dev.upper()} · U-Net {s}×",ha="right",color=TEAL,fontweight="bold")
    panel(c,"c","Timing by stage · matched architecture retiming",grid="x",minor="x")
    save(fig,ctx.out,"fig9_architecture_counterfactual")

def classical(ctx):
    w=ctx.read("wielandt_matched_work.csv")
    fig,ax=subplots(4.63,2,2)
    names=("Uniform AA","Uniform Cheb.","FNO + Cheb.","FNO + AA")
    methods=("B3-Fast","B4-Cheb","D2-Cheb","D2-AA-Matched")
    exp=("Uniform SI","Uniform AA","Wielandt")
    for i,device in enumerate(DEVICES):
        a,b=ax[i]
        v=np.array([ctx.summary("blind",device,m).deployable_ms_mean for m in methods])
        wcase=w[w.backend==device].set_index("method")
        wk=("B0","B3-Fast","B5-Wielandt")
        vv=wcase.loc[list(wk),"time_ms"].to_numpy()
        for j,p in enumerate(v):
            color=[SLATE,RUST,OCHRE,TEAL][j]
            a.barh(j,p,height=.49,color=color,hatch=["","///","...",""][j],**BAR)
            s=ctx.record("Figure 10",f"{device} {methods[j]} 64 time",p,".1f","blind_summary.csv")
            r=ctx.record("Figure 10",f"{device} {methods[j]} 64 ratio",v[0]/p,".2f","blind_summary.csv","same 64-layout uniform AA mean / method mean")
            label(a,p,j,f"{s} ms\n{r}×",dx=4,ha="left")
        a.set(xlim=(0,v.max()*1.40),ylim=(3.68,-.66),yticks=range(4),yticklabels=names,xlabel="Wall time (ms)")
        b.set(xscale="log",xlim=(82,8.8e4),ylim=(2.65,-.65),yticks=range(3),yticklabels=exp,
              xlabel="Wall time (ms, log scale)")
        b.set_xticks([1e2,1e3,1e4],[r"$10^2$",r"$10^3$",r"$10^4$"])
        for j,p in enumerate(vv):
            b.barh(j,p-82,left=82,height=.49,color=(SLATE,NAVY,RUST)[j],hatch=("...","","///")[j],**BAR)
            s=ctx.record("Figure 10",f"{device} {wk[j]} 32 time",p,",.1f","wielandt_matched_work.csv")
            r=ctx.record("Figure 10",f"{device} {wk[j]} 32 ratio",vv[1]/p,".3f","wielandt_matched_work.csv","same 32-layout uniform AA mean / method mean")
            label(b,p,j,f"{s} ms\n{r}×",dx=4,ha="left")
        panel(a,chr(97+i*2),f"{device.upper()} · 64 layouts",grid="x",minor="x")
        panel(b,chr(98+i*2),f"{device.upper()} · 32 layouts",grid="x",minor="x")
    save(fig,ctx.out,"fig10_classical_acceleration")

def iaea(ctx):
    d=ctx.read("iaea_corrected_metrics.csv")
    fig=plt.figure(figsize=(MAIN_WIDTH,5.45),layout="constrained")
    g=fig.add_gridspec(3,2,height_ratios=(1,1,.16),width_ratios=(1,1.10))
    a,b,c,k=(fig.add_subplot(g[0,0]),fig.add_subplot(g[0,1]),fig.add_subplot(g[1,:]),fig.add_subplot(g[2,:]))
    k.set_axis_off()
    for prefix,color,label_ in (("iqsbox",RUST,"IQSBOX"),("venture_coarse",TEAL,"VENT.")):
        for metric,mark,ls,subtitle in (("max","s","-","Max"),("l2","o","--",r"$L_2$")):
            z=d[f"{prefix}_{metric}_pct"].to_numpy()
            a.plot([10,5],z,marker=mark,color=color,ls=ls,ms=4,label=f"{label_} {subtitle}")
            for h,v in zip((10,5),z):
                s=ctx.record("Figure 11",f"{prefix} {metric} h={h}",v,".3f","iaea_corrected_metrics.csv")
                label(a,h,v,s,dx=(4 if h==5 else -4),dy=(5 if prefix=="iqsbox" or metric=="l2" else 1),ha=("left" if h==5 else "right"),color=color)
    a.set(xlim=(12.8,2.3),ylim=(0,32),xticks=[10,5],xlabel="Cell size (cm)",ylabel="Assembly power error (%)")
    a.legend(ncol=2,loc="upper center",fontsize=7.65,handlelength=1.05,columnspacing=.46,borderpad=.08)
    panel(a,"a","Official power benchmark",minor="y")
    methods=("FNO-zero-shot","UNet3D-zero-shot","IAEA-FNO-AA","IAEA-UNet3D-AA")
    labels=("FNO transfer","U-Net transfer","FNO adapted","U-Net adapted")
    b.set(xlim=(.55,1.41),ylim=(3.56,-.55),yticks=range(4),yticklabels=labels,xlabel="Uniform AA / hybrid")
    accelerated(b,1.41)
    c.set(xlim=(0,181),ylim=(3.60,-.58),yticks=range(4),yticklabels=labels,xlabel="End-to-end time (ms)")
    baseline=[]
    for i,dev in enumerate(DEVICES):
        color=DEVCOL[i]
        v=ctx.summary("iaea",dev,"B3-Fast","official").deployable_ms_mean
        vt=ctx.record("Figure 11",f"official {dev} uniform AA time",v,".1f","iaea_summary.csv","official case B3-Fast")
        c.axvline(v,color=color,ls="--",lw=1.05,zorder=5)
        baseline.append(Line2D([],[],color=color,ls="--",label=f"{dev.upper()} B3-Fast ({vt} ms)"))
        for j,m in enumerate(methods):
            y=j+(.158 if i else -.158)
            one=ctx.pair("iaea",dev,m,family="rod-perturbations")
            interval(b,one.baseline_over_method,y,one.ci_low,one.ci_high,color,mark=("o","s")[i])
            s=ctx.record("Figure 11",f"rod variants {dev} {m}",one.baseline_over_method,".2f","iaea_paired.csv")
            label(b,one.ci_high,y,s+"×",dx=4,ha="left",color=color)
            ms=ctx.summary("iaea",dev,m,"official").deployable_ms_mean
            c.barh(y,ms,height=.245,color=color,hatch=("" if not i else "///"),**BAR)
            lab=ctx.record("Figure 11",f"official {dev} {m}",ms,".1f","iaea_summary.csv")
            label(c,max(ms,99) if i else ms,y,lab+" ms",dx=4,ha="left",color=color)
    k.legend(handles=[Line2D([],[],color=NAVY,marker="o",label="CPU"),
                      Line2D([],[],color=TEAL,marker="s",label="GPU"),*baseline],loc="center",ncol=2)
    panel(b,"b","Rod variants · 23 layouts",grid="both",minor="x")
    panel(c,"c","Official case · point estimates",grid="x",minor="x")
    save(fig,ctx.out,"fig11_public_iaea_benchmark")
