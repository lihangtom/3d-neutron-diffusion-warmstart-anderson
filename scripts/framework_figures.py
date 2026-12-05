"""Vector schematic and graphical abstract built from archived inputs."""
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np
from eaai_style import *

MATERIALS=("#EFF3F6","#ADC4D0","#7CA1B4",NAVY,RUST)
MESH=ListedColormap(MATERIALS)
BN=BoundaryNorm(np.arange(6)-.5,5)

def fields(ctx):
    src=[]
    for name in ("layout_4x4","layout_6x6"):
        with np.load(ctx.art/(name+".npz"),allow_pickle=False) as z:
            sa=z["inputs"][3]
            levels=np.array([.019,.079,.080,.081,.120])
            k=np.argmin(abs(sa[...,None]-levels),axis=-1)
            assert np.max(abs(sa-levels[k]))<1e-6
            assert int(z["family"]) in [4,6] and np.any(k==4)
            src.append(k)
    with np.load(ctx.data/"iaea_official_h10.npz",allow_pickle=False) as z:
        assert z["region"].shape==(38,17,17)
        # Group the two rodded regions in the same plotted color.
        region=np.array([1,2,4,0,4])[z["region"]]
        region=np.ma.array(region,mask=~z["active"][1:-1,1:-1,1:-1])
    return *src,region

def map_axes(parent,rect,arr,title="",outline=True):
    a=parent.inset_axes(rect)
    a.pcolormesh(arr,cmap=MESH,norm=BN,shading="flat",linewidth=0,antialiased=False)
    a.set(aspect="auto",xticks=[],yticks=[])
    if not outline:
        a.set_axis_off()
    if title:
        a.set_title(title,loc="center",fontsize=8.3,fontweight="normal",pad=3)
    return a

def rod_plane(k):
    z,y,x=np.argwhere(k==4).T
    return int(x[len(x)//2]),int(np.max(z)-1)

def framework(ctx):
    k4,k6,region=fields(ctx)
    fig=plt.figure(figsize=(MAIN_WIDTH,5.93))
    a=fig.add_axes([.035,.606,.93,.347]);canvas(a,"(a) Synthetic and public three-dimensional cores")
    col,z=rod_plane(k6)
    map_axes(a,(.012,.225,.214,.61),k4[z],"Synthetic 4×4")
    k=map_axes(a,(.263,.225,.214,.61),k6[z],"Synthetic 6×6")
    k.axvline(col+.5,color=EDGE,lw=.75,ls=(0,(2,2)))
    k.text(.05,.04,"x–y",transform=k.transAxes,fontsize=TEXT,color=EDGE)
    v=map_axes(a,(.515,.225,.200,.61),k6[:,:,col],"Axial cut")
    v.text(.05,.04,"y–z",transform=v.transAxes,fontsize=TEXT,color=EDGE)
    ia=map_axes(a,(.762,.225,.214,.61),region[31],"IAEA ID.11-A1",False)
    ia.set(xlim=(0,17),ylim=(0,17))
    ia.plot([0,17],[0,0],color=NAVY,ls="--",lw=1.45,clip_on=False)
    ia.plot([0,0],[0,17],color=NAVY,ls="--",lw=1.45,clip_on=False)
    ia.plot([17,17,15,15,13,13,11,11,7,7,0],[0,7,7,11,11,13,13,15,15,17,17],
            color=RUST,lw=1,clip_on=False)
    a.legend(handles=[proxy(MATERIALS[0],"Reflector"),proxy(MATERIALS[1],"Fuel 1"),
                      proxy(MATERIALS[2],"Fuel 2"),proxy(MATERIALS[3],"Fuel 3 (synthetic)"),
                      proxy(RUST,"Rod"),Line2D([],[],ls="--",color=NAVY,label="Reflecting faces"),
                      Line2D([],[],color=RUST,label="Robin vacuum")],
            loc="lower center",bbox_to_anchor=(.5,-.023),ncol=4,columnspacing=.75,
            handlelength=1.17,fontsize=7.7)
    b=fig.add_axes([.035,.345,.93,.205]);canvas(b,"(b) Solver-aware warm-start architectures")
    b.text(.01,.89,"16-channel material and coordinate features → radial stem with full axial resolution",fontsize=8.3)
    for y,title,mid,mem,c,fill in (
        (.52,"3D FNO","4 spectral blocks + global basis","509k · 1.04 GFLOP",NAVY,TINT),
        (.17,"3D U-Net","4-scale skips (24³ → 3³ → 24³)","544k · 1.01 GFLOP",TEAL,MINT)):
        box(b,.014,y,.197,.223,title,fill,c,bold=True)
        arrow(b,.214,y+.111,.257,y+.111,c)
        box(b,.262,y,.492,.223,mid+"\n"+mem,fill,c,fs=8.15)
        arrow(b,.755,y+.111,.802,y+.111,c)
    box(b,.807,.162,.174,.585,"Softplus\n× mask\n\n2 fluxes",FAINT,SLATE,8.35)
    # Arithmetics are profile-based estimates and share a ledger with Fig. 9.
    for m in ("D2","UNet3D"):
        p=ctx.profile[m]
        ctx.record("Figure 1",m+" parameters (k)",p.parameters/1000,".0f","architecture_profile.csv")
        ctx.record("Figure 1",m+" GFLOP",p.approx_arithmetic_flops/1e9,".2f","architecture_profile.csv")
    c=fig.add_axes([.035,.05,.93,.24]);canvas(c,"(c) Zero-calibration ring-buffer Anderson loop")
    box(c,.006,.565,.231,.24,"Physical source step\n2-group Jacobi–PCG",TINT,NAVY)
    box(c,.28,.565,.205,.24,"Ring history\nAA(4,7)",MINT,TEAL)
    box(c,.528,.565,.205,.24,"Least-squares\nmixing",MINT,TEAL)
    box(c,.776,.565,.213,.24,"Positivity and\nresidual safeguards",SAND,RUST,8.1)
    for x1,x2 in ((.237,.28),(.485,.528),(.733,.776)):
        arrow(c,x1,.685,x2,.685)
    c.plot([.886,.886,.122],[.565,.402,.402],lw=.85,color=SLATE)
    arrow(c,.122,.402,.122,.557)
    c.text(.503,.425,"Use accepted candidate, otherwise keep the physical step",ha="center",
           color=INK,fontsize=8.1,bbox={"facecolor":PAPER,"edgecolor":"none","pad":1})
    box(c,.28,.047,.52,.183,r"Physical joint stop $10^{-8}$ → offline verification",MINT,TEAL,bold=True)
    arrow(c,.122,.396,.122,.144)
    arrow(c,.122,.144,.275,.144)
    save(fig,ctx.out,"fig1_framework_and_core_geometry")

def graphical(ctx):
    k4,k6,_=fields(ctx)
    fig=plt.figure(figsize=(6.25,2.5))
    widths=(.309,.315,.306)
    xstarts=(.019,.346,.679)
    accents=(NAVY,TEAL,NAVY)
    titles=("(1) 3D core & slow modes","(2) Solver-aware pipeline","(3) Verified deployment")
    for x,w,c in zip(xstarts,widths,accents):
        fig.add_artist(Rectangle((x,.05),w,.902,transform=fig.transFigure,facecolor=FAINT,
                                 edgecolor=GRID,lw=.65,zorder=-1))
        fig.add_artist(Rectangle((x,.929),w,.023,transform=fig.transFigure,facecolor=c,
                                 edgecolor="none",zorder=-1))
    aa=[fig.add_axes([x+.012,.076,w-.024,.758]) for x,w in zip(xstarts,widths)]
    for a,title in zip(aa,titles):
        canvas(a,title)
    a,b,c=aa
    col,z=rod_plane(k6)
    map_axes(a,(.025,.60,.42,.34),k6[z],"Radial")
    map_axes(a,(.557,.60,.42,.34),k6[:,:,col],"Axial")
    inset=a.inset_axes((.19,.12,.78,.382))
    tr=ctx.read("gate3_trajectories.csv")
    for method,name,color,ls in [("B0","Uniform SI",SLATE,"-"),("B2","D2 + SI",NAVY,"--"),("FNO-AA","D2 + AA",TEAL,"-")]:
        g=tr.query("method==@method")
        inset.semilogy(g.equiv,g.source_error,label=name,color=color,ls=ls,lw=1.06)
    inset.set(xlabel="Fine-grid applications",ylabel=None,xlim=(0,280),ylim=(2e-8,1.2))
    inset.xaxis.label.set_size(7.7)
    inset.tick_params(labelsize=7.0, length=2)
    inset.set(yticks=[1e-2,1e-5,1e-8],xticks=[0,100,200])
    inset.grid(True,zorder=0)
    a.legend(*inset.get_legend_handles_labels(),fontsize=7.25,loc="center",bbox_to_anchor=(.505,.546),
             handlelength=.9,columnspacing=.55,handletextpad=.27,ncol=3)
    a.text(.012,.305,"Relative source error",rotation=90,ha="center",va="center",fontsize=7.45)
    stages=[
        (.826,"3D material and geometry",TINT,NAVY),
        (.630,"3D FNO / 3D U-Net\nsoftplus × mask",TINT,NAVY),
        (.434,"Ring-buffer AA(4,7)\nresidual & positivity checks",MINT,TEAL),
        (.238,"Matrix-free 2-group PCG",TINT,NAVY),
        (.047,r"Verified solution ($10^{-8}$ stop)",MINT,TEAL),
    ]
    for j,(y,t,fill,color) in enumerate(stages):
        box(b,.04,y,.850,.146,t,fill,color,fs=7.7,bold=j in (0,4))
        if j:
            arrow(b,.466,stages[j-1][0],.466,y+.146)
    b.plot([.891,.974,.974],[.31,.31,.507],color=TEAL,lw=.85,zorder=2)
    arrow(b,.974,.507,.894,.507,TEAL)
    c.text(.045,.97,"FNO hybrid · matched retiming",fontsize=8.2,color=NAVY,fontweight="bold",va="top")
    for iy,(base,name) in enumerate((("B0","vs uniform source iteration"),("B3-Fast","vs uniform Anderson"))):
        y=.756-iy*.285
        c.text(.044,y+.116,name,fontsize=8,va="bottom")
        helpvals=[]
        for j,device in enumerate(("cpu","gpu")):
            row=ctx.pair("blind",device,"D2-AA-Matched",base)
            helpvals.append(row.baseline_over_method)
            yy=y-.084*j
            c.add_patch(Rectangle((.046,yy-.015),.37*helpvals[-1]/(11 if iy==0 else 1.4),.054,
                                  facecolor=(NAVY,TEAL)[j],edgecolor=EDGE,lw=.35))
            v=ctx.record("Graphical abstract",f"{base}, {device}",row.baseline_over_method,".2f","blind_paired.csv",f"pooled/all, D2-AA-Matched / {base}")
            c.text(.45,yy+.008,f"{v}× {device.upper()}",va="center",fontsize=8.65,fontweight="bold")
    wins=int(ctx.pair("blind","cpu","D2-AA-Matched").method_faster)
    assert wins==int(ctx.pair("blind","gpu","D2-AA-Matched").method_faster)
    u=[100*(ctx.pair("blind",d,"UNet3D-AA-Matched","D2-AA-Matched").baseline_over_method-1) for d in ("cpu","gpu")]
    up=[ctx.record("Graphical abstract",f"U-Net throughput gain {d}",v,".1f","blind_paired.csv","100 × (FNO wall time / U-Net wall time − 1)") for d,v in zip(("cpu","gpu"),u)]
    t=ctx.read("ood_timing.csv"); n=int(t.accepted.sum()); assert n==len(t)
    c.text(.045,.274,f"{wins}/{wins} faster on both devices",fontweight="bold",fontsize=8.15,color=TEAL)
    c.text(.045,.189,f"U-Net: +{up[0]}% / +{up[1]}% throughput",fontsize=7.9)
    c.text(.045,.106,"OOD: 100% of runs verified",fontsize=8.1)
    c.text(.045,.030,"Public IAEA ID.11-A1 verified",fontsize=7.95)
    ctx.record("Graphical abstract","OOD verified (%)",100*n/len(t),".0f","ood_timing.csv")
    ctx.record("Graphical abstract","layouts faster per device",wins,"d","blind_paired.csv")
    save(fig,ctx.out.parent,"Graphical_Abstract_EAAI",tiff=True)
