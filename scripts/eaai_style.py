"""Shared deterministic artwork settings for the EAAI paper."""
import os
from pathlib import Path
import re
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter
import numpy as np

NAVY, TEAL, RUST, OCHRE, PLUM, SLATE = "#1F4E6C","#1E7F6D","#B85A3A","#C28B2C","#6D598A","#64748B"
INK, EDGE, GRID = "#2B3440","#1E293B","#CBD5E1"
PAPER="#FFFFFF"
FAINT="#F1F5F9"
MINT="#EDF6F3"
TINT="#EBF1F5"
SAND="#F9F1E8"

directory=Path(os.environ.get("EAAI_FONT_DIR",Path(os.environ.get("WINDIR",""),"Fonts")))
for path in sorted(directory.glob("times*.ttf")):
    font_manager.fontManager.addfont(path)
family=font_manager.FontProperties(family="Times New Roman")
font_manager.findfont(family, fallback_to_default=False)
mpl.rcParams.update({
    "font.family":"Times New Roman","font.size":8.5,"mathtext.fontset":"stix",
    "axes.labelsize":9.5,"axes.titlesize":9.8,"axes.titleweight":"bold","axes.titlepad":6,
    "axes.edgecolor":INK,"axes.linewidth":.75,"axes.labelcolor":INK,
    "xtick.labelsize":8.5,"ytick.labelsize":8.5,"xtick.direction":"in","ytick.direction":"in",
    "xtick.top":True,"ytick.right":True,"xtick.color":INK,"ytick.color":INK,
    "xtick.major.size":3.0,"ytick.major.size":3.0,"xtick.minor.size":1.55,"ytick.minor.size":1.55,
    "xtick.major.width":.65,"ytick.major.width":.65,"xtick.minor.width":.5,"ytick.minor.width":.5,
    "axes.axisbelow":True,"grid.color":GRID,"grid.linestyle":"--","grid.alpha":.55,"grid.linewidth":.5,
    "legend.fontsize":8.1,"legend.frameon":False,"legend.handlelength":1.55,"legend.columnspacing":1.3,
    "legend.handletextpad":.40,"text.color":INK,"pdf.fonttype":42,"ps.fonttype":42,
    "savefig.dpi":300,"hatch.linewidth":.48,"lines.linewidth":1.25,
})
BAR={"edgecolor":EDGE,"linewidth":.50,"zorder":3}
MAIN_WIDTH=5.48
TEXT=7.8
CAPTION=8.2
FIXED_TIME="2026-12-05T00:00:00"
os.environ.setdefault("SOURCE_DATE_EPOCH","1796428800")

def subplots(height,rows=1,cols=1,**kwargs):
    fig,ax=plt.subplots(rows,cols,figsize=(MAIN_WIDTH,height),layout="constrained",squeeze=False,**kwargs)
    fig.get_layout_engine().set(w_pad=.042,h_pad=.050,wspace=.064,hspace=.085)
    return fig,ax

def panel(ax,letter,title,grid="y",minor="xy"):
    ax.set_title(f"({letter}) {title}",loc="left")
    if grid:
        ax.grid(True,axis=grid,zorder=0)
    for axis in minor:
        a=ax.xaxis if axis=="x" else ax.yaxis
        scale=ax.get_xscale() if axis=="x" else ax.get_yscale()
        if scale=="linear":
            a.set_minor_locator(AutoMinorLocator(2))
        elif scale=="log":
            a.set_minor_locator(LogLocator(subs=(2,5)))
            a.set_minor_formatter(NullFormatter())
    return ax

def label(ax,x,y,text,dx=0,dy=0,ha="center",va="center",color=INK,**kwargs):
    return ax.annotate(text,(x,y),xytext=(dx,dy),textcoords="offset points",ha=ha,va=va,
                       color=color,fontsize=TEXT,annotation_clip=False,**kwargs)

def accelerated(ax,xmax, xmin=1):
    ax.axvspan(xmin,xmax,color=TEAL,alpha=.08,zorder=0)
    ax.axvline(1,color=SLATE,lw=.8,ls=(0,(3,2)),zorder=1)

def proxy(color,label,hatch=""):
    return Patch(facecolor=color,edgecolor=EDGE,linewidth=.50,hatch=hatch,label=label)

def interval(ax,x,y,lo,hi,color,mark="o",**kwargs):
    return ax.errorbar(x,y,xerr=[[x-lo],[hi-x]],fmt=mark,color=color,markersize=4,
                       elinewidth=1.05,capsize=2.4,capthick=.9,zorder=4,**kwargs)

def canvas(ax,title=None):
    ax.set_axis_off()
    ax.set(xlim=(0,1),ylim=(0,1))
    if title:
        ax.set_title(title,loc="left")

def box(ax,x,y,w,h,caption,fill=TINT,accent=NAVY,fs=8.5,bold=False):
    artist=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.004,rounding_size=0.018",
                          linewidth=.72,edgecolor=accent,facecolor=fill,zorder=2)
    ax.add_patch(artist)
    ax.text(x+w*.5,y+h*.5,caption,fontsize=fs,fontweight="bold" if bold else "normal",
            ha="center",va="center",linespacing=1.03,color=INK,zorder=3)
    return artist

def arrow(ax,x1,y1,x2,y2,color=SLATE,rad=0,ls="-"):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=7,
                 color=color,lw=.85,connectionstyle=f"arc3,rad={rad}",zorder=1,linestyle=ls,shrinkA=1,shrinkB=1))

def save(fig,directory,name,tiff=False):
    directory.mkdir(parents=True,exist_ok=True)
    fig.savefig(directory/(name+".pdf"),facecolor=PAPER,metadata={"Creator":"Matplotlib",
                "Title":name,"Author":None,"Subject":None,"Keywords":None})
    fig.savefig(directory/(name+".png"),facecolor=PAPER,dpi=300)
    if tiff:
        fig.savefig(directory/(name+".tif"),facecolor=PAPER,dpi=300,pil_kwargs={"compression":"raw"})
    plt.close(fig)
