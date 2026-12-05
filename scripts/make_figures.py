"""Regenerate all 12 EAAI figures from immutable archive data."""
import argparse
import json
from pathlib import Path
import pandas as pd
from framework_figures import framework,graphical
from experimental_figures import scale,ceiling,subspace,tolerance,walltime,scatter
from deployment_figures import ood,architecture,classical,iaea

class FigureInputs:
    def __init__(self,data,out):
        self.data=data
        self.art=data/"artwork"
        self.out=out
        self.measures=[]
        self.frames={}
        self.profile={m:g.iloc[0] for m,g in self.read("architecture_profile.csv").groupby("model")}
    def read(self,name):
        if name not in self.frames:
            p=self.data/name
            self.frames[name]=pd.read_csv(p if p.is_file() else self.art/name)
        return self.frames[name]
    def record(self,figure,quantity,value,fmt,file,selection="See plotting function for row selector"):
        if fmt=="d":
            value=int(value)
        else:
            value=float(value)
        rendered=format(value,fmt)
        self.measures.append(dict(figure=figure,quantity=quantity,value=value,format=fmt,
                                  display=rendered,file=file,selection=selection))
        return rendered
    def pair(self,stage,device,method,baseline="B3-Fast",family="all"):
        q=self.read(stage+"_paired.csv")
        r=q.loc[(q.scope=="pooled")&(q.backend==device)&(q.method==method)&(q.baseline==baseline)&(q.family==family)]
        assert len(r)==1
        return r.iloc[0]
    def summary(self,stage,device,method,family="all"):
        q=self.read(stage+"_summary.csv")
        r=q.loc[(q.scope=="pooled")&(q.backend==device)&(q.method==method)&(q.family==family)]
        assert len(r)==1
        return r.iloc[0]

if __name__=="__main__":
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=root/"data")
    p.add_argument("--figures",type=Path,default=root/"figures")
    p.add_argument("--audit",type=Path,default=root/"data/figure_numbers.json")
    p.add_argument("--part",choices=("all","mechanism","controls","graphical"),default="all")
    opt=p.parse_args()
    ctx=FigureInputs(opt.data,opt.figures)
    sets=dict(mechanism=(framework,scale,ceiling,subspace,tolerance,walltime,scatter),
              controls=(ood,architecture,classical,iaea),graphical=(graphical,))
    if opt.part=="all":
        import subprocess
        import sys
        import tempfile
        opt.audit.parent.mkdir(parents=True,exist_ok=True)
        combined=[]
        with tempfile.TemporaryDirectory(dir=opt.audit.parent) as cache:
            for part in sets:
                report=Path(cache)/(part+".json")
                subprocess.run([sys.executable,"-B",__file__,"--part",part,"--data",str(opt.data),
                                "--figures",str(opt.figures),"--audit",str(report)],check=True)
                combined.extend(json.loads(report.read_text(encoding="utf8")))
        opt.audit.write_text(json.dumps(combined,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
        raise SystemExit()
    for plot in sets[opt.part]:
        plot(ctx)
        print(plot.__name__,flush=True)
    opt.audit.parent.mkdir(parents=True,exist_ok=True)
    opt.audit.write_text(json.dumps(ctx.measures,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
