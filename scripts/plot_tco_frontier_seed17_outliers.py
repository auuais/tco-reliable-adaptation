"""Plot the signed frozen and equal-forty-update surface errors for all five seed-17 rooms."""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from run_tco_two_track_a_local import committed
from tco_final_ln_protocol import ROOT,read,seal,sha


FOLDER = ROOT/"results/tco_frontier_v1/forty_step/frozen"
SOURCE = FOLDER/"baselines_05.json"
SOURCE_SHA = "0ee7f09c8b8b23c795074dcdea56c470b4d4e038e671b4bec5f641167333b709"
DEST = FOLDER/"outliers_seed17"
ROOMS = [("eth3d","courtyard","Courtyard"),("eth3d","electro","Electro"),
         ("7scenes","office/seq-02","Office"),("7scenes","chess/seq-03","Chess"),("7scenes","fire/seq-03","Fire")]
METHODS = ["Frozen VGGT","Standard TCO40","Optimized TCO40"]
METRICS = ["accuracy_mm","completeness_mm"]
COLORS = ["#65696b","#33578a","#007b64"]
MARKS = ["o","s","D"]


def data():
    committed(SOURCE)
    if sha(SOURCE)!=SOURCE_SHA:
        raise ValueError("The signed five-room frozen baseline receipt changed")
    d=read(SOURCE)
    by_room={(p["dataset"],p["room"]):p for p in d["pairs"]}
    if d["terminal_pairs"]!=5 or len(d["pairs"])!=5 or set(by_room)!={r[:2] for r in ROOMS}:
        raise ValueError("Expected the complete five-room registered release")
    out=[]
    for dataset,room,name in ROOMS:
        p=by_room[dataset,room]
        f=p["frozen"]["scores"]["supplied"]
        if p["seed"]!=17 or f["valid_points"]!=p["frozen"]["valid_points"] or f["emitted_points"]!=p["frozen"]["emitted_points"]:
            raise ValueError("Missing seed-17 frozen matched surface")
        cells=[dict(method=METHODS[0],status="completed",mm={k:f[k] for k in METRICS},frozen_point_sha256=f["point_sha256"])]
        for i,arm in enumerate(("Full40","PackedStorage40"),1):
            r=p["adapted"][arm]; status=r["status"]
            if status=="completed":
                e=r["endpoints"]["supplied"]
                if (not e["matched"] or e["frozen_readout"]!="supplied" or any(e["frozen_mm"][k]!=f[k]
                    or not math.isfinite(e["mm"][k]) or e["mm"][k]<=0 for k in METRICS)):
                    raise ValueError("Standard/optimized error is not paired with the frozen readout")
                cells.append(dict(method=METHODS[i],status=status,mm=e["mm"],score_sha256=e["score_sha256"],
                                  surface_receipt_sha256=e["surface_receipt_sha256"]))
            elif status=="timeout" and not r["endpoints"] and r["attempts"][-1]["status"]=="timeout":
                cells.append(dict(method=METHODS[i],status=status,mm=None,terminal_sha256=r["terminal_sha256"],
                                  watchdog_seconds=r["attempts"][-1]["watchdog_seconds"]))
            else:
                raise ValueError("Unexpected or ambiguous terminal outcome")
        out.append(dict(dataset=dataset,room=room,label=name,seed=17,methods=cells))
    return dict(source_sha256=SOURCE_SHA,source_file=SOURCE.relative_to(ROOT).as_posix(),readout="supplied",scale="final",
                metrics=METRICS,units="mm",rooms=out)


def draw(result,folder):
    plt.rcParams.update({"font.family":"DejaVu Sans","pdf.fonttype":42,"font.size":9.5})
    ink="#122b36"; secondary="#52636c";grid="#d4dfe2"
    fig,axes=plt.subplots(1,2,figsize=(11.6,6.5),sharex=True,sharey=True)
    fig.subplots_adjust(left=.135,right=.975,top=.739,bottom=.235,wspace=.14)
    fig.text(.035,.946,"Reconstruction error against ground truth",fontsize=21,weight="bold",color=ink)
    fig.text(.036,.889,"Five views per room   ·   Adaptation seed 17   ·   Supplied cameras and final depth scale",
             fontsize=11,color=secondary)
    h=[Line2D([],[],ls="none",marker=mark,markersize=7,mec=c,mew=1.35,
              mfc="white" if i==0 else c,label=METHODS[i]) for i,(mark,c) in enumerate(zip(MARKS,COLORS))]
    fig.legend(handles=h,loc="center left",bbox_to_anchor=(.025,.826),ncol=3,frameon=False,
               handletextpad=.35,columnspacing=1.8,labelcolor=ink)
    offsets=(.28,0,-.28)
    for j,ax in enumerate(axes):
        metric=METRICS[j]
        ax.set_xscale("log");ax.set_xlim(10,1740);ax.set_ylim(-.55,4.55)
        ax.xaxis.set_major_locator(FixedLocator([10,20,50,100,200,500,1000]))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_: f"{x:,.0f}"))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_axisbelow(True);ax.grid(axis="x",color=grid,lw=.65)
        ax.axhline(2.5,lw=.95,color=grid)
        for edge in ("left","top","right"): ax.spines[edge].set_visible(False)
        ax.spines["bottom"].set_color(grid)
        ax.set_title(("Accuracy error","Completeness error")[j],color=ink,fontsize=13,weight="bold",loc="left",pad=11)
        ax.tick_params(axis="x",length=3,color=grid,labelcolor=secondary,pad=5)
        ax.tick_params(axis="y",length=0,pad=8,labelcolor=ink,labelsize=10.5)
        ax.set_yticks([4,3,2,1,0])
        ax.set_yticklabels([r["label"]+(" †" if any(c["status"]=="timeout" for c in r["methods"]) else "")
                            for r in result["rooms"]])
        for idx,r in enumerate(result["rooms"]):
            for i,cell in enumerate(r["methods"]):
                if cell["status"]!="completed":
                    continue
                x=cell["mm"][metric];y=4-idx+offsets[i]
                ax.plot(x,y,marker=MARKS[i],ls="none",ms=5.8,mec=COLORS[i],mew=1.25,
                        mfc="white" if i==0 else COLORS[i],zorder=3)
                ax.annotate(f"{x:.1f}" if x<100 else f"{x:.0f}",(x,y),xytext=(6,0),textcoords="offset points",
                            ha="left",va="center",size=8.15,color=COLORS[i])
    for name,group_y in (("ETH3D",3.5),("7-Scenes",1)):
        y=fig.transFigure.inverted().transform(axes[0].transData.transform((10,group_y)))[1]
        fig.text(.04,y,name,rotation=90,ha="center",va="center",color=secondary,fontsize=8.2)
    fig.text(.55,.157,"Mean nearest-surface distance (mm, logarithmic scale)   ·   Lower is better",
             ha="center",color=ink,fontsize=10)
    fig.text(.036,.093,"†  Standard TCO40 timed out after 600 s in Office and Chess. Those two reconstructions have no measured error.",
             color=ink,fontsize=9)
    fig.text(.036,.046,"Accuracy measures reconstruction to reference. Completeness measures reference to reconstruction. Both use the same alignment and reference mask.",
             color=secondary,fontsize=8.6)
    fig.savefig(folder/"absolute_errors.png",dpi=210,facecolor="white")
    fig.savefig(folder/"absolute_errors.pdf",facecolor="white",metadata={"Creator":"TCO research","CreationDate":None,"ModDate":None})
    plt.close(fig)


if __name__=="__main__":
    result=data()
    DEST.mkdir(parents=True,exist_ok=True)
    draw(result,DEST)
    result.update(plot_code_sha256=sha(Path(__file__)),artifact_sha256={p.name:sha(p) for p in
                  (DEST/"absolute_errors.pdf",DEST/"absolute_errors.png")})
    seal(DEST/"figure_receipt.json",result)
