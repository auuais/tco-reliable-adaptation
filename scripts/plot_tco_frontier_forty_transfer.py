"""Export absolute 40-update outcomes and matched 10-to-40 transfer figures."""
import argparse
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

from report_tco_frontier_forty_transfer import FIELDS, FORTY, NAMES, OUTPUTS, STAGES, performance, sources
from tco_final_ln_protocol import seal


INK, MUTED, GRID = "#182b35", "#516570", "#dce4e6"
ORDINARY, PACKED = "#334e71", "#007a65"
TEN, FORTY_COLOR = "#67509b", "#007a65"
OUT_NAMES = {"native":"Predicted cameras", "supplied":"Supplied cameras"}
ABS_TITLES = ("Accuracy error (mm)", "Completeness error (mm)", "Scene time (s)", "Peak live memory (GiB)")
REL_TITLES = ("Accuracy error change (%)", "Completeness error change (%)", "Scene speedup (×)", "Peak memory saved (%)")


def count(group):
    return sum(map(len,group.values()))


def to_display(value, idx, transfer):
    if transfer:
        return (100*(value-1), 100*(value-1), 1/value, 100*(1-value))[idx]
    return value / 2**30 if idx == 3 else value


def number(x, _):
    return f"{x:,.0f}" if abs(x)>=100 or float(x).is_integer() else f"{x:.2g}"


def values(cmp, room, idx, side):
    m=FIELDS[idx]
    if room is None:
        return cmp["metrics"].get(m,{}).get({"control":"equal_room_control","candidate":"equal_room_candidate","ratio":"ratio"}[side])
    return cmp["per_room"].get(room,{}).get(m,{}).get(side)


def styled_axis(ax, limits, log):
    a,b = limits
    if log and a > 0:
        ax.set_xscale("log")
        log_low,log_high = math.log10(a), math.log10(b)
        extent=max(log_high-log_low,.13)
        lo,hi=10**(log_low-.1*extent),10**(log_high+.1*extent)
        ticks=[coef*10**p for p in range(math.floor(math.log10(lo))-1,math.ceil(math.log10(hi))+1)
               for coef in (1,2,5) if lo <= coef*10**p <= hi]
        if len(ticks)<2:
            ticks=list(np.geomspace(a,b,3)) if b>a else [a]
        if len(ticks)>6:
            ticks=ticks[::math.ceil(len(ticks)/6)]
        ax.set_xlim(lo,hi)
        ax.set_xticks(ticks)
        ax.minorticks_off()
    else:
        extent=max(b-a, max(abs(a),abs(b))*.08,1e-3)
        ax.set_xlim(a-.09*extent,b+.09*extent)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_formatter(FuncFormatter(number))


def figure(data, folder, transfer):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9, "pdf.fonttype":42,
                         "axes.unicode_minus":True, "axes.labelcolor":INK})
    available=data["matched_pairs" if transfer else "forty_pairs"]
    rooms=[r for r in NAMES if r in data["target"]]
    slots=rooms+([None] if len(rooms)>1 else [])
    positions=np.arange(len(slots)-1,-1,-1)
    height=6.4 if len(rooms)<=2 else 8.4
    fig,axes=plt.subplots(2,4,figsize=(14.2,height),sharex="col",squeeze=False)
    fig.subplots_adjust(left=.174,right=.975,top=.724,bottom=.170,hspace=.48,wspace=.28)
    title="Does the ten-update advantage persist at forty?" if transfer else "Standard and optimized TCO at forty updates"
    subtitle=("Equal-update method effects on identical room/seed cases at both horizons" if transfer else
              "Absolute reconstruction errors and measured resource use on the RTX 3080")
    fig.text(.026,.944,title,fontsize=21,weight="bold",color=INK,va="center")
    fig.text(.027,.885,f"{data['stage']}   ·   {subtitle}",fontsize=11.4,color=MUTED,va="center")
    labels=("10 updates","40 updates") if transfer else ("Standard TCO","Packed weights + source-view storage")
    colors=(TEN,FORTY_COLOR) if transfer else (ORDINARY,PACKED)
    markers=("o","D")
    handles=[Line2D([],[],ls="none",marker=markers[i],markersize=7,color=colors[i],
                    markerfacecolor="white" if i==0 else colors[i],markeredgewidth=1.6,label=labels[i]) for i in (0,1)]
    fig.legend(handles=handles,loc="center left",bbox_to_anchor=(.018,.825),frameon=False,ncol=2,handletextpad=.3,
               columnspacing=1.6,fontsize=10)
    fig.text(.975,.825,f"Paired cases   {count(available)} / {data['milestone']}",ha="right",va="center",color=MUTED)
    ranges=[[] for _ in FIELDS]
    for i,endpoint in enumerate(OUTPUTS):
        table=data["transfer"][endpoint]["horizons"] if transfer else data["forty"][endpoint]
        rowtop=axes[i,0].get_position().y1
        fig.text(.026,rowtop+.014,OUT_NAMES[endpoint],color=INK,weight="bold",fontsize=11,va="bottom")
        for j,field in enumerate(FIELDS):
            ax=axes[i,j]
            ax.set_axisbelow(True)
            ax.grid(axis="x",color=GRID,lw=.55)
            for side in ("top","right","left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(GRID)
            ax.tick_params(axis="y",length=0,pad=5,labelsize=9,labelcolor=INK)
            ax.tick_params(axis="x",length=3,color=GRID,labelcolor=MUTED,labelsize=8,labelbottom=True,pad=2)
            if i==0:
                ax.set_title((REL_TITLES if transfer else ABS_TITLES)[j],loc="left",fontweight="bold",color=INK,fontsize=10.2,pad=12)
            ax.set_yticks(positions)
            ax.set_yticklabels([(NAMES[r]+"  "+str(len(available.get(r,[])))+"/"+str(len(data["target"][r]))) if r else "Room mean"
                                for r in slots] if j==0 else [""]*len(slots))
            ax.set_ylim(-.62,len(slots)-.38)
            if len(rooms)>1:
                ax.axhline(.5,color=GRID,lw=.8)
            if transfer:
                base=(0,0,1,0)[j]
                target=(5,5,1.25,20)[j]
                ax.axvline(base,color="#87959b",lw=.9,zorder=1)
                ax.axvline(target,color="#ad7027",lw=1,ls=(0,(3,3)),zorder=1)
                ranges[j]+=[base,target]
            for y,r in zip(positions,slots):
                if transfer:
                    vals=[values(table[s],r,j,"ratio") for s in ("10","40")]
                else:
                    vals=[values(table,r,j,arm) for arm in ("control","candidate")]
                if any(v is None for v in vals):
                    ax.text(.02,y,"unavailable",transform=ax.get_yaxis_transform(),color=MUTED,fontsize=8,va="center")
                    continue
                xs=[to_display(v,j,transfer) for v in vals]
                ranges[j].extend(xs)
                ax.plot(xs,[y+.10,y-.10],color="#aab6bc",lw=1.15,zorder=2)
                for k in (0,1):
                    ypos=y+(.10 if k==0 else -.10)
                    if transfer and r is None:
                        horizon=table[("10","40")[k]]
                        if horizon["upper_bounds_displayed"]:
                            m=horizon["metrics"][field]
                            ends=sorted(to_display(m[q],j,True) for q in ("lower_95","upper_95"))
                            ax.hlines(ypos,*ends,color=colors[k],linewidth=1.4,zorder=2)
                            ax.vlines(ends,ypos-.06,ypos+.06,color=colors[k],linewidth=.9,zorder=2)
                            ranges[j].extend(ends)
                    ax.plot(xs[k], ypos,marker=markers[k],ls="none",
                            markerfacecolor="white" if k==0 else colors[k],markeredgecolor=colors[k],markeredgewidth=1.3,
                            ms=6.2 if r is None else 5.5,zorder=3)
    for j,vals in enumerate(ranges):
        log = ((not transfer and j in (0,1,2)) or (transfer and j==2))
        if vals:
            styled_axis(axes[0,j],(min(vals),max(vals)),log)
    if transfer:
        a,b=count(data["ten_pairs"]),count(data["forty_pairs"])
        line1=f"{a}/{data['milestone']} ten-update and {b}/{data['milestone']} forty-update pairs returned both surfaces. {count(available)} matched across horizons."
        interval=any(data["transfer"][ep]["horizons"]["40"]["upper_bounds_displayed"] for ep in OUTPUTS)
        line2="Dashed guides mark +5% error, 1.25× speedup and 20% peak saving. " + ("Room-mean bars span the 5th to 95th paired bootstrap percentiles." if interval else "Each room has equal weight. The first two pilot releases show descriptive values only.")
    else:
        line1="Accuracy measures predicted-to-reference distance. Completeness measures reference-to-predicted distance. Smaller is better for all four quantities."
        line2="Room labels give observed / assigned paired seeds. The summary is the equal-room mean of arm medians. Both arms use five views, 40 Adam updates and local LR 0.0003."
    if "deadlines" in data:
        fig.text(.027,.120,"Forty-update cutoffs were 3,600 s for Courtyard seed 17 and 600 s for each later case. Timeouts yield missing geometry.",
                 color=MUTED,fontsize=8.5,va="center")
    fig.text(.027,.094,line1,color=INK,fontsize=9.2,va="center")
    fig.text(.027,.049,line2,color=MUTED,fontsize=8.8,va="center")
    stem="ten_to_forty" if transfer else "forty_standard_vs_packed"
    fig.savefig(folder/(stem+".png"),dpi=180,facecolor="white")
    fig.savefig(folder/(stem+".pdf"),facecolor="white",metadata={"Creator":"TCO research","CreationDate":None,"ModDate":None})
    plt.close(fig)


def fmt(v, q=2):
    return "—" if v is None else f"{v:,.{q}f}"


def summary(data):
    n=data["milestone"]
    target=count(data["target"])
    n10,n40,both=(count(data[k]) for k in ("ten_pairs","forty_pairs","matched_pairs"))
    lines=[f"# {data['stage']} · ten and forty updates", "",
           f"The standard and packed 40-update methods both returned scored surfaces for **{n40}/{target}** room/seed pairs. The corresponding original 10-update comparison returned **{n10}/{target}**. **{both}/{target}** have all four outputs, identical signed frames and reference support, and matching first-ten source permutations.",
           "", "Both arms use the same five views, 384 trainable adapter tensors and local learning rate of 0.0003. The authors' published 40-step setting uses 0.001. The supplied-camera readout uses provided camera calibration. The native readout uses the model's predicted cameras.",
           "", "## Absolute forty-update results", "",
           "| Readout | Method | Accuracy ↓ (mm) | Completeness ↓ (mm) | Scene time ↓ (s) | Peak live ↓ (GiB) |",
           "|---|---|---:|---:|---:|---:|"]
    for ep in OUTPUTS:
        for key,name in (("equal_room_control","Standard 40"),("equal_room_candidate","Packed 40")):
            fields=data["forty"][ep]["metrics"]
            vals=[(fields[f][key]/2**30 if f==FIELDS[3] else fields[f][key]) if fields else None for f in FIELDS]
            lines.append("| "+" | ".join([OUT_NAMES[ep],name,*[fmt(v) for v in vals]])+" |")
    lines+=["", "Each column is the equal-room mean of the arm's available within-room medians. The speedup below uses room ratios before averaging. [40-update figure (PDF)](forty_standard_vs_packed.pdf) · [PNG](forty_standard_vs_packed.png)",
            "", "## Does the ten-update result transfer?", "",
            "| Readout | Updates | Accuracy error change | Completeness error change | Scene speedup | Peak saving |",
            "|---|---:|---:|---:|---:|---:|"]
    for ep in OUTPUTS:
        for s in ("10","40"):
            fields=data["transfer"][ep]["horizons"][s]["metrics"]
            vals=performance([fields[f]["ratio"] for f in FIELDS]) if fields else None
            numbers=["—"]*4 if vals is None else [f"{vals[0]:+.2f}%",f"{vals[1]:+.2f}%",f"{vals[2]:.3f}×",f"{vals[3]:.2f}%"]
            lines.append("| "+" | ".join([OUT_NAMES[ep],s,*numbers])+" |")
    primary=data["forty"]["supplied"]["metrics"]
    if primary:
        e1,e2,speed,saving=performance([primary[f]["ratio"] for f in FIELDS])
        quality="met" if max(e1,e2)<=5+1e-12 else "missed"
        practical="met" if speed>=1.25 and saving>=20 else "missed"
        lines+=["", f"Across the {n40} available 40-update pairs, the primary supplied-camera point estimate **{quality} the two 5% error limits** ({e1:+.2f}% accuracy and {e2:+.2f}% completeness) and **{practical} the combined resource target** ({speed:.3f}× speedup and {saving:.2f}% peak saving)."]
    if both:
        for ep in OUTPUTS:
            d=data["transfer"][ep]["change_40_minus_10"]
            def change(key,unit):
                v=d[key]
                interval=(f" (95% interval {v['two_sided_95_low']:+.3f} to {v['two_sided_95_high']:+.3f})"
                          if "two_sided_95_low" in v else "")
                return f"{v['change']:+.3f}{unit}"+interval
            lines+=["", f"For {OUT_NAMES[ep].lower()}, speedup changed by **{change('scene_seconds','×')}** and peak saving by **{change('peak_allocated_bytes',' percentage points')}** from 10 to 40 updates."]
    lines+=["", "[Matched-horizon figure (PDF)](ten_to_forty.pdf) · [PNG](ten_to_forty.png)",
            "", "## Coverage and uncertainty", ""]
    if "deadlines" in data:
        d=data["deadlines"]
        k=count(d["delivered_both_within_600s"])
        lines+=[f"Courtyard seed 17 retained 3,600 seconds per forty-update arm. Every later forty-update arm received 600 seconds. The original ten-update runs allowed up to two 1,200-second attempts. Across forty-update arms, **{k}/{target}** pairs returned both surfaces within 600 seconds of occupied wall time, including teardown. This count applies the same rule to the first pair.", ""]
        common=d["metrics_both_within_600s"]["supplied"]
        if common:
            a,c,t,m=performance([common[f] for f in FIELDS])
            lines+=[f"On those {k} common-time pairs, forty-update supplied-camera results are {a:+.2f}% accuracy error, {c:+.2f}% completeness error, {t:.3f}× speedup and {m:.2f}% peak saving.", ""]
    for ep in OUTPUTS:
        c=data["forty"][ep]
        if c["upper_bounds_displayed"]:
            upper=[c["metrics"][f]["upper_95"] for f in FIELDS]
            lines.append(f"- At 40 updates with {OUT_NAMES[ep].lower()}, one-sided 95% upper packed/standard ratios are {upper[0]:.4f} for accuracy error, {upper[1]:.4f} for completeness error, {upper[2]:.4f} for scene time and {upper[3]:.4f} for peak live memory.")
    if n<=2:
        lines.append("The first ETH3D pair(s) are a prespecified interim check. With at most two rooms at one seed, the figures are descriptive and omit inferential intervals.")
    elif n==5:
        lines.append("Each room contributes at most one seed. Displayed percentile bounds reflect between-room variability. Seed variability requires the three-seed replication.")
    else:
        lines.append("The registered paired hierarchy resamples rooms and then seeds. The change intervals reuse each draw across both horizons and both methods. Failed pairs leave unknown outcomes. All estimates are conditional on their stated coverage.")
    sizes=[count(data[k]) for k in ("retry_free_forty_pairs","retry_free_cross_horizon_pairs")]
    clean=data["retry_free_speedup"]["supplied"]
    if clean["forty"]:
        lines+=["",f"The supplied-camera 40-update subset with one successful attempt and zero allocator retries in both arms contains {sizes[0]}/{n40} completed pairs. Its speedup is {clean['forty']['40']:.3f}×."]
    if clean["matched"]:
        lines+=["",f"On the identical all-four retry-free subset ({sizes[1]}/{both} matched pairs), speedup is {clean['matched']['10']:.3f}× at 10 and {clean['matched']['40']:.3f}× at 40."]
    if data["exclusions"]:
        lines+=["", "Cases outside the cross-horizon comparison", ""]
        for row in data["exclusions"]:
            lines.append(f"- {NAMES[row['room']]}, seed {row['seed']} · {row['reason']}.")
    lines+=["", "[Signed source hashes, all supported ratios and room-level estimates](transfer.json)"]
    return "\n".join(lines)+"\n"


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs",choices=sorted(STAGES),required=True,type=int)
    n=p.parse_args().pairs
    data=sources(n)
    folder=FORTY/"figures"/f"pairs_{n:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    seal(folder/"transfer.json",data)
    for transfer in (False,True):
        figure(data, folder, transfer)
    doc=folder/"README.md"
    body=summary(data)
    if doc.exists() and doc.read_text(encoding="utf8")!=body:
        raise ValueError("Previously published milestone summary differs")
    if not doc.exists():
        doc.write_bytes(body.encode())
    print("Wrote matched scientific figures to",folder)


if __name__=="__main__":
    main()
