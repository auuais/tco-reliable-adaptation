"""Plot the complete original deadline cohort, preserving missing paired seeds."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tco_final_ln_protocol import ROOT, read


SITE_NAMES = {"7scenes/chess/seq-03":"Chess", "7scenes/fire/seq-03":"Fire", "7scenes/office/seq-02":"Office",
              "eth3d/courtyard":"Courtyard", "eth3d/electro":"Electro"}


def main():
    folder = ROOT / "results/tco_frontier_v1"
    source = read(folder / "depth_storage/replication_deadline_availability.json")
    quality = source["conditional_estimates"]["supplied"]
    costs = read(folder / "cold_resources_original.json")["comparisons"]["PackedStorage10 versus Full10"]["groups"]["all"]
    if source["per_room_observed_seeds"].keys() != SITE_NAMES.keys() or costs["matched_pairs"] != source["matched_observed_pairs"]:
        raise ValueError("Figure and evidence cover different rooms")
    sites = list(SITE_NAMES)
    aggregate = quality["metrics"]
    fig,axes = plt.subplots(1,3,figsize=(12.2,5.3),sharey=True)
    fig.subplots_adjust(left=.175,right=.965,bottom=.24,top=.71,wspace=.19)
    ink,green,red = "#1e2934","#087363","#ac3b34"
    y = [5,4,3,2,1,-.3]
    fig.text(.04,.924,"Five-view reconstruction on the RTX 3080",fontsize=20,weight="bold",color=ink)
    fig.text(.04,.855,"Packed weights and source-view depth storage versus standard ten-update TCO",fontsize=12,color=ink)
    fig.text(.075,.753,"Paired seeds",fontsize=10,weight="bold",color=ink)
    labels = [f"{SITE_NAMES[s]}  ·  {len(source['per_room_observed_seeds'][s])}/3" for s in sites] + ["Equal-room mean"]
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels,fontsize=10)
    for ax,metric,title in zip(axes,("accuracy_mm","completeness_mm","scene_seconds"),
                               ("Accuracy error change","Completeness error change","Scene speedup")):
        ax.set_title(title,loc="left",fontsize=11,weight="bold",color=ink,pad=17)
        ax.set_facecolor("white")
        ax.spines["left"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["top"].set_visible(False)
        ax.spines["bottom"].set_color("#ccd2d4")
        ax.tick_params(left=False,color="#ccd2d4",labelcolor=ink)
        ax.set_ylim(-.95,5.6)
        ax.axhline(.39,color="#dce0e1",linewidth=.8)
        ratios = [quality["per_room"][s][metric]["ratio"] for s in sites]+[aggregate[metric]["ratio"]]
        speed = metric == "scene_seconds"
        if speed:
            ax.set_xscale("log")
            ax.set_xlim(.85,17)
            ax.set_xticks([1,2,4,8,16])
            ax.set_xticklabels(["1×","2×","4×","8×","16×"])
            ax.minorticks_off()
            ax.axvline(1,color="#879396",linewidth=.85)
            vals = [1/r for r in ratios]
        else:
            ax.set_xlim(-23,15)
            ax.set_xticks([-20,-10,0,5,10])
            ax.set_xticklabels(["−20%","−10%","0","+5%","+10%"],fontsize=9)
            ax.axvline(0,color="#879396",linewidth=.85)
            ax.axvline(5,color="#ab6e21",linestyle="--",linewidth=.9)
            vals = [100*(r-1) for r in ratios]
        for i,(yy,v) in enumerate(zip(y,vals)):
            color = green if speed or v <= 0 else red if v > 5 else ink
            ax.plot(v,yy,"D" if i==5 else "o",color=color,ms=6,zorder=3)
            label = f"{v:.2f}×" if speed else f"{v:+.1f}%".replace("-","−")
            ax.annotate(label,(v,yy),xytext=(6,2),textcoords="offset points",va="center",color=color,fontsize=9,
                        weight="bold" if i==5 else "normal")
    peak = -aggregate["peak_allocated_bytes"]["percent_change"]
    retry_speed = 1/costs["retry_free"]["metrics"]["scene_seconds"]["ratio"]
    fig.text(.04,.135,"Lower error is better. Dashed lines mark +5%. Each scene uses the median of its available paired seeds.",
             fontsize=10,color=ink)
    fig.text(.04,.083,f"Peak live memory fell {peak:.2f}%. The {costs['retry_free_pairs']} pairs without allocator retries averaged {retry_speed:.2f}× speedup.",
             fontsize=10,color=ink)
    fig.text(.04,.031,"Three standard-TCO runs exhausted both deadlines. The full-cohort quality comparison remains incomplete.",
             fontsize=9,color="#56626a")
    fig.savefig(folder / "original_development.png",dpi=150,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
