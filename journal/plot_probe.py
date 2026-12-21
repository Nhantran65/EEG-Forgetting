"""Plot measured exploratory means only, one trajectory per frozen model pair."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parent
rows = json.loads((root/"probe.json").read_text())
fig, axes = plt.subplots(1,3,figsize=(10.7,4.1))
for ax,(metric,label,mult) in zip(axes,[("difference_std","Beta sensitivity contrast",1),
                                      ("ba","Balanced accuracy (%)",100),("auc","ROC area",1)]):
    for seed,color in zip([3407,42,2026],["#006b72","#bf5624","#665ca8"]):
        pair = [r[metric]*mult for r in rows if r["seed"]==seed]
        ax.plot([0,1],pair,"o-",lw=2,label=str(seed),color=color)
    ax.set(xticks=[0,1],xticklabels=["Before","After"],title=label,xlim=(-.25,1.25))
    ax.spines[["right","top"]].set_visible(False)
    ax.grid(axis="y",alpha=.2)
axes[0].set_ylabel("Central − parietal (SD per dB)")
axes[0].legend(title="Seed",frameon=False,fontsize=8,loc="upper left")
fig.suptitle("BCI decoder before and after High-Gamma training",fontweight="bold",fontsize=15)
fig.text(.5,.025,"Exploratory transfer to PhysioNet imagery   /   70 training participants   /   fixed BCI head, two logits",ha="center",fontsize=10)
fig.tight_layout(rect=[0,.07,1,.96])
for ext in ("pdf","png"):
    fig.savefig(root/f"probe.{ext}",dpi=175)
