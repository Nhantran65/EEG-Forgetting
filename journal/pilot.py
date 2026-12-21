"""Exploratory training-split diagnostic. Run from the repository root."""
from collections import defaultdict
from pathlib import Path
import csv
import json
import numpy as np
import yaml
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parent
channels = yaml.safe_load(Path("configs/channels.yaml").read_text())["montages"]["bciciv2a_22"]
picks = [channels.index(c) for c in ("C3", "C4", "P1", "P2")]
datasets = {"BCI": ("v3", "bciciv2a", 5), "HG": ("high_gamma_candidate_v1","high_gamma",7),
            "PhysioNet": ("v3","physionet_mi",70)}
bands = [(4,8), (8,13), (13,30)]
freq = np.fft.rfftfreq(800, 1/200)
window = np.hanning(800)
rng = np.random.default_rng(20261221)
records = []
fig, axes = plt.subplots(1,3,figsize=(11,4),sharey=True)
for ax, (name,(version,task,n)) in zip(axes,datasets.items()):
    root = Path("data/processed") / version
    shards = json.loads((root/task/"train/index.json").read_text())["shards"]
    scores = defaultdict(dict)
    for s in shards:
        assert all(s[k].startswith(task+"/train/") for k in ("label_path","signal_path"))
        y = np.load(root/s["label_path"])
        if not (y < 2).any():
            continue
        x = np.load(root/s["signal_path"],mmap_mode="r")[:,picks].reshape(len(y),4,800)
        ps = abs(np.fft.rfft((x-x.mean(axis=-1,keepdims=True))*window))**2
        db = np.stack([10*np.log10(ps[:,:,(freq>=l)&(freq<h)].sum(-1)) for l,h in bands],axis=-1)
        diff = db[:,::2]-db[:,1::2]
        scores[s["subject_id"]][s["unit_id"]] = (diff[y==0].mean(0)-diff[y==1].mean(0))/2
    assert len(scores)==n
    # Equal weights for runs/acquisitions within participant.
    values = np.array([[u[k] for k in sorted(u)] for u in scores.values()])
    assert values.shape==(n,3 if name=="PhysioNet" else 2,2,3) and np.isfinite(values).all()
    means = values.mean(1)
    ix = rng.integers(0,n,(10000,n))
    for j,(lo,hi) in enumerate(bands):
        for r,site in enumerate(["C3/C4","P1/P2","central-minus-parietal"]):
            a = values[:,:,r,j] if r<2 else values[:,:,0,j]-values[:,:,1,j]
            v = a.mean(1)
            ci = np.quantile(v[ix].mean(1),[.025,.975])
            records.append([name,n,site,f"{lo}-{hi}",v.mean(),*ci,(v>0).sum(),
                            spearmanr(a[:,0],a[:,-1]).statistic,((a[:,0]*a[:,-1])>0).sum()])
        for r,c in enumerate(["#006b72","#a44123"]):
            v = means[:,r,j]
            center = j+(r-.5)*.30
            ax.scatter(center+np.linspace(-.055,.055,n),v,s=14,alpha=.55,color=c,edgecolors="none")
            ax.plot([center-.09,center+.09],[v.mean()]*2,lw=2.5,color=c,
                    label=["C3/C4","P1/P2"][r] if j==0 else None)
    ax.axhline(0,lw=.7,color="#345")
    ax.set(xticks=range(3),xticklabels=["4–8","8–13","13–30"],xlabel="Frequency (Hz)",title=f"{name}   ·   n = {n}")
    ax.spines[["top","right"]].set_visible(False)
axes[0].set_ylabel("Ipsilateral − contralateral power (dB)")
axes[2].legend(frameon=False,loc="upper right")
fig.suptitle("Left vs right hand trials   /   training participants only",fontweight="bold")
fig.tight_layout()
for ext in ["pdf","png"]:
    fig.savefig(out/f"pilot.{ext}",dpi=190)
with (out/"pilot.csv").open("w") as f:
    w = csv.writer(f,lineterminator="\n")
    w.writerow(["dataset","n","site","Hz","mean_dB","boot_low","boot_high","positive_n","first_last_rho","same_sign_n"])
    w.writerows(records)
