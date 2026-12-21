"""Frozen BCI head -> unilateral PhysioNet train runs, exploratory only."""
from pathlib import Path
import json
import numpy as np
import torch
from scipy.stats import rankdata
import yaml
from eeg_forgetting.models.cbramod import CBraMod
from eeg_forgetting.training.continual import MultiHeadCBraMod

root = Path("data/processed/v3")
channels = yaml.safe_load(Path("configs/channels.yaml").read_text())["montages"]["bciciv2a_22"]
config = yaml.safe_load(Path("configs/xai/high_gamma_replacement_ped_v1.yaml").read_text())
shards = json.loads((root/"physionet_mi/train/index.json").read_text())["shards"]
data = sorted([s for s in shards if s["unit_id"].endswith(("R04","R08","R12"))],key=lambda s:s["unit_id"])
assert len(data)==210 and len({s["subject_id"] for s in data})==70
for s in data:
    assert all(s[k].startswith("physionet_mi/train/") for k in ("label_path","signal_path"))
x = torch.from_numpy(np.concatenate([np.load(root/s["signal_path"]) for s in data])).float()
y = np.stack([np.load(root/s["label_path"]) for s in data])
assert y.shape==(210,15) and set(y.flat)=={0,1}
f = torch.fft.rfftfreq(800,1/200)
band = (f>=13)&(f<30)
delta = 0.5
weights = torch.ones(5,22,401)
for j,(left,right) in enumerate([("C3","C4"),("P1","P2")]):
    for i,sign in enumerate([1,-1]):
        weights[1+2*j+i,channels.index(right),band]=10**(sign*delta/20)
        weights[1+2*j+i,channels.index(left),band]=10**(-sign*delta/20)
assert torch.allclose(weights[1]*weights[2],weights[0])
device = "cuda" if torch.cuda.is_available() else "cpu"
weights = weights.to(device)
def balanced(v):
    return np.mean([np.sum(v*(y==k),axis=1)/(y==k).sum(1) for k in [0,1]],axis=0).reshape(70,3)

summary = []
with torch.inference_mode():
    for seed in (3407,42,2026):
        base = Path(f"results/continual/sequential_ft_high_gamma_v1/forward/seed-{seed}")
        for stage,task in [(1,"bciciv2a"),(2,"high_gamma")]:
            p = base/f"stage-{stage:02}-{task}/checkpoint.pt"
            ck = torch.load(p,map_location="cpu",weights_only=True)
            assert ck["stage"]==stage and ck["task"]==task
            assert ck["config_sha256"]==config["methods"]["sequential_finetuning"]["training_config_sha256"]
            model = MultiHeadCBraMod(CBraMod(),tasks=tuple(config["canonical_tasks"]))
            model.load_state_dict(ck["model_state_dict"],strict=True)
            model.to(device).eval()
            batches=[]
            for chunk in x.split(24):
                spec = torch.fft.rfft(chunk.to(device).flatten(2))
                modified = torch.fft.irfft(spec[:,None]*weights,n=800)
                z = model("bciciv2a", modified.reshape(-1,22,4,200))
                batches.append((z[:,1]-z[:,0]).reshape(-1,5).cpu().numpy())
            g = np.concatenate(batches).reshape(210,15,5)
            scale = float(g[:,:,0].std())
            ba = balanced((g[:,:,0]>0)==y)
            # ROC area for right-hand scores within each run, with ties at midrank.
            nr = y.sum(1)
            auc = ((rankdata(g[:,:,0],axis=1)*y).sum(1)-nr*(nr+1)/2)/(nr*(15-nr))
            right_rate = balanced(g[:,:,0]>0)
            central,parietal = [balanced((g[:,:,i]-g[:,:,i+1])/(2*delta)) for i in [1,3]]
            result = dict(seed=seed,stage=stage,ba=float(ba.mean()),
                          auc=float(auc.mean()),right_rate=float(right_rate.mean()),logit_sd=scale,
                          central=float(central.mean()),parietal=float(parietal.mean()),
                          difference_std=float((central-parietal).mean()/scale),
                          positive_subjects=int((central.mean(1)>0).sum()))
            print(result,flush=True)
            summary.append(result)
Path(__file__).with_name("probe.json").write_text(json.dumps(summary,indent=2)+"\n")
