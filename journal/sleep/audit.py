"""Post hoc performance audit of archived predictions, no EEG inference or tuning."""
from collections import defaultdict
from pathlib import Path
import csv
import json

import mne
import numpy as np
from eeg_forgetting.data.datasets.sleep_edf import STAGE_MAP, DROP_STAGES

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CACHE = ROOT / "data/processed/v3"
TASK = "sleep_edf_sc"
METHODS = ["sequential_ft", "ewc", "derpp"]
SEEDS = [3407, 42, 2026]
STAGES = [TASK, "high_gamma", "bciciv2a"]


def load_nights():
    records = {}
    for line in (ROOT / "manifests/v3/sleep_edf_sc.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["split"] == "test":
            records[r["subject_id"]+"-night-"+r["night_id"]] = r
    shards = json.loads((CACHE / TASK / "test/index.json").read_text())["shards"]
    nights = []
    for s in shards:
        r = records.pop(s["unit_id"])
        files = [ROOT / item["path"] for item in r["source_files"]]
        raw = mne.io.read_raw_edf(files[0], preload=False, verbose="ERROR")
        raw.set_annotations(mne.read_annotations(files[1]), emit_warning=False)
        times, labels = [], []
        for a in raw.annotations:
            stage = a["description"]
            if stage in DROP_STAGES:
                continue
            for k in range(int(a["duration"]//30)):
                times.append(a["onset"]+30*k)
                labels.append(STAGE_MAP[stage])
        raw.close()
        t, y = np.array(times), np.array(labels)
        nonwake = t[y != 0]
        keep = (t >= nonwake[0]-1800) & (t < nonwake[-1]+1830)
        y, t = y[keep], t[keep]
        np.testing.assert_array_equal(y, np.load(CACHE / s["label_path"]))
        assert np.all(np.diff(t)>0) and r["subject_id"]==s["subject_id"]
        nights.append((r["subject_id"], y, np.isclose(np.diff(t),30)))
    assert not records
    return nights


def metrics(y, pred, valid):
    ref = (np.diff(y)!=0) & valid
    estimated = (np.diff(pred)!=0) & valid
    tp = (ref & estimated).sum()
    fp = (estimated & ~ref).sum()
    fn = (ref & ~estimated).sum()
    n = valid.sum()
    assert n and ref.sum() and estimated.sum()-ref.sum()==fp-fn
    return dict(accuracy=100*np.mean(y==pred), ref_per100=100*ref.sum()/n,
                pred_per100=100*estimated.sum()/n, bias=100*(fp-fn)/n,
                abs_bias=100*abs(fp-fn)/n, fp_per100=100*fp/n, fn_per100=100*fn/n,
                edge_f1=100*2*tp/(2*tp+fp+fn))


def audit():
    nights = load_nights()
    print("Nights, people, epochs, valid pairs, gaps:",len(nights),len({s for s,_,_ in nights}),
          sum(len(y) for _,y,_ in nights),sum(v.sum() for _,_,v in nights),
          sum((~v).sum() for _,_,v in nights))
    rows = []
    for method in METHODS:
        for seed in SEEDS:
            base = ROOT / f"results/continual/{method}_high_gamma_v1/reverse/seed-{seed}"
            for stage, task in enumerate(STAGES, 1):
                people = defaultdict(list)
                offset = 0
                with np.load(base/f"stage-{stage:02}-{task}/predictions-{TASK}.npz") as data:
                    truth, pred, subjects = (data[k] for k in ["truth","prediction","subject"])
                for subject,y,v in nights:
                    sl = slice(offset,offset+len(y))
                    np.testing.assert_array_equal(truth[sl],y)
                    assert (subjects[sl]==subject).all()
                    people[subject].append(metrics(y,pred[sl],v))
                    offset += len(y)
                assert offset==len(pred)==len(truth)==len(subjects)
                row = dict(method=method,seed=seed,stage=stage)
                for key in people[subject][0]:
                    row[key]=np.mean([np.mean([r[key] for r in group]) for group in people.values()])
                rows.append(row)
    with (OUT/"archive.csv").open("w") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for m in METHODS:
        for stage in [1,2,3]:
            sub=[r for r in rows if r["method"]==m and r["stage"]==stage]
            print(m,stage,*(f"{np.mean([r[k] for r in sub]):.2f}" for k in list(rows[0])[3:]))


if __name__=="__main__":
    audit()
