"""Exploratory sensitivity: official time windows and released Dreem hypnograms."""
import csv
import json
import sys
from zipfile import ZipFile
import numpy as np
from dreem import COMMIT, OUT, score


def run(z):
    root=f"dreem-learning-evaluation-{COMMIT}/"
    paths={p.lower():p for p in z.namelist()}
    def read(path):
        return np.asarray(json.loads(z.read(paths[(root+path).lower()])))
    results=[]
    for cohort in ["dodh","dodo"]:
        prefix=f"results/{cohort}/base_models/"
        models=sorted({p.split('/')[4] for p in z.namelist() if prefix in p and p.endswith('.json')})
        assert len(models)==6
        names=sorted(p.split('/')[-1] for p in z.namelist()
                     if f"scorers/{cohort}/scorer_1/" in p and p.endswith(".json"))
        rows={m:[] for m in models}
        sensitivity=[]
        for name in names:
            y=np.stack([read(f'scorers/{cohort}/scorer_{i}/{name}') for i in range(1,6)])
            start=max(np.flatnonzero(r>=0)[0] for r in y)
            end=min(np.flatnonzero(r>=0)[-1]+1 for r in y)
            if name[:-5] in ["63b799f6-8a4f-4224-8797-ea971f78fb53","de3af7b1-ab6f-43fd-96f0-6fc64e8d2ed4"]:
                start=max(60,start)
            if name[:-5]=="a14f8058-f636-4be7-a67a-8f7f91a419e7":
                end=min(end,620)
            raw_n=y.shape[1]
            y=y[:,start:end]
            sensitivity.append(score(y))
            pred={}
            for m in models:
                v=read(prefix+m+'/'+name)
                if len(v)==raw_n:
                    v=v[start:end]
                if len(v)!=y.shape[1]:
                    print("Excluded unmatched length",cohort,name,m,len(v),y.shape[1])
                    break
                assert set(v).issubset(set(range(-1,5)))
                pred[m]=v
            if len(pred)!=len(models):
                continue
            valid=np.all(y>=0,axis=0)&np.all(np.stack(list(pred.values()))>=0,axis=0)
            ok=valid[1:]&valid[:-1]
            ref=(np.diff(y)!=0)[:,ok].mean(0)
            for m,v in pred.items():
                change=(np.diff(v)!=0)[ok]
                assert ok.any()
                rows[m].append(dict(agreement=100*(y[:,valid]==v[valid]).mean(),
                    human_rate=100*ref.mean(),model_rate=100*change.mean(),
                    abs_bias=100*abs(change.mean()-ref.mean()),
                    discordance=100*np.where(change,1-ref,ref).mean(),
                    unsupported=100*(change&(ref==0)).mean(),
                    missed_unanimous=100*(~change&(ref==1)).mean()))
        print(cohort, "window sensitivity (excess, delta Brier)",
              [np.mean([v[k] for v in sensitivity]).item() for k in ["excess","delta_brier"]])
        for m in models:
            d=dict(cohort=cohort,model=m,n=len(rows[m]))
            d.update({k:np.mean([v[k] for v in rows[m]]) for k in rows[m][0]})
            results.append(d)
            print(cohort,m,*(round(float(v),2) for v in list(d.values())[3:]))
    with (OUT/"models.csv").open("w") as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(results)


if __name__=="__main__":
    with ZipFile(sys.argv[1]) as archive:
        run(archive)
