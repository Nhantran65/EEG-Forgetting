"""Use the pinned public annotation archive directly, without extracting files."""
from pathlib import Path
import csv
import sys
import json
from zipfile import ZipFile
import numpy as np

COMMIT = "1e4c142d84634b60898845243b01b81d7eb4acec"
OUT = Path(__file__).resolve().parent


def transitions(y):
    probs = np.eye(5)[y].mean(axis=0)
    a, b = probs[:-1], probs[1:]
    observed = (y[:,1:]!=y[:,:-1]).mean(axis=0)
    independent = 1-(a*b).sum(axis=1)
    minimum = 0.5*np.abs(a-b).sum(axis=1)
    maximum = 1-np.maximum((a+b-1).max(axis=1),0)
    assert np.all(minimum<=observed+1e-10) and np.all(observed<=maximum+1e-10)
    return observed, independent, minimum, maximum


def score(y):
    n = len(y)
    assert n==5 and set(y.ravel()).issubset(set(range(-1,5)))
    valid = np.all(y>=0,axis=0)
    keep = valid[1:] & valid[:-1]
    assert keep.any()
    y = np.maximum(y,0)  # placeholder only, every adjacent pair with a missing label is masked
    q, product, tv, upper = transitions(y)
    rates = [100*v[keep].mean() for v in (q,product,tv,upper,(n*product-q)/(n-1))]
    losses = []
    for j in range(n):
        target = y[j,1:]!=y[j,:-1]
        estimates = transitions(np.delete(y,j,axis=0))[:3]
        losses.append([np.mean((v[keep]-target[keep])**2) for v in estimates])
    a,b,c = np.mean(losses,axis=0)
    return dict(pairs=keep.sum(),same=rates[0],independent=rates[1],minimum=rates[2],
                maximum=rates[3],different=rates[4],excess=rates[1]-rates[0],
                brier_same=a,brier_independent=b,brier_tv=c,delta_brier=a-b)


def run(archive):
    rng = np.random.default_rng(20261221)
    rows=[]
    for cohort,expected in [('dodh',25),('dodo',55)]:
        prefix = f"dreem-learning-evaluation-{COMMIT}/scorers/{cohort}/"
        groups = [{p.split('/')[-1]:p for p in archive.namelist()
                   if p.startswith(prefix+f'scorer_{j}/') and p.endswith('.json')} for j in range(1,6)]
        assert len(groups[0])==expected and all(g.keys()==groups[0].keys() for g in groups)
        scores=[]
        for key in sorted(groups[0]):
            y=np.array([json.loads(archive.read(g[key])) for g in groups])
            scores.append(score(y))
        ix = rng.integers(expected,size=(10000,expected))
        for metric in scores[0]:
            v=np.array([r[metric] for r in scores])
            lo,hi=np.quantile(v[ix].mean(1),[.025,.975])
            rows.append(dict(cohort=cohort,n=expected,edges=sum(s['pairs'] for s in scores),
                             metric=metric,mean=v.mean(),lo=lo,hi=hi,positive=(v>0).sum(),
                             negative=(v<0).sum()))
            print(cohort,metric,*(round(float(x),6) for x in [v.mean(),lo,hi]),(v>0).sum(),(v<0).sum())
    with (OUT/'dreem.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    with ZipFile(sys.argv[1]) as z:
        run(z)
