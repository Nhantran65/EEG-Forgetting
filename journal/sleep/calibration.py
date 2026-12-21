"""Exploratory transfer between cohorts. Fit only on the opposite cohort."""
from zipfile import ZipFile
import csv
import sys
import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from dreem import COMMIT, OUT, transitions


def features(y):
    good=(y>=0).all(0)
    keep=good[:-1]&good[1:]
    x=[]
    for i,row in enumerate(y):
        rest=np.maximum(0,np.delete(y,i,axis=0))
        q,p,tv,upper=transitions(rest)
        x.append(np.stack([np.ones_like(q),p,tv,upper,q,np.diff(row)!=0],1)[keep])
    return np.vstack(x)


def fit(records, cols):
    x=np.vstack(records)
    y=x[:,-1]
    x=x[:,cols]
    w=np.concatenate([np.full(len(r),1/len(r)/len(records)) for r in records])
    def objective(b):
        z=x@b
        return w@(np.logaddexp(0,z)-y*z), x.T@(w*(expit(z)-y))
    result=minimize(objective,np.zeros(len(cols)),jac=True,method='BFGS',tol=1e-7)
    assert result.success,result.message
    return result.x


def analyze(z):
    data={}
    for cohort in ['dodh','dodo']:
        prefix=f"dreem-learning-evaluation-{COMMIT}/scorers/{cohort}/"
        names=sorted(p.split('/')[-1] for p in z.namelist()
                     if p.startswith(prefix+'scorer_1/') and p.endswith('.json'))
        data[cohort]=[features(np.array([json.loads(z.read(prefix+f'scorer_{j}/'+name))
                            for j in range(1,6)])) for name in names]
    rows=[]
    for test,train in [('dodh','dodo'),('dodo','dodh')]:
        def loss(predict):
            return np.array([np.mean((predict(r)-r[:,-1])**2) for r in data[test]])
        results={'TV':loss(lambda r:r[:,2]),'Panel':loss(lambda r:r[:,4])}
        for method,cols in [('logit_product',[0,1]),('logit_marginal',[0,1,2,3]),
                            ('logit_plus_panel',[0,1,2,3,4])]:
            b=fit(data[train],cols)
            results[method]=loss(lambda r:expit(r[:,cols]@b))
        rng=np.random.default_rng(20261221)
        ix=rng.integers(len(data[test]),size=(10000,len(data[test])))
        for method,values in results.items():
            d=values-results['logit_marginal']
            lo,hi=np.quantile(d[ix].mean(axis=1),[.025,.975])
            rows.append(dict(train=train,test=test,method=method,brier=values.mean(),
                             delta_vs_logit_marginal=d.mean(),lo=lo,hi=hi,lower=(d<0).sum()))
    with (OUT/'calibration.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    with ZipFile(sys.argv[1]) as z:
        analyze(z)
