"""Sanity tests and internal consistency checks for derived evidence."""
from pathlib import Path
import csv
import re
import numpy as np
from audit import metrics
from dreem import transitions, score

out = Path(__file__).resolve().parent
def load(key):
    with (out/(key+".csv")).open() as f:
        return list(csv.DictReader(f))


fixed = np.array([[1,1],[2,2]])
swapped = np.array([[1,2],[2,1]])
np.testing.assert_allclose(np.squeeze(transitions(fixed)), [0,.5,0,1])
np.testing.assert_allclose(np.squeeze(transitions(swapped)), [1,.5,0,1])
example = np.tile([0,0,-1,2,3],(5,1))
assert score(example)['pairs']==2 and score(example)['same']==50
perfect=metrics(example[0],example[0],np.array([True,False,False,True]))
assert perfect['edge_f1']==100 and perfect['abs_bias']==0
assert len(load("archive"))==27 and len(load("panel"))==5
for cohort,n in [('dodh',25),('dodo',55)]:
    r={x['metric']:x for x in load('dreem') if x['cohort']==cohort}
    assert int(r['excess']['positive'])==int(r['delta_brier']['negative'])==n
    m={k:float(v['mean']) for k,v in r.items()}
    assert np.isclose(m['excess'],m['independent']-m['same'])
    assert m['minimum']<=m['same']<=m['maximum']
    c={x['method']:float(x['brier']) for x in load("calibration") if x["test"]==cohort}
    assert np.isclose(c["TV"],m["brier_tv"]) and np.isclose(c["Panel"],m["brier_same"])
    rows=[x for x in load('models') if x['cohort']==cohort]
    assert len(rows)==6 and all(int(x['n'])==(22 if n==25 else 55) for x in rows)
    for x in rows:
        assert abs(float(x['model_rate'])-float(x['human_rate']))<=float(x['abs_bias'])+1e-10
assert len(load("jufo"))==12
for f in out.glob('*.md'):
    for url in re.findall(r'\]\(([^)]+)\)',f.read_text()):
        assert url.startswith('https://') or (out/url).is_file(),url
print("PASS: synthetic transitions, missingness, 80 records, 12 model summaries, calibration, archive, panel, JUFO, local links")
