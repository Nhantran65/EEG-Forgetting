"""PSG-IPA 1.0.0. Read only public task-specific annotations, never the raw PSG."""
import csv
import hashlib
from pathlib import Path
import sys
from urllib.request import urlopen
import numpy as np

URL = "https://physionet.org/files/psg-ipa/1.0.0/"
OUT = Path(__file__).resolve().parent


def fetch(root):
    sums = root/"SHA256SUMS.txt"
    if not sums.exists():
        sums.write_bytes(urlopen(URL+sums.name,timeout=40).read())
    entries = {}
    for line in sums.read_text().splitlines():
        digest, path = line.split()
        if not path.startswith("Sleep_stages/Annotations/") or not path.endswith(".txt"):
            continue
        dest = root/Path(path).name
        if not dest.exists():
            dest.write_bytes(urlopen(URL+path,timeout=40).read())
        assert hashlib.sha256(dest.read_bytes()).hexdigest()==digest, path
        entries[dest.stem] = parse(dest)
    assert len(entries)==125
    return entries


def parse(file):
    scores = {}
    with file.open(encoding="utf-8-sig") as f:
        for row in csv.reader(f,skipinitialspace=True):
            if len(row)<5 or not row[4].startswith("Sleep stage "):
                continue
            label = row[4].split()[-1]
            if label=="?":
                continue
            start = float(row[2])
            assert float(row[3])==30 and start not in scores
            scores[start] = ["W","N1","N2","N3","R"].index(label)
    return scores


def summarize(index, entries):
    prefix = f"SN{index}_SleepStages_"
    group = [entries[prefix+mode+"_scorer"+str(r)] for mode in ["manual","semiauto"]
             for r in range(1,13)] + [entries[prefix+"auto"]]
    times = sorted(set.intersection(*(set(g) for g in group)))
    ok = np.isclose(np.diff(times),30)
    labels = np.array([[g[t] for t in times] for g in group])
    edges = (np.diff(labels)!=0)[:,ok]
    manual, assisted, auto = edges[:12],edges[12:24],edges[-1]
    q = manual.mean(axis=0)
    p = np.eye(5)[labels[:12]].mean(0)
    independent = (1-(p[1:]*p[:-1]).sum(1))[ok]
    # Same epoch marginals but pair ratings from two distinct observers.
    cross = (12*independent-q)/11
    assert np.allclose(cross, np.mean([(np.diff(np.vstack([labels[i,:-1],
        labels[j,1:]]),axis=0)[0]!=0)[ok] for i in range(12) for j in range(12) if i!=j],axis=0))
    unanimous = q==0
    # A more conservative alternative also requires unanimous agreement on stage identity.
    strict = unanimous & (p[:-1].max(1)[ok]==1)
    def rate(v):
        return float(100*np.mean(v))
    unsupported = unanimous & auto
    return dict(record=index, pairs=int(ok.sum()), manual=rate(q), independent=rate(independent),
                different_rater=rate(cross), auto=rate(auto), assisted=rate(assisted),
                manual_stable=int(unanimous.sum()),auto_only=int(unsupported.sum()),
                auto_only_strict=int((strict & auto).sum()),
                assisted_votes_on_auto_only=int(assisted[:,unsupported].sum()),
                assisted_votes_on_other_stable=int(assisted[:,unanimous & ~auto].sum()),
                assisted_on_auto_only_pct=rate(assisted[:,unsupported]) if unsupported.any() else None,
                assisted_on_other_stable_pct=rate(assisted[:,unanimous & ~auto]))


if __name__=="__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True,exist_ok=True)
    entries = fetch(folder)
    rows = [summarize(i,entries) for i in range(1,6)]
    with (OUT/"panel.csv").open("w") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    for k in rows[0]:
        vals=[r[k] for r in rows if r[k] is not None]
        print(k,round(np.mean(vals),3),sum(vals))
