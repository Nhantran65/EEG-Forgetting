"""Cross-check the portable manuscript files with Python's standard library."""
import csv
import json
import math
import re
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent


def check(condition, context):
    if not condition:
        raise ValueError(context)


def rows(name):
    with (ROOT / "figures" / name).open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


docs = {p.name: p.read_text(encoding="utf8") for p in ROOT.glob("*.md")}
for name, content in docs.items():
    for url in re.findall(r"\]\(([^)]+)\)", content):
        if not url.startswith(("https://", "http://")):
            check((ROOT / url).exists(), (name, url))
bib = (ROOT / "references.bib").read_text(encoding="utf8")
for key in re.findall(r"@([\w-]+)", docs["12_MANUSCRIPT.md"]):
    check("{" + key + "," in bib, key)

bundle = json.loads((ROOT / "evidence/review_evidence.json").read_text())
shift = bundle["bci_reliance_shift"]
heatmap = rows("figure2_reliance_shift.csv")
check(len(heatmap) == 110, "heatmap size")
for i, row in enumerate(heatmap):
    check(row["band"].lower() == shift["bands"][i % 5], row)
    before, after = (100 * shift[k + "_positive_mass"][i] for k in ("before", "after"))
    for field, value in zip(("before_percent", "after_percent", "change_pp"),
                            (before, after, after - before)):
        check(math.isclose(float(row[field]), value, abs_tol=1e-10), row)


def key_of(row):
    return row["method"], row["order"], int(row["seed"]), row["direction"]


cells = {key_of(c): c for c in bundle["cells"]}
points = rows("figure3_performance_ped.csv")
check(len(cells) == len(points) == 63 and set(cells) == set(map(key_of, points)), "keys")
for row in points:
    cell = cells[key_of(row)]
    ped = mean(s["cross_checkpoint_jsd"] - s["within_checkpoint_noise_jsd"]
               for s in cell["subjects"].values())
    check(math.isclose(ped, cell["mean_subject_ped"], abs_tol=1e-12), row)
    for field in ("mean_subject_ped", "relative_forgetting"):
        check(math.isclose(float(row[field]), cell[field], abs_tol=1e-12), row)


def check_table(fields):
    line = "| " + " | ".join(fields) + " |"
    for name in ("00_WRITING_BRIEF.md", "03_FIGURES_TABLES.md", "12_MANUSCRIPT.md"):
        check(line in docs[name], (name, line))


for gate in bundle["gate_rows"]:
    f = gate["fidelity"]
    check_table([gate["dataset"], f"{gate['median_cosine']:.3f}",
                 f"{gate['subjects_above_threshold']}/{gate['subjects']}",
                 f"{f['top_margin_drop']:.3f} ({f['control_margin_drop_percentile_95']:.3f})",
                 f"{100*f['top_ba_drop']:.2f} ({100*f['control_ba_drop_percentile_95']:.2f})",
                 "Included" if gate["ped_eligible"] else "Excluded"])

labels = {"bciciv2a": "BCI", "high_gamma": "High-Gamma", "sleep_edf_sc": "Sleep"}
for direction in sorted({k[3] for k in cells}):
    fields = [" ← ".join(labels[x] for x in direction.split("<-"))]
    for method in ("sequential_finetuning", "ewc", "derpp"):
        group = [c for k, c in cells.items() if k[0] == method and k[3] == direction]
        if len(fields) == 1:
            fields.append(str(len(group)))
        check(len(group) == int(fields[1]), direction)
        for metric in ("relative_forgetting", "mean_subject_ped"):
            values = [c[metric] for c in group]
            digits = 4 if abs(mean(values)) < 0.001 else 3
            fields.append(f"{mean(values):.{digits}f} ± {stdev(values):.{digits}f}")
    check_table(fields)
print("Verified local links, citation keys, 110 map cells, 63 transitions and both Markdown tables.")
