"""Extract levels by publication year, without inferring future levels."""
import csv
import json
import sys
import zipfile
from pathlib import Path

ids=['53610','67178','65159','63888','61154','57234','61130','91598','63930','61638','67181','88089']
with zipfile.ZipFile(sys.argv[1]) as z:
    d={r['Jufo_ID']:r for r in json.loads(z.read(z.namelist()[0])) if r['Jufo_ID'] in ids}
with Path(__file__).with_name("jufo.csv").open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['id','name','ISSN1','ISSN2','2025','2026','2027_if_recorded','source'])
    for key in ids:
        r=d[key]
        history=dict(x.split(':') for x in r['Jufo_history'].split(';') if x)
        w.writerow([key,r['Name'],r['ISSN1'],r['ISSN2'],history.get('2025'),history.get('2026'),
                    history.get('2027'),f'https://jufo-rest.csc.fi/v1.1/kanava/{key}'])
