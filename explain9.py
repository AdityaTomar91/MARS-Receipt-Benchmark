"""Describe each queue using only the published aggregate files."""
import json
from pathlib import Path
from check9 import breakdown,verify

def report(folder):
    verify(folder)
    for name in ('portugal','sroie','japan','contrast'):
        data=json.loads((folder/(name+'.json')).read_text(encoding='utf-8'))
        for policy in ('mass','low'):
            rows=[breakdown(r,data['h'],policy) for r in data['repetitions']]
            means={k:(rows[0][k]+rows[1][k])/2 for k in rows[0]}
            yield dict(pipeline=name,policy=policy,selected=data['k'],checks=data['h'],
                       first_errors=sum(means.values()),**means)

if __name__=='__main__':
    for summary in report(Path(__file__).with_name('results-v9')):
        print(json.dumps(summary,allow_nan=False))
