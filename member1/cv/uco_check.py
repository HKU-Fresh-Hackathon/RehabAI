"""Compare UCOPhyRehab++ supplied angles against our 3-point calculation."""
import csv
import hashlib
import json
from collections import defaultdict
from .export_angles import root, angles, triples, np
from .pose_frame import JOINTS

RAW = root/'raw/UCOPhyRehab++'
OUT = root/'processed/UCOPhyRehab++'
PARTS={'upper':('shoulder','elbow','wrist'),'lower':('hip','knee','ankle')}


def check_sequence(record):
    side=record['side']
    parts=PARTS[record['body']]
    joint=side+'_'+parts[1]
    xyz=np.full((len(record['frames'] or []),26,3),np.nan)
    ref=np.full(len(xyz),np.nan)
    for i,frame in enumerate(record['frames'] or []):
        js=frame.get('joints')
        if not js or js.get('angle') is None:
            continue
        ref[i]=float(js['angle'])
        for part in parts:
            pt=js.get(side[0]+'_'+part)
            if pt:
                xyz[i,JOINTS[side+'_'+part]]=[pt.get(k) for k in 'xyz']
    calc=angles(xyz)[:,list(triples).index(joint)]
    valid=np.isfinite(ref)&np.isfinite(calc)
    return joint,valid,abs(calc-ref)[valid]


def summarize(label,total,errors):
    return dict(joint=label,total=total,used=len(errors),excluded=total-len(errors),
                coverage_pct=round(100*len(errors)/total,3) if total else '',
                mae_deg=float(errors.mean()) if errors.size else '',
                max_abs_deg=float(errors.max()) if errors.size else '',
                over_0_01_deg=int((errors>.01).sum()))


def main():
    meta=json.loads((RAW/'record.json').read_text())
    if str(meta['id'])!='17935737':
        raise ValueError('Unexpected dataset version')
    for name in ['dataset_3d_with_angles.json','ucophyrehab2_data.jsonl']:
        checksum=next(x['checksum'] for x in meta['files'] if x['key']==name)
        if 'md5:'+hashlib.md5((RAW/name).read_bytes()).hexdigest()!=checksum:
            raise ValueError(name)
    data=json.loads((RAW/'dataset_3d_with_angles.json').read_text())['data']
    rows,groups=[],defaultdict(list)
    for r in data:
        joint,mask,errors=check_sequence(r)
        rows.append(dict(subject=r['folder'],exercise=r['exercise'],declared_valid=r['n_valid_frames'],
                         **summarize(joint,len(mask),errors)))
        for k in [joint,'all']:
            groups[k].append((len(mask),errors))
    stats=[summarize(k,sum(n for n,e in g),np.concatenate([e for n,e in g])) for k,g in groups.items()]
    OUT.mkdir(exist_ok=True,parents=True)
    for filename,items in [('sequences',rows),('summary',stats)]:
        with (OUT/(filename+'.csv')).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(items[0]))
            w.writeheader()
            w.writerows(items)
    print(len(rows),len(set(r['subject'] for r in rows)),len(set(r['exercise'] for r in rows)))
    print('count mismatches',sum(int(r['declared_valid'])!=r['used'] for r in rows))
    for r in stats:
        print(r)

if __name__=='__main__':
    main()
