"""Run with Python 3 and numpy. Exports mocap reference angles only."""
import csv
from pathlib import Path
from zipfile import ZipFile
import numpy as np

root = Path(__file__).resolve().parents[3] / "data"
raw = root / "raw/REHAB24-6"
out = root / "processed/REHAB24-6"
# Arm, ForeArm, Hand correspond to upper arm origin, elbow and wrist.
triples = dict(left_knee=(16,17,18), right_knee=(21,22,23),
               left_hip=(7,16,17), right_hip=(12,21,22),
               left_shoulder=(16,7,8), right_shoulder=(21,12,13),
               left_elbow=(7,8,9), right_elbow=(12,13,14))

def angles(x):
    a,b,c = x[:,list(triples.values()),:3].transpose(2,0,1,3)
    u,v = a-b,c-b
    norm = np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
    cos = np.divide((u*v).sum(-1),norm,out=np.full_like(norm,np.nan),where=norm>1e-10)
    return np.degrees(np.arccos(np.clip(cos,-1,1)))

def main():
    out.mkdir(parents=True,exist_ok=True)
    count = frames = invalid = 0
    previous = None
    with ZipFile(raw/'3d_joints.zip') as z, open(raw/'Segmentation.csv') as src, open(out/'reference_angles.csv','w',newline='') as dst:
        w = csv.writer(dst)
        fields = ['video_id','repetition_number','person_id','exercise_id']
        w.writerow([*fields,'frame','video_seconds',*triples,'valid'])
        for r in csv.DictReader(src,delimiter=';'):
            if r['mocap_erroneous']!='0':
                continue
            name = f"Ex{r['exercise_id']}/{r['video_id']}-30fps.npy"
            if previous != name:
                with z.open(name) as f:
                    arr = angles(np.load(f,allow_pickle=False))
                previous = name
            start,end = int(r['first_frame']),int(r['last_frame'])
            if not 1<=start<=end<=len(arr):
                raise ValueError((name,start,end,len(arr)))
            ids = [r[k] for k in fields]
            for i in range(start,end+1):
                ok = int(np.isfinite(arr[i-1]).all())
                w.writerow([*ids,i,round((i-1)/30,5),*arr[i-1].round(3),ok])
                frames += 1
                invalid += 1-ok
            count += 1
    print(count,frames,invalid)

if __name__=='__main__':
    main()
