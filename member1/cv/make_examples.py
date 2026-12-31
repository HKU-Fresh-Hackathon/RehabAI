"""Run from repo root with python3 -m member1.cv.make_examples."""
import json
from copy import deepcopy
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from .export_angles import angles, triples, raw
from .pose_frame import JOINTS, validate

def generate():
    def read(dim, suffix):
        with ZipFile(raw/f'{dim}d_joints.zip') as z:
            with z.open(f'Ex1/PM_000{suffix}-30fps.npy') as f:
                return np.load(f,allow_pickle=False)[179]
    xy=read(2,'-c17')
    xyz=read(3,'')
    frame=dict(version='1.0',source='rehab24_6',stream_id='PM_000-c17',
               frame_id=180,timestamp=round(179/30,6),angle_space='world_3d',
               landmarks={k:dict(x=round(float(xy[i,0]),3),y=round(float(xy[i,1]),3),
                                 visibility=None) for k,i in JOINTS.items()},
               angles=dict(zip(triples,angles(xyz[None])[0].round(3).tolist())),
               valid=True,confidence=None)
    hidden=deepcopy(frame)
    hidden.update(valid=False,source='simulated_occlusion')
    hidden['landmarks']['right_wrist']=None
    hidden['angles']['right_elbow']=None
    for name,data in [('pose_example',frame),('pose_occluded',hidden)]:
        validate(data)
        path=Path(__file__).resolve().parents[1]/'shared'/f'{name}.json'
        path.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':
    generate()
