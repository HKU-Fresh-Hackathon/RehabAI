"""Pose frame v1. Validation requires only the Python standard library."""
import math

JOINTS = {side+'_'+part: idx for side, ids in
          [('left',[7,8,9,16,17,18]), ('right',[12,13,14,21,22,23])]
          for part,idx in zip(['shoulder','elbow','wrist','hip','knee','ankle'],ids)}
ANGLES = {s+'_'+p for s in ('left','right') for p in ('shoulder','elbow','hip','knee')}

def validate(frame):
    def check(condition, field):
        if not condition:
            raise ValueError(field)

    def number(v):
        return type(v) in (int,float) and math.isfinite(v)

    required = set("version source stream_id frame_id timestamp angle_space landmarks angles valid confidence".split())
    check(isinstance(frame,dict) and required <= frame.keys(), 'fields')
    check(frame['version']=='1.0','version')
    for key in ('stream_id','source'):
        check(isinstance(frame[key],str) and frame[key].strip(),key)
    check(type(frame['frame_id']) is int and frame['frame_id']>=1,'frame_id')
    check(number(frame['timestamp']) and frame['timestamp']>=0,'timestamp')
    check(frame['angle_space'] in ('world_3d','image_2d'),'angle_space')
    for key,names in [('landmarks',JOINTS.keys()),('angles',ANGLES)]:
        check(isinstance(frame[key],dict) and frame[key].keys()==names,key)
    scores = []
    for name,p in frame['landmarks'].items():
        if p is None:
            continue
        check(isinstance(p,dict) and p.keys()=={'x','y','visibility'},name)
        check(number(p['x']) and number(p['y']),name)
        v=p['visibility']
        check(v is None or (number(v) and 0<=v<=1),name)
        if v is not None:
            scores.append(v)
    for name,v in frame['angles'].items():
        check(v is None or (number(v) and 0<=v<=180),name)
    full = all(v is not None for k in ('landmarks','angles') for v in frame[k].values())
    check(frame['valid'] is full,'valid')
    score=frame['confidence']
    if len(scores)==len(JOINTS):
        check(number(score) and math.isclose(score,min(scores),abs_tol=1e-6),'confidence')
    else:
        check(score is None,'confidence')
