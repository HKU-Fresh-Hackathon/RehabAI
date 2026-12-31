"""Run from RehabAI: python -m member1.cv.motion_features"""
import csv
from itertools import groupby
from zipfile import ZipFile
import numpy as np
from .export_angles import angles, triples, raw, out
from .pose_frame import JOINTS

MP = {side+'_'+part: base+offset
      for side,offset in [('left',0),('right',1)]
      for part,base in zip(('shoulder','elbow','wrist','hip','knee','ankle'),
                           (11,13,15,23,25,27))}
METRICS = [*triples,'trunk_tilt']
DEST = out/'features'


def map_pose(world, visibility, threshold=.5):
    """Return the 12 shared landmarks in REHAB indexing; unused slots are NaN."""
    xyz = np.full((len(world),26,3),np.nan)
    for key,idx in MP.items():
        good = np.isfinite(visibility[:,idx]) & (visibility[:,idx]>=threshold)
        xyz[good,JOINTS[key]] = world[good,idx]
    return xyz


def measure(xyz, up_y):
    """3D included angles and unsigned inclination relative to source vertical."""
    if up_y not in (-1,1):
        raise ValueError('up_y must be -1 or 1')
    xyz = np.where(np.isfinite(xyz[:,:,:3]),xyz[:,:,:3],np.nan)
    axis = xyz[:,[7,12]].mean(1)-xyz[:,[16,21]].mean(1)
    tilt = np.degrees(np.arctan2(np.hypot(axis[:,0],axis[:,2]),up_y*axis[:,1]))
    tilt[np.linalg.norm(axis,axis=1)<1e-10] = np.nan
    return np.column_stack((angles(xyz),tilt))


def load_mp(path):
    world,vis = [],[]
    with path.open() as f:
        for frame,group in groupby(csv.DictReader(f),lambda r:int(r['frame'])):
            rows = list(group)
            if frame!=len(world)+1 or any(abs(float(r['timestamp'])-(frame-1)/30)>1e-5 for r in rows):
                raise ValueError(f'Frame/time mismatch at {frame}')
            points,scores = np.full((33,3),np.nan),np.full(33,np.nan)
            if len(rows)!=1 or rows[0]['landmark_id']!='':
                if sorted(int(r['landmark_id']) for r in rows)!=list(range(33)):
                    raise ValueError(f'Invalid landmark IDs at {frame}')
                for r in rows:
                    i=int(r['landmark_id'])
                    points[i]=[float(r['world_'+k]) for k in 'xyz']
                    scores[i]=float(r['visibility'])
            world.append(points)
            vis.append(scores)
    return map_pose(np.array(world),np.array(vis))


def cell(x):
    return round(float(x),4) if np.isfinite(x) else ''


def main():
    DEST.mkdir(exist_ok=True)
    with (out/'mocap_index.csv').open(encoding='utf-8-sig') as f:
        segments=[r for r in csv.DictReader(f) if r['video_id']=='PM_000']
    if not segments:
        raise ValueError('Missing PM_000 segments')
    with ZipFile(raw/'3d_joints.zip') as z, z.open('Ex1/PM_000-30fps.npy') as f:
        values={'reference':measure(np.load(f,allow_pickle=False),1)}
    for cam in (17,18):
        values[f'c{cam}']=measure(load_mp(out/f'mediapipe/PM_000_c{cam}.csv'),-1)
    size=len(values['reference'])
    if any(len(v)!=size for v in values.values()):
        raise ValueError('Frame count mismatch')
    reps=['']*size
    for r in segments:
        a,b=int(r['first_frame']),int(r['last_frame'])
        if not 1<=a<=b<=size or any(reps[a-1:b]):
            raise ValueError('Invalid segment')
        reps[a-1:b]=[r['repetition_number']]*(b-a+1)
    with (DEST/'PM_000_frames.csv').open('w',newline='') as ff, (DEST/'PM_000_motion.csv').open('w',newline='') as fs:
        fw,sw=csv.writer(ff),csv.writer(fs)
        ids=['video_id','source','repetition_number']
        fw.writerow(ids+['frame','timestamp',*METRICS,'valid_angles'])
        sw.writerow(ids+['metric','total_frames','usable_frames','coverage','min_deg','max_deg','observed_range_deg'])
        for src,v in values.items():
            for i,row in enumerate(v):
                fw.writerow(['PM_000',src,reps[i],i+1,round(i/30,6),*map(cell,row),np.isfinite(row[:8]).sum()])
            for r in segments:
                part=v[int(r['first_frame'])-1:int(r['last_frame'])]
                for name,col in zip(METRICS,part.T):
                    valid=col[np.isfinite(col)]
                    stats=[valid.min(),valid.max(),np.ptp(valid)] if len(valid)>=2 else [np.nan]*3
                    sw.writerow(['PM_000',src,r['repetition_number'],name,len(col),len(valid),
                                 cell(len(valid)/len(col)),*map(cell,stats)])

if __name__=='__main__':
    main()
