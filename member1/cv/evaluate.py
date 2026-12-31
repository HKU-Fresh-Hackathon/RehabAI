"""Score held-out predictions. Ground truth is loaded only here."""
import json
from collections import defaultdict
from .validation_samples import DEST, sample, key
from .export_angles import raw, angles, triples, np, csv, ZipFile
from .pose_frame import JOINTS

ACTIONS=['','手臂外展','手臂 VW','桌面俯卧撑','腿部外展','弓步','深蹲']


def dist2d(gt, pred, width, height):
    shoulder=(gt[:,0]+gt[:,6])/2
    hip=(gt[:,3]+gt[:,9])/2
    torso=np.linalg.norm(shoulder-hip,axis=1)
    eligible=(np.isfinite(gt).all(-1)&(gt>=0).all(-1)&(gt<[width,height]).all(-1)
              & (np.isfinite(torso)&(torso>0))[:,None])
    dist=np.linalg.norm(gt-pred,axis=-1)
    return eligible,dist,dist<=.20*torso[:,None]


def score(r,cam,z2,z3):
    fs=json.loads((DEST/'predictions'/(key(r,cam)+'.json')).read_text())
    start,end=int(r['first_frame']),int(r['last_frame'])
    if [p['frame_id'] for p in fs]!=list(range(start,end+1)):
        raise ValueError(key(r,cam))
    prefix=f"Ex{r['exercise_id']}/{r['video_id']}"
    def load(z,suffix):
        with z.open(prefix+suffix+'-30fps.npy') as f:
            x=np.load(f,allow_pickle=False)[start-1:end]
            if len(x)!=len(fs):
                raise ValueError(prefix)
            return x
    gt2=load(z2,f'-c{cam}')[:,list(JOINTS.values())]
    gt3=angles(load(z3,''))
    xy=np.array([[[p['x'],p['y']] if p else [np.nan]*2 for p in
                  (frame['landmarks'][j] for j in JOINTS)] for frame in fs])
    eligible,dist,hit=dist2d(gt2,xy,fs[0]['width'],fs[0]['height'])
    def delta(k):
        return np.array([[frame[k][name] for name in triples] for frame in fs],float)-gt3
    return dict(eligible=eligible,dist=dist,hit=hit,raw=delta('raw_metrics'),
                err=delta('angles'),valid=np.array([p['valid'] for p in fs]))


def ratio(n,d):
    return round(100*int(n)/int(d),2) if d else ''


def avg(x):
    return round(float(np.mean(x)),3) if x.size else ''


def angle_stats(err,pre):
    mask=np.isfinite(err)&np.isfinite(pre)
    a=err[mask]
    return dict(angle_total=mask.size,angle_n=len(a),angle_coverage_pct=ratio(len(a),mask.size),
                raw_mae_deg=avg(abs(pre[mask])),mae_deg=avg(abs(a)),
                rmse_deg=round(float(np.sqrt(np.mean(a*a))),3) if len(a) else '',
                bias_deg=avg(a),p95_abs_deg=round(float(np.percentile(abs(a),95)),3) if len(a) else '')


def point_stats(eligible,dist,hit):
    good=eligible&np.isfinite(dist)
    hits=(good&hit).sum()
    return dict(points=int(eligible.sum()),visible=int(good.sum()),
                point_coverage_pct=ratio(good.sum(),eligible.sum()),mean_px=avg(dist[good]),
                pck20_pct=ratio(hits,eligible.sum()),pck20_visible_pct=ratio(hits,good.sum()))


def summary(d):
    v=d['valid']
    return dict(frames=len(v),full_frames=int(v.sum()),full_pct=ratio(v.sum(),len(v)),
                **angle_stats(d['err'],d['raw']),**point_stats(d['eligible'],d['dist'],d['hit']))


def save(name,rows):
    with (DEST/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    groups=defaultdict(list)
    clips=[]
    misses=[]
    with ZipFile(raw/'2d_joints.zip') as z2, ZipFile(raw/'3d_joints.zip') as z3:
        for r in sample():
            for cam in (17,18):
                d=score(r,cam,z2,z3)
                ex=int(r['exercise_id'])
                view=r['cam17_orientation']
                if cam==18:
                    view={'front':'profile','profile':'front','half-profile':'half-profile'}[view]
                meta=dict(video=r['video_id'],rep=r['repetition_number'],person=r['person_id'],
                          action=ACTIONS[ex],camera=cam,view=view,correctness=r['correctness'],
                          start=r['first_frame'],end=r['last_frame'])
                clips.append({**meta,**summary(d)})
                for group in [('overall','all'),('action',ACTIONS[ex]),('camera',cam),('view',view),
                              ('person',r['person_id']),('action_camera',f'Ex{ex}_c{cam}')]:
                    groups[group].append(d)
                if np.isfinite(d['err']).any():
                    i,j=np.unravel_index(np.nanargmax(abs(d['err'])),d['err'].shape)
                    misses.append({**meta,'frame':int(r['first_frame'])+i,'joint':list(triples)[j],
                                   'abs_error_deg':round(abs(d['err'][i,j]),2)})
    table,by_angle,by_point=[],[],[]
    for (group,label),items in groups.items():
        d={k:np.concatenate([x[k] for x in items]) for k in items[0]}
        info=dict(group=group,label=label,clips=len(items))
        table.append({**info,**summary(d)})
        for i,name in enumerate(triples):
            by_angle.append({**info,'joint':name,**angle_stats(d['err'][:,i],d['raw'][:,i])})
        for i,name in enumerate(JOINTS):
            by_point.append({**info,'joint':name,**point_stats(*(d[k][:,i] for k in ('eligible','dist','hit')))})
    for name,data in [('summary',table),('angles',by_angle),('points',by_point),('clips',clips),
                      ('worst_frames',sorted(misses,key=lambda r:-r['abs_error_deg']))]:
        save(name,data)
    print(table[0])


if __name__=='__main__':
    main()
