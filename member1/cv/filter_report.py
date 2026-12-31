"""Run python -m member1.cv.filter_report after cv.motion_features."""
import csv
import os
from pathlib import Path
import numpy as np
from .motion_features import DEST, METRICS
from .smoothing import AngleFilter

OUT = DEST.parent/'filtered'
os.environ.setdefault('MPLCONFIGDIR',str(DEST.parents[2]/'.mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
font = Path('/System/Library/Fonts/Hiragino Sans GB.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams['axes.unicode_minus']=False


def statistics(ref,raw,filtered,rep):
    good=(rep>0)&np.isfinite(ref)&np.isfinite(raw)&np.isfinite(filtered)
    n=int(good.sum())
    if not n:
        return [0]+['']*5
    triples=good[2:]&good[1:-1]&good[:-2]&(rep[2:]==rep[:-2])
    def jitter(a):
        return np.mean(abs(np.diff(a,n=2)[triples])) if triples.any() else np.nan
    # Positive lag means the filtered trace follows the input.
    scores=[]
    for k in range(9):
        take=good[:len(raw)-k]&good[k:]&(rep[:len(raw)-k]==rep[k:])
        x,y=raw[:len(raw)-k][take],filtered[k:][take]
        scores.append(np.corrcoef(x,y)[0,1] if len(x)>30 and min(x.std(),y.std())>1e-8 else np.nan)
    lag=int(np.nanargmax(scores)) if np.isfinite(scores).any() else ''
    vals=[np.mean(abs(a[good]-ref[good])) for a in (raw,filtered)]
    return [n,*[round(v,4) if np.isfinite(v) else '' for v in vals+[jitter(raw),jitter(filtered)]],lag]


def plot(t,rep,ref,raw,filtered,stats):
    fig,axes=plt.subplots(2,1,figsize=(12,7),height_ratios=[1.15,1])
    fig.subplots_adjust(left=.08,right=.97,top=.79,bottom=.13,hspace=.52)
    fig.text(.08,.93,'右肩外展   /   三条角度曲线对比',fontsize=20,color='#152d44')
    fig.text(.08,.872,'PM_000      ·      Camera 17 正面      ·      30 FPS      ·      5 次动作',color='#506579',fontsize=11)
    for ax,mask in zip(axes,[rep>0,(t>=15.6)&(t<=17.7)]):
        for y,name,c,lw in [(ref,'官方动捕','#1c3554',2),(raw,'MediaPipe 原始','#ef9040',2.2),(filtered,'滤波后','#008879',1.45)]:
            ax.plot(t[mask],y[mask],label=name,color=c,lw=lw)
        ax.set_xlim(t[mask][[0,-1]])
        ax.set_ylabel('角度 (°)')
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#dfe7ef')
        ax.tick_params(length=0,pad=6,colors='#446077')
    axes[0].legend(loc='lower right',bbox_to_anchor=(1,1),ncol=3,frameon=False)
    axes[0].set_title('全程',loc='left')
    for i in range(2,6):
        axes[0].axvline(t[rep==i][0],ls=':',color='#b8c6d4')
    axes[1].set_title('第 2 次动作峰值放大',loc='left')
    axes[1].set_xlabel('视频时间（秒）')
    fig.text(.08,.025,f'全程有效帧 {stats[0]}     |     平均绝对误差 {stats[1]:.2f}° → {stats[2]:.2f}°     |     估计滞后 {stats[-1]} 帧     |     曲线未作时间补偿',color='#455e70')
    fig.savefig(OUT/'right_shoulder.png',dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    with (DEST/'PM_000_frames.csv').open() as f:
        rows=list(csv.DictReader(f))
    ref=[r for r in rows if r['source']=='reference']
    rep=np.array([int(r['repetition_number'] or 0) for r in ref])
    t=np.array([float(r['timestamp']) for r in ref])
    with (OUT/'angles.csv').open('w',newline='') as a,(OUT/'metrics.csv').open('w',newline='') as m:
        fw,sw=csv.writer(a),csv.writer(m)
        fw.writerow('source frame timestamp repetition_number metric reference raw filtered valid status'.split())
        sw.writerow('source metric valid_frames mae_raw mae_filtered jitter_raw jitter_filtered lag_frames'.split())
        for source in ['c17','c18']:
            frames=[r for r in rows if r['source']==source]
            if len(frames)!=len(ref) or any(r['frame']!=s['frame'] or r['timestamp']!=s['timestamp'] for r,s in zip(frames,ref)):
                raise ValueError('Frame mismatch')
            for key in METRICS:
                filt=AngleFilter()
                triplets=[]
                for r,s in zip(frames,ref):
                    v=float(r[key] or 'nan')
                    y,state=filt.update(v)
                    fw.writerow([source,r['frame'],r['timestamp'],r['repetition_number'],key,s[key],r[key],
                                 round(y,5) if y is not None else '',int(y is not None),state])
                    triplets.append([float(s[key] or 'nan'),v,y])
                data=np.array(triplets,dtype=float).T
                stats=statistics(*data,rep)
                sw.writerow([source,key,*stats])
                if source=='c17' and key=='right_shoulder':
                    plot(t,rep,*data,stats)

if __name__=='__main__':
    main()
