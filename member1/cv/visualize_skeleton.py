"""PM_000 reference overlays. Requires Python, numpy, Pillow, ffmpeg and ffprobe."""
import csv, json, subprocess as sp
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from export_angles import raw, out

dest = out/'visualization'
shots = dest/'screenshots'
def font(n):
    for name in ('/System/Library/Fonts/Supplemental/Arial Bold.ttf','DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype(name,n)
        except OSError:
            pass
    raise RuntimeError('Install DejaVu Sans or Arial')
small, big = font(15), font(22)
left,right,core = '#52ddff','#ffae54','#85f2bb'
chains = [(core,[7,12,21,16,7]),(left,[7,8,9]),(left,[16,17,18]),
          (right,[12,13,14]),(right,[21,22,23])]
def rows(path,sep=','):
    with path.open(encoding='utf-8-sig') as f:
        return [r for r in csv.DictReader(f,delimiter=sep) if r['video_id']=='PM_000']

def paint(im,pts,c,n,r,label):
    d=ImageDraw.Draw(im)
    for color,ids in chains:
        p=[tuple(map(round,pts[k])) for k in ids]
        d.line(p,'#101624',5)
        d.line(p,color,3)
        for x,y in p:
            d.ellipse((x-5,y-5,x+5,y+5),color,'#0e1422',2)
    def panel(x,y,w,lines):
        d.rounded_rectangle((x,y,x+w,y+16+26*len(lines)),10,'#101c2b')
        for k,(txt,col) in enumerate(lines):
            d.text((x+12,y+8+k*26),txt,font=small if k else big,fill=col)
    panel(im.width-300,16,284,[(f'CAM {c}    /    PM_000',core),
        (f'FRAME {n:04}     {(n-1)/30:05.2f} s     30 fps','white'),
        ('ARM ABDUCTION    /    S01','white'),
        (label,core),('L   LEFT',left)])
    if r:
        panel(im.width-220,im.height-110,204,[('R   /   3D REF',right),
             (f"Shoulder    {float(r['right_shoulder']):.1f}°",'white'),
             (f"Elbow         {float(r['right_elbow']):.1f}°",'white')])

def render(c,angles,labels,checks):
    src=next((raw/'samples').glob(f'PM_000-Camera{c}-*.mp4'))
    meta=json.loads(sp.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_streams','-of','json',src]))['streams'][0]
    with ZipFile(raw/'2d_joints.zip') as z, z.open(f'Ex1/PM_000-c{c}-30fps.npy') as f:
        a=np.load(f,allow_pickle=False)
    W,H=meta['width'],meta['height']
    if meta['r_frame_rate']!='30/1' or a.shape!=(int(meta['nb_frames']),26,2) or not np.isfinite(a).all():
        raise ValueError('Video and joints mismatch')
    w,h=(1280,720) if c==17 else (432,768)
    xy=a*[w/W,h/H]
    target=dest/f'PM_000_camera{c}_overlay.mp4'
    cmd=['ffmpeg','-v','error','-xerror','-y']
    energy=[]
    with sp.Popen(cmd+['-i',src,'-vf',f'scale={w}:{h}','-pix_fmt','rgb24','-f','rawvideo','-'],stdout=sp.PIPE) as dec, sp.Popen(cmd+['-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',target],stdin=sp.PIPE) as enc:
        for n,p in enumerate(xy,1):
            im=Image.frombytes('RGB',(w,h),dec.stdout.read(w*h*3))
            region=(180,0,520,445) if c==17 else (60,120,220,470)
            gray=np.asarray(im.crop(region).convert('L'),dtype=np.int16)
            if n>1:
                energy.append(np.maximum(abs(gray-last)-6,0).sum())
            last=gray
            paint(im,p,c,n,angles.get(n),labels.get(n,'UNLABELED'))
            if n in checks:
                im.save(shots/f'c{c}_{n}.jpg',quality=94)
            enc.stdin.write(im.tobytes())
        if dec.stdout.read(1):
            raise ValueError('extra video frames')
        enc.stdin.close()
        if enc.wait() or dec.wait():
            raise RuntimeError('ffmpeg failed')
    # Diagnostic only: compare visible motion with projected right wrist speed.
    speed=np.linalg.norm(np.diff(a[:,14],axis=0),axis=1)
    t=np.arange(min(angles)-1,max(angles)-1)
    scores={k:np.corrcoef(np.array(energy)[t],speed[t+k])[0,1] for k in range(-10,11)}
    best=max(scores,key=scores.get)
    outside=np.any((a<0)|(a>=[W,H]),axis=2)
    print(c,best,scores[best],scores[0],flush=True)
    return [c,W,H,len(a),30,0,best,round(scores[best],4),round(scores[0],4),outside.any(axis=1).sum()]

def main():
    shots.mkdir(parents=True,exist_ok=True)
    angles={int(r['frame']):r for r in rows(out/'reference_angles.csv')}
    labels={}
    checks=set()
    for r in rows(raw/'Segmentation.csv',';'):
        start,end=int(r['first_frame']),int(r['last_frame'])
        label='CORRECT' if r['correctness']=='1' else 'INCORRECT'
        for n in range(start,end+1):
            labels[n]=f"REP {r['repetition_number']}     GT: {label}"
        peak=max(range(start,end+1),key=lambda i:float(angles[i]['right_shoulder']))
        checks.update([start,(start+peak)//2,peak,(peak+end)//2,end])
    print(sorted(checks)[:5],flush=True)
    with (dest/'alignment_report.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('camera width height frames fps applied_shift best_motion_lag peak_correlation zero_correlation frames_any_of_26_outside'.split())
        for c in [17,18]:
            writer.writerow(render(c,angles,labels,checks))
    sp.run(['ffmpeg','-v','error','-y','-i',dest/'PM_000_camera17_overlay.mp4','-i',dest/'PM_000_camera18_overlay.mp4','-filter_complex','[0:v]pad=1280:768:0:24:color=0x101c2b[a];[a][1:v]hstack','-c:v','libx264','-preset','veryfast','-crf','18','-movflags','+faststart',dest/'PM_000_comparison.mp4'],check=True)

if __name__=='__main__':
    main()
