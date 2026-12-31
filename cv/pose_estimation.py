"""Offline single-person MediaPipe inference on the raw PM_000 videos."""
from pathlib import Path
import csv
import hashlib
import os
import subprocess

import cv2

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / "data/.mplcache"))
import mediapipe as mp
from mediapipe.tasks.python import vision

DATA = Path(__file__).resolve().parents[2] / "data"
SAMPLES = DATA / "raw/REHAB24-6/samples"
OUT = DATA / "processed/REHAB24-6/mediapipe"
MODEL = DATA / "models/pose_landmarker_full.task"
SHA = "5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1"
LEFT, RIGHT, CENTER = (255,219,65), (76,169,255), (170,249,135)
CHAINS = [(CENTER,[11,12,24,23,11]),(LEFT,[11,13,15]),(RIGHT,[12,14,16]),
          (LEFT,[23,25,27]),(RIGHT,[24,26,28])]
BODY = [11,12,13,14,15,16,23,24,25,26,27,28]


def draw(img, pts, cam, n):
    h,w = img.shape[:2]
    visible = 0
    if pts:
        xy = {i:(round(p.x*w),round(p.y*h)) for i,p in enumerate(pts)
              if p.visibility >= .5 and i in BODY}
        visible = len(xy)
        for color,chain in CHAINS:
            for i,j in zip(chain,chain[1:]):
                if i in xy and j in xy:
                    for ink,size in [((26,18,12),6),(color,3)]:
                        cv2.line(img,xy[i],xy[j],ink,size,cv2.LINE_AA)
            for i in chain:
                if i in xy:
                    cv2.circle(img,xy[i],6,(26,18,12),-1,cv2.LINE_AA)
                    cv2.circle(img,xy[i],4,color,-1,cv2.LINE_AA)
    x=w-285
    cv2.rectangle(img,(x,12),(w-12,104),(41,26,14),-1)
    lines=[(f'MEDIAPIPE   /   CAM {cam}',CENTER),
           (f'F {n:04d}     {(n-1)/30:05.2f} s',(255,255,255)),
           (f'Visible  {visible:2}/12' if pts else 'NO POSE',RIGHT)]
    for k,(label,color) in enumerate(lines):
        cv2.putText(img,label,(x+14,37+27*k),cv2.FONT_HERSHEY_SIMPLEX,.60,color,1,cv2.LINE_AA)
    return visible


def run(cam):
    src=next(SAMPLES.glob(f'PM_000-Camera{cam}-30fps*.mp4'))
    cap=cv2.VideoCapture(str(src))
    if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-30)>.001:
        raise ValueError(src)
    count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w,h=(1280,720) if cam==17 else (432,768)
    stem=OUT/f'PM_000_c{cam}'
    options=vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
        running_mode=vision.RunningMode.VIDEO,num_poses=1)
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','bgr24',
         '-video_size',f'{w}x{h}','-framerate','30','-i','-','-c:v','libx264',
         '-preset','veryfast','-pix_fmt','yuv420p','-crf','18','-movflags','+faststart',stem.with_suffix('.mp4')]
    n=found=full=0
    try:
        with vision.PoseLandmarker.create_from_options(options) as detector, \
             stem.with_suffix('.csv').open('w',newline='') as f, \
             subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
            writer=csv.writer(f)
            writer.writerow('frame,timestamp,landmark_id,x_px,y_px,z_norm,visibility,presence,world_x,world_y,world_z'.split(','))
            while True:
                ok,img=cap.read()
                if not ok:
                    break
                H,W=img.shape[:2]
                data=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
                result=detector.detect_for_video(data,round(n*1000/30))
                timestamp=round(n/30,6)
                n+=1
                pts=result.pose_landmarks[0] if result.pose_landmarks else []
                if pts:
                    found+=1
                    for i,p in enumerate(pts):
                        q=result.pose_world_landmarks[0][i]
                        writer.writerow([n,timestamp,i,p.x*W,p.y*H,p.z,p.visibility,p.presence,q.x,q.y,q.z])
                else:
                    writer.writerow([n,timestamp]+[None]*9)
                view=cv2.resize(img,(w,h),interpolation=cv2.INTER_AREA)
                full+=draw(view,pts,cam,n)==12
                enc.stdin.write(view.tobytes())
                if n in (180,230,281,329,377):
                    cv2.imwrite(str(OUT/f'c{cam}_{n}.jpg'),view)
            enc.stdin.close()
            if enc.wait() or n!=count:
                raise RuntimeError(f'Encoding or decode failure: {n}/{count}')
    finally:
        cap.release()
    print(cam,n,found,full,flush=True)
    return cam,n,found,full


if __name__=='__main__':
    if hashlib.sha256(MODEL.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Model checksum mismatch')
    OUT.mkdir(parents=True,exist_ok=True)
    results=[run(c) for c in (17,18)]
    with (OUT/'summary.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['camera','frames','pose_frames','all_12_visibility_ge_0.5'])
        writer.writerows(results)
