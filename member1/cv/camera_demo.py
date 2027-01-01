"""Local single-person live pose preview. No image recording."""
import argparse
from collections import deque
import hashlib
import json
import sys
from time import monotonic, sleep
from uuid import uuid4

import cv2
import numpy as np
from .pose_api import PoseStream
from ..shared.pose_client import skeleton

TITLE = 'RehabAI | Live pose'
MINT, BLUE, ORANGE = (170,240,102), (255,201,65), (75,168,252)


def hint(frame):
    count = sum(p is not None for p in frame['landmarks'].values())
    if not count:
        return 'No pose: step into view'
    if count < 12:
        return f'{count}/12 visible: face camera, step back'
    return 'Tracking' if frame['valid'] else 'Check pose'


def overlay(image, frame, fps, latency):
    h,w = image.shape[:2]
    scale = min(960/w,640/h)
    W,H = round(w*scale),round(h*scale)
    canvas = cv2.resize(image,(W,H))
    pts,edges = skeleton(frame,W,H)
    xy = {k:tuple(map(round,v)) for k,v in pts.items()}
    for a,b in edges:
        cv2.line(canvas,xy[a],xy[b],MINT,3,cv2.LINE_AA)
    for name,point in xy.items():
        cv2.circle(canvas,point,5,BLUE if name.startswith('left') else ORANGE,-1,cv2.LINE_AA)
    panel = np.full((max(460,H),330,3),(44,29,16),np.uint8)
    def text(s,x,y,color=(245,242,235),size=.56):
        cv2.putText(panel,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    text('REHAB AI    /    LIVE',18,35,MINT,.74)
    text(hint(frame),18,71,MINT if frame['valid'] else ORANGE,.46)
    text('3D  (deg)',18,122)
    text('LEFT',146,122,BLUE)
    text('RIGHT',234,122,ORANGE)
    def fmt(v):
        return '--' if v is None else f'{v:.1f}'
    for i,j in enumerate(('shoulder','elbow','hip','knee')):
        y=164+i*39
        text(j.capitalize(),18,y)
        for x,side in [(146,'left'),(234,'right')]:
            text(fmt(frame['angles'][side+'_'+j]),x,y)
    text('Trunk tilt      '+fmt(frame['trunk_tilt']),18,332)
    text(f'{fps:.1f} FPS   |   inference {latency:.1f} ms',18,382,MINT,.50)
    text('Q / ESC   Exit',18,430)
    canvas=cv2.copyMakeBorder(canvas,0,len(panel)-H,0,0,cv2.BORDER_CONSTANT)
    return np.hstack((canvas,panel))


def run(args):
    from .pose_estimation import MODEL, SHA, mp, vision
    if hashlib.sha256(MODEL.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Invalid model file')
    opts=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
                                      running_mode=vision.RunningMode.VIDEO,num_poses=1)
    stream=PoseStream('live-'+uuid4().hex)
    times,latencies=deque(maxlen=31),deque(maxlen=300)
    prev_ms=-1
    complete=recovered=0
    previous=None
    start=None
    with vision.PoseLandmarker.create_from_options(opts) as detector:
        if args.video:
            cap=cv2.VideoCapture(args.video)
        else:
            cap=cv2.VideoCapture(args.camera)
            if not cap.isOpened() and sys.platform=='darwin':
                print('请在 macOS 弹窗中允许摄像头访问，等待 20 秒…',file=sys.stderr)
                for _ in range(10):
                    sleep(2)
                    if cap.open(args.camera,cv2.CAP_AVFOUNDATION):
                        break
        try:
            if not cap.isOpened():
                raise RuntimeError('Cannot open input. Check camera permission and --camera index.')
            if not args.video:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH,1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT,720)
                cap.set(cv2.CAP_PROP_FPS,30)
            rate=cap.get(cv2.CAP_PROP_FPS) or 30
            while True:
                ok,img=cap.read()
                if not ok:
                    if args.video and stream.frame_id:
                        break
                    raise RuntimeError('No frames. Check camera access.')
                if start is None:
                    start=monotonic()
                if args.video:
                    sleep(max(0,start+stream.frame_id/rate-monotonic()))
                now=monotonic()
                t=stream.frame_id/rate if args.video else now-start
                ms=max(prev_ms+1,round(t*1000))
                prev_ms=ms
                h,w=img.shape[:2]
                rgb=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(img,cv2.COLOR_BGR2RGB))
                before=monotonic()
                result=detector.detect_for_video(rgb,ms)
                latency=(monotonic()-before)*1000
                latencies.append(latency)
                points=None
                if result.pose_landmarks:
                    points=[[p.x*w,p.y*h,p.visibility,q.x,q.y,q.z] for p,q in
                            zip(result.pose_landmarks[0],result.pose_world_landmarks[0])]
                frame=stream.update(points,w,h)
                frame['timestamp']=round(t,6)
                times.append(now)
                fps=(len(times)-1)/(times[-1]-times[0]) if len(times)>1 else 0
                complete+=frame['valid']
                recovered+=previous is False and frame['valid']
                previous=frame['valid']
                if args.jsonl:
                    print(json.dumps(frame,allow_nan=False),flush=True)
                if not args.headless:
                    cv2.imshow(TITLE,overlay(img,frame,fps,latency))
                    if cv2.waitKey(1)&255 in (27,ord('q'),ord('Q')) or cv2.getWindowProperty(TITLE,cv2.WND_PROP_VISIBLE)<1:
                        break
                if args.seconds and monotonic()-start>=args.seconds:
                    break
        finally:
            cap.release()
            if not args.headless:
                cv2.destroyAllWindows()
    print(f'frames={stream.frame_id} full={complete} recovered={recovered} '
          f'fps={stream.frame_id/(monotonic()-start):.1f} inference_ms_median={np.median(latencies):.1f} '
          f'p95={np.percentile(latencies,95):.1f}',file=sys.stderr)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera',type=int,default=0)
    parser.add_argument('--video',help='Replay a local video instead of opening a camera')
    parser.add_argument('--seconds',type=float,default=0)
    parser.add_argument('--headless',action='store_true')
    parser.add_argument('--jsonl',action='store_true',help='Emit pose JSON to stdout')
    try:
        run(parser.parse_args())
    except RuntimeError as error:
        parser.exit(1, f'{error}\n请检查「系统设置 → 隐私与安全性 → 摄像头」及设备连接。\n')
