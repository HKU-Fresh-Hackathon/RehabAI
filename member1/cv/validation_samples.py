"""Sample complete repetitions without selecting on prediction quality."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from .export_angles import raw, out

DEST = out / 'validation'


def sample():
    selected = {}
    with (raw/'Segmentation.csv').open() as f:
        for r in csv.DictReader(f,delimiter=';'):
            if r['person_id']=='1' or r['mocap_erroneous']!='0':
                continue
            group=tuple(r[k] for k in ('person_id','exercise_id','correctness'))
            selected.setdefault(group,r)
    return list(selected.values())


def key(r,cam):
    return f"{r['video_id']}_{cam}_{r['repetition_number']}"


def predict(path,r,cam):
    from .pose_estimation import cv2, mp, vision, MODEL
    from .pose_api import PoseStream
    start,end=int(r['first_frame']),int(r['last_frame'])
    first=max(1,start-10)
    cap=cv2.VideoCapture(str(path))
    stream=PoseStream(key(r,cam))
    opts=vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(
        model_asset_path=str(MODEL)),running_mode=vision.RunningMode.VIDEO,num_poses=1)
    result=[]
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-30)>.001:
            raise ValueError(path)
        cap.set(cv2.CAP_PROP_POS_FRAMES,first-1)
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            for n in range(first,end+1):
                ok,image=cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES))!=n:
                    raise ValueError((path,n))
                h,w=image.shape[:2]
                rgb=mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB))
                pred=detector.detect_for_video(rgb,round((n-1)*1000/30))
                points=None
                if pred.pose_landmarks:
                    points=[[p.x*w,p.y*h,p.visibility,q.x,q.y,q.z] for p,q in
                            zip(pred.pose_landmarks[0],pred.pose_world_landmarks[0])]
                frame=stream.update(points,w,h)
                if n>=start:
                    frame.update(frame_id=n,timestamp=round((n-1)/30,6))
                    result.append(frame)
    finally:
        cap.release()
    return result


def main():
    from .pose_estimation import MODEL,SHA,hashlib
    if hashlib.sha256(MODEL.read_bytes()).hexdigest()!=SHA:
        raise ValueError('Model checksum mismatch')
    cache=DEST/'predictions'
    cache.mkdir(parents=True,exist_ok=True)
    rows=sample()
    with ZipFile(raw/'videos.zip') as z, TemporaryDirectory() as temp:
        for cam in [17,18]:
            for i,r in enumerate(rows):
                target=cache/(key(r,cam)+'.json')
                if target.exists():
                    continue
                prefix=f"Ex{r['exercise_id']}/{r['video_id']}-Camera{cam}-30fps"
                name=next(n for n in z.namelist() if n.startswith(prefix))
                path=Path(temp)/Path(name).name
                if not path.exists():
                    path.write_bytes(z.read(name))
                frames=predict(path,r,cam)
                tmp=target.with_suffix('.part')
                tmp.write_text(json.dumps(frames,allow_nan=False))
                tmp.replace(target)
                print(cam,i+1,len(rows),key(r,cam),flush=True)

if __name__=='__main__':
    main()
