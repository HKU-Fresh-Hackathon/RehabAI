"""Single-person pose v1.0. All inputs are sequential at 30 Hz."""
import csv
import json
from itertools import groupby
from pathlib import Path
import numpy as np
from .motion_features import MP, METRICS, measure, map_pose, out
from .pose_frame import validate
from .smoothing import AngleFilter


class PoseStream:
    """One instance for each independent 30 FPS stream."""
    def __init__(self, stream_id):
        self.stream_id = stream_id
        self.frame_id = 0
        self.filters = {k: AngleFilter() for k in METRICS}

    def update(self, points, width, height, repetition=None):
        # Each row is [x_px, y_px, visibility, world_x, world_y, world_z].
        a = np.full((33, 6), np.nan) if points is None else np.asarray(points, dtype=float)
        if a.shape != (33, 6) or width <= 0 or height <= 0:
            raise ValueError('Expected 33x6 and positive image dimensions')
        scores = a[:, 2].copy()
        scores[~np.isfinite(a[:, :3]).all(axis=1) | (scores > 1)] = np.nan
        landmarks = {}
        for name, i in MP.items():
            landmarks[name] = (dict(x=float(a[i,0]), y=float(a[i,1]), visibility=float(scores[i]))
                               if scores[i] >= .5 else None)
        coords = map_pose(a[None,:,3:], scores[None,:])
        values = measure(coords, -1)[0]
        raw, filtered, status = {}, {}, {}
        for name, value in zip(METRICS, values):
            raw[name] = round(float(value), 4) if np.isfinite(value) else None
            y, status[name] = self.filters[name].update(raw[name])
            filtered[name] = round(y, 5) if y is not None else None
        tilt = filtered.pop('trunk_tilt')
        confidence = (min(p['visibility'] for p in landmarks.values())
                      if all(landmarks.values()) else None)
        self.frame_id += 1
        frame = dict(version='1.0', source='mediapipe', stream_id=self.stream_id,
                     frame_id=self.frame_id, timestamp=round((self.frame_id-1)/30, 6),
                     width=width, height=height, repetition_number=repetition,
                     angle_space='world_3d', landmarks=landmarks, confidence=confidence,
                     angles=filtered, trunk_tilt=tilt, raw_metrics=raw, status=status,
                     valid=confidence is not None and None not in filtered.values())
        validate(frame)
        return frame


def video_frames(path):
    """Infer from raw 30 FPS video. No ground truth or index is required."""
    from .pose_estimation import cv2, mp, vision, MODEL, SHA, hashlib
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA:
        raise ValueError('Model checksum mismatch')
    stream = PoseStream(Path(path).stem)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS)-30) > .001:
            raise ValueError('Expected a readable 30 FPS video')
        opts = vision.PoseLandmarkerOptions(base_options=mp.tasks.BaseOptions(
            model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO, num_poses=1)
        with vision.PoseLandmarker.create_from_options(opts) as detector:
            while True:
                ok, image = cap.read()
                if not ok:
                    break
                h,w = image.shape[:2]
                rgb = mp.Image(image_format=mp.ImageFormat.SRGB,
                               data=cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
                result = detector.detect_for_video(rgb, round(stream.frame_id*1000/30))
                points = None
                if result.pose_landmarks:
                    points = [[p.x*w,p.y*h,p.visibility,q.x,q.y,q.z] for p,q in
                              zip(result.pose_landmarks[0], result.pose_world_landmarks[0])]
                yield stream.update(points,w,h)
        if stream.frame_id != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
            raise IOError('Incomplete video decode')
    finally:
        cap.release()


def cached_frames(cam):
    """Replay task 09 without invoking the model again."""
    width,height = {17:(1920,1080),18:(1080,1920)}[cam]
    stream = PoseStream(f'PM_000-c{cam}')
    reps = {}
    with (out/'mocap_index.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            if row['video_id']=='PM_000':
                for n in range(int(row['first_frame']),int(row['last_frame'])+1):
                    reps[n] = int(row['repetition_number'])
    with (out/f'mediapipe/PM_000_c{cam}.csv').open() as f:
        for n,group in groupby(csv.DictReader(f),lambda r:int(r['frame'])):
            rows = list(group)
            if n!=stream.frame_id+1 or any(abs(float(r['timestamp'])-(n-1)/30)>1e-5 for r in rows):
                raise ValueError(f'Frame/time mismatch: {n}')
            points = None
            if len(rows)!=1 or rows[0]['landmark_id']:
                rows.sort(key=lambda r:int(r['landmark_id']))
                if [int(r['landmark_id']) for r in rows]!=list(range(33)):
                    raise ValueError(f'Incomplete landmarks: {n}')
                points = [[float(r[k]) for k in ('x_px','y_px','visibility','world_x','world_y','world_z')]
                          for r in rows]
            yield stream.update(points,width,height,reps.get(n))
    if stream.frame_id!=1304:
        raise ValueError('Incomplete PM_000')


def export(frames, stem):
    """JSONL for overlay, one-row-per-frame CSV for motion analysis."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True,exist_ok=True)
    fields = ['stream_id','frame_id','timestamp','repetition_number','valid','confidence']
    with stem.with_suffix('.jsonl').open('w') as j, stem.with_suffix('.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow([*fields,*METRICS])
        for frame in frames:
            j.write(json.dumps(frame,allow_nan=False,separators=(',',':'))+'\n')
            writer.writerow([*(frame[k] for k in fields),*(frame['angles'][k] for k in METRICS[:-1]),frame['trunk_tilt']])


if __name__=='__main__':
    for camera in (17,18):
        export(cached_frames(camera),out/f'delivery/PM_000_c{camera}')
