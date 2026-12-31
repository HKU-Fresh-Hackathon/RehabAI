"""Offline client: standard library only. Pass one stream per file."""
import json
from pathlib import Path


def frames(path):
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            yield json.loads(line)


def repetition(path, number):
    """Keep invalid frames and timestamps; missing measurements are None."""
    rows = [p for p in frames(path) if p['repetition_number']==number]
    if not rows:
        raise ValueError(f'No repetition {number}')
    return rows


def skeleton(frame, width, height):
    """Scale from unmirrored original image to a full-frame canvas."""
    pts = {key:(p['x']*width/frame['width'],p['y']*height/frame['height'])
           for key,p in frame['landmarks'].items() if p is not None}
    edges = [('left_shoulder','right_shoulder'), ('left_hip','right_hip')]
    for side in ('left','right'):
        for chain in [('shoulder','elbow','wrist'),('shoulder','hip','knee','ankle')]:
            edges.extend((side+'_'+a,side+'_'+b) for a,b in zip(chain,chain[1:]))
    return pts, [(a,b) for a,b in edges if a in pts and b in pts]
