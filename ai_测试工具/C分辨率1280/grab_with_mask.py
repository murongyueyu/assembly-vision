import sys, os
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.segment import Segmenter
from assemvision.sources.factory import make_source
wp = load_config('config/workpiece_1280_trial.yaml'); cam = load_config('config/camera_1280_trial.yaml')
src = make_source(cam, None, None); src.open(); src.apply_locked_controls()
for _ in range(20): f = src.read(want_full=False)
img = f.left.copy(); cv2.imencode('.png', img)[1].tofile('data/probe/res1280_20261203/parts_full.png')
sg = Segmenter(wp).segment(img, scale=1., mm_per_px=0.4707)
print('brass px', int(sg.brass_mask.sum()), 'metal px', int(sg.metal_mask.sum()), 'blobs', len(sg.brass_blobs or []), [ (round(b.area_px), tuple(round(v) for v in b.centroid)) for b in (sg.brass_blobs or [])][:8])
vis = img.copy(); vis[sg.brass_mask > 0] = (0, 0, 255); vis[sg.metal_mask > 0] = (255, 0, 0)
cv2.imencode('.png', np.hstack([img, vis])[:, :]) [1].tofile('data/probe/res1280_20261203/parts_mask.png'); src.close(); os._exit(0)
