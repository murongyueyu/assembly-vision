# -*- coding: utf-8 -*-
"""A 分割(Segmenter.segment)单帧耗时：同一场景不同分辨率；opencv 线程=1(部署值)。只读，不改仓库。"""
import sys, os, time, json
sys.path.insert(0, os.getcwd())
import numpy as np, cv2
from assemvision.config import load_config
from assemvision.core.segment import Segmenter
cv2.setNumThreads(1)
wp = load_config('config/workpiece.yaml'); seg = Segmenter(wp)
d = sys.argv[1]; out = {}
for w, h, mm in [(640, 480, 0.7504), (1280, 720, 0.4992), (1920, 1080, 0.3319)]:
    img = cv2.imread(os.path.join(d, 'a_%dx%d_last.png' % (w, h)))
    ts = []
    for i in range(12):
        a = time.time(); seg.segment(img, ts=0.0, scale=1.0, want_features=True, mm_per_px=mm); ts.append((time.time() - a) * 1000)
    hs = []
    for i in range(12):
        a = time.time(); hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV); m = cv2.inRange(hsv, (10, 30, 90), (45, 180, 255))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)); hs.append((time.time() - a) * 1000)
    out['%dx%d' % (w, h)] = dict(segment_ms_median=round(float(np.median(ts[2:])), 1), basic_hsv_morph_ms=round(float(np.median(hs[2:])), 1))
    print(w, h, out['%dx%d' % (w, h)], flush=True)
json.dump(out, open(os.path.join(d, 'seg_cost.json'), 'w'), indent=1)
