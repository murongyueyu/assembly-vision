import subprocess, time, io, os, sys
import numpy as np
from PIL import Image
env = dict(os.environ, WAYLAND_DISPLAY='wayland-0', XDG_RUNTIME_DIR='/run/user/1000')
box = (112, 232, 703, 564)   # 窗口里视频区域(屏幕坐标，按 noVNC 截图 1:1 估)
prev = None; t0 = time.time(); changes = 0; n = 0; stamps = []
while time.time() - t0 < 12:
    a = time.time(); png = subprocess.run(['grim', '-t', 'ppm', '-'], env=env, capture_output=True).stdout
    im = np.asarray(Image.open(io.BytesIO(png)).convert('L').crop(box), dtype=np.int16); n += 1
    if prev is not None and np.abs(im - prev).mean() > 0.6: changes += 1
    prev = im
dt = time.time() - t0
print('截屏 %d 张 / %.1fs = %.1f 张/s；视频区域发生变化 %d 次 => 画面更新约 %.1f 次/s（上限受截屏速率限制）' % (n, dt, n / dt, changes, changes / dt))
