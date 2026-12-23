"""F：提示横幅不得压在摄像画面上；全屏/小屏下六步卡完整可见。

背景（2026-12-03 用户反馈）：C 的红色观察提示横幅画在视频区最上沿，
把料盘上沿切掉，操作者看不到料盘是否完全进入画面。
判据全部基于 OperatorView.geometry（渲染时记录的各块矩形），与像素阈值无关；
另用「有无横幅两次渲染，视频矩形内像素逐点相同」做硬证据。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from assemvision.ui.base import UIState                      # noqa: E402
from assemvision.ui.opencv_renderer import OpenCVRenderer    # noqa: E402
from assemvision.ui.workflow import SixStepWorkflow          # noqa: E402

LONG = ('C无盘、方向拒识或当前观察不完整：槽形匹配不足或四个方向无法可靠区分，'
        '最大深色块太小（0.6%），可能被遮挡或在画面外') * 3
SIZES = ((1024, 600), (1280, 720), (1920, 1080), (800, 480), (1024, 768))


def inter(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah


def inside(r, size):
    x, y, w, h = r
    return x >= 0 and y >= 0 and x + w <= size[0] and y + h <= size[1]


def make_state(frame, banner, **extra):
    view = SixStepWorkflow({'completion_seconds': 5.5}).update(0, True, {}, 0)
    view['rules'] = (('立柱', '63.000～65.000 mm'), ('顶盖', '67.500～69.500 mm'))
    view.update(extra)
    return UIState(frame=frame, workflow=view, banner=banner,
                   auto=dict(zone=(200, 150, 200, 150), ok=False, stage='顶盖',
                             progress=.1, hold=.3, message='请保持稳定'))


def main() -> int:
    rng = np.random.RandomState(3)
    frames = [rng.randint(0, 255, (480, 640, 3)).astype(np.uint8),
              rng.randint(0, 255, (960, 1280, 3)).astype(np.uint8)]
    n = 0
    for frame in frames:
        for size in SIZES:
            r = OpenCVRenderer(display=size, fullscreen=False)
            clean = r.render(make_state(frame, ''))
            vx, vy, vw, vh = r._operator.geometry['video']
            assert r._operator.geometry['banner'] is None
            for text, extra in (('E：等待D四槽匹配放行', {}), (LONG, {}),
                                ('', {'early_pick': True}), (LONG, {'early_pick': True})):
                canvas = r.render(make_state(frame, text, **extra))
                g = r._operator.geometry
                tag = '%s %s %r' % (frame.shape[:2], size, text[:6])
                assert g['video'] == (vx, vy, vw, vh), tag + ' 视频矩形不应随横幅变化'
                assert g['banner'] is not None, tag + ' 应显示提示'
                assert not inter(g['banner'], g['video']), tag + ' 横幅压到了视频矩形'
                assert inside(g['banner'], size), tag + ' 横幅出了画布'
                # 视频矩形内：横幅与否，除自动检测框的文字/进度条外不应有区别 ——
                # 取视频最上方 12 行（料盘常在此处被切）逐点比较。
                a = canvas[vy:vy + 12, vx:vx + vw]
                b = clean[vy:vy + 12, vx:vx + vw]
                if text or extra:
                    assert np.array_equal(a, b), tag + ' 视频上沿像素被改动'
                # 六步卡全部在画布内、互不相交、不压视频
                assert len(g['cells']) == 6, tag
                for i, c in enumerate(g['cells']):
                    assert inside(c, size), tag + ' 步骤卡出画布'
                    assert not inter(c, g['video']), tag + ' 步骤卡压视频'
                    assert not inter(c, g['banner']), tag + ' 步骤卡压横幅'
                    for d in g['cells'][i + 1:]:
                        assert not inter(c, d), tag + ' 步骤卡互相重叠'
                # 摄像画面要尽量大：至少占画布面积 40%
                assert vw * vh >= .4 * size[0] * size[1], tag + ' 视频画面太小'
                n += 1
            # 完成卡：出现时只占右栏，不盖摄像画面
            done = make_state(frame, '', complete=True, completed=6, elapsed='01:23.4',
                              completion_id=(1,), statuses=['done'] * 6)
            r.render(done)
            g = r._operator.geometry
            assert g['popup'] is not None and not inter(g['popup'], g['video']), '完成卡压视频'
            assert inside(g['popup'], size), '完成卡出画布'
            r.close()
    print('横幅/步骤卡布局 %d 组全部通过' % n)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
