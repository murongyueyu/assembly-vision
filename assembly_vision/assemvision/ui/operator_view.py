"""操作视图：摄像画面尽量大，信息收在右侧窄栏；文字在最终画布绘制。

布局（rev.3z.8 重设计）：
  顶部细条 = 标题；左 = 摄像画面（按比例放到最大，不被任何文字遮挡）；
  右栏自上而下 = 当前操作 / 用时 / 测量值 / 提示 / 合格范围 / 六步工序卡（紧凑竖排）；
  完成卡只出现在右栏，不盖摄像画面。颜色含义：黄=当前、绿=完成、灰=待进行、红=错误/不合格。
"""
from __future__ import annotations

import time
import cv2
import numpy as np

BG = (23, 19, 14)
CARD = (42, 34, 26)
INK = (244, 240, 232)
MUTED = (173, 160, 141)
GREEN = (154, 218, 65)
AMBER = (81, 196, 248)
RED = (103, 105, 246)
WARN_BG = (56, 45, 99)
STATUS_TEXT = {'done': '完成', 'failed': '未通过', 'current': '当前', 'pending': '待进行'}


class OperatorView:
    def __init__(self, text, clock=time.monotonic):
        self.text, self.clock = text, clock
        self.seen = None
        self.popup_at = None
        self.frame = self.video = self.video_shape = None
        self.geometry = {}

    def render(self, state, width, height):
        view = state.workflow
        s = min(width / 1024., height / 600.)

        def f(size):
            return max(18, round(size * s))

        pad = max(10, round(14 * s))
        gap = max(3, round(5 * s))
        header = round(40 * s)
        footer = round(32 * s)
        canvas = np.full((height, width, 3), BG, np.uint8)
        items = []
        geo = self.geometry = {'size': (width, height), 'video': None, 'banner': None,
                               'cells': [], 'side': None, 'popup': None}

        def text(value, x, y, size=20, color=INK, anchor='la'):
            items.append((str(value), (int(x), int(y)), color, f(size), anchor))

        def wrap(value, max_width, size, limit):
            # ★ 按实际字体宽度换行；不把长错误原因缩成看不清的小字。
            font_size = f(size)
            font = self.text.font(font_size) if self.text.ok else None
            chunks, line = [], ''
            for ch in str(value):
                candidate = line + ch
                length = font.getlength(candidate) if font else len(candidate) * font_size
                if length > max_width and line:
                    chunks.append(line)
                    line = ch
                else:
                    line = candidate
            if line:
                chunks.append(line)
            if len(chunks) > limit:
                chunks = chunks[:limit]
                chunks[-1] = chunks[-1][:-1] + '…'
            return chunks, round(font_size * 1.4)

        def lines(value, x, y, max_width, size, limit, color=INK):
            chunks, step = wrap(value, max_width, size, limit)
            for i, line in enumerate(chunks):
                text(line, x, y + i * step, size, color)
            return len(chunks) * step

        text('ASSEMBLY / 装配检测', pad, round(8 * s), 18, MUTED)

        # ── 摄像画面：在「宽度扣掉最窄右栏、高度扣掉上下细条」的范围内按比例放到最大 ──
        fh, fw = state.frame.shape[:2] if state.frame is not None else (480, 640)
        avail_h = height - header - footer
        side_min = max(round(.27 * width), 270)
        scale = min((width - 3 * pad - side_min) / fw, avail_h / fh)
        nw, nh = max(1, round(fw * scale)), max(1, round(fh * scale))
        ox, oy = pad, header + (avail_h - nh) // 2
        sx = ox + nw + pad
        sw = width - sx - pad
        geo['video'] = (ox, oy, nw, nh)
        geo['side'] = (sx, header, sw, avail_h)
        if state.frame is not None:
            if self.frame is not state.frame or self.video_shape != (nw, nh):
                self.video = cv2.resize(state.frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
                self.frame, self.video_shape = state.frame, (nw, nh)
            canvas[oy:oy + nh, ox:ox + nw] = self.video
            for poly, color, thick in state.polygons:
                points = np.asarray(poly).reshape(-1, 2)
                if len(points) >= 3:
                    points = np.rint(points * scale + (ox, oy)).astype(np.int32)
                    cv2.polylines(canvas, [points], True, state.color(color), max(1, thick), cv2.LINE_8)
            for (x, y, w, h), label, color in state.boxes:
                p = (round(x * scale + ox), round(y * scale + oy))
                cv2.rectangle(canvas, p, (round((x + w) * scale + ox), round((y + h) * scale + oy)),
                              state.color(color), 2)
                # 仅主标签；字符按最终像素画，不再二次缩小。
                text(label, p[0], max(oy, p[1] - round(24 * s)), 18, state.color(color))
            auto = getattr(state, 'auto', None)
            if auto and auto.get('zone'):
                ax, ay, aw, ah = auto['zone']
                p1 = (round(ax * scale + ox), round(ay * scale + oy))
                p2 = (round((ax + aw) * scale + ox), round((ay + ah) * scale + oy))
                acolor = state.color('ok') if auto.get('ok') else state.color('warn')
                if auto.get('optical_center'):
                    acolor = (70,240,130) if auto.get('ok') else (60,190,255)
                cv2.rectangle(canvas, p1, p2, acolor, 3)
                if auto.get('optical_center'):
                    c = np.rint(np.array(auto['optical_center'])*scale+(ox,oy)).astype(int)
                    cv2.drawMarker(canvas,tuple(c),INK,cv2.MARKER_CROSS,18,2)
                if auto.get('center_px') and auto.get('marker_center_px'):
                    c = tuple(np.rint(np.array(auto['center_px'])*scale+(ox,oy)).astype(int))
                    p = tuple(np.rint(np.array(auto['marker_center_px'])*scale+(ox,oy)).astype(int))
                    cv2.arrowedLine(canvas,c,p,(255,220,80),2,tipLength=.3)
                text('自动%s检测' % auto.get('stage', ''), p1[0], max(oy, p1[1] - round(26 * s)),
                     18, acolor)
                hold = float(auto.get('hold') or 0.3)
                progress = float(auto.get('progress') or 0.) / hold if hold else 0.
                bar_w, bar_h = max(1, p2[0] - p1[0]), max(6, round(10 * s))
                bx, by = p1[0], p2[1] + round(8 * s)
                cv2.rectangle(canvas, (bx, by), (bx + bar_w, by + bar_h), state.color('idle'), -1)
                cv2.rectangle(canvas, (bx, by), (bx + round(bar_w * min(1., progress)), by + bar_h),
                              acolor, -1)
                if auto.get('message'):
                    text(str(auto['message'])[:26], bx, by + bar_h + round(20 * s), 16, acolor)
        else:
            cv2.rectangle(canvas, (ox, oy), (ox + nw, oy + nh), CARD, -1)
            text('等待相机画面', ox + nw // 2, oy + nh // 2, 24, MUTED, 'mm')

        # ── 右栏底部：六步工序卡（紧凑竖排），先算高度，给上面的提示区留余量 ──
        row_h = round(f(20) * 1.45)
        steps_h = 6 * row_h + 5 * gap
        steps_top = height - footer - steps_h
        rules = view.get('rules', ())
        rule_step = round(f(16) * 1.35)
        rules_top = steps_top - 2 * gap - len(rules) * rule_step

        # ── 右栏顶部：当前操作、用时、测量 ──
        y = header
        text('当前操作', sx, y, 16, MUTED)
        y += round(f(16) * 1.35)
        y += lines(view['action'], sx, y, sw, 26, 2, GREEN if view['complete'] else INK) + gap
        text('组装用时', sx, y + round(f(28) * .25), 16, MUTED)
        text(view['elapsed'], sx + sw, y, 28, AMBER, 'ra')
        y += round(f(28) * 1.35)
        measurement = view.get('measurement', {})
        if measurement:
            direction = measurement.get('mode') == 'direction'
            value = measurement.get('length_mm', measurement.get('height_mm'))
            passed = measurement.get('ok') and measurement.get(
                'direction_conforms' if direction else 'height_conforms') is True
            display = ('方向一致' if passed else '方向待确认') if direction else (
                ('%.2f mm' % value) if value is not None else '测量无效')
            text(display, sx, y, 28,
                 GREEN if passed else RED)
            text('合格' if passed else '请复测', sx + sw, y + round(f(28) * .1), 22,
                 GREEN if passed else RED, 'ra')
            y += round(f(28) * 1.35)

        # ── 提示区：横幅/原因都在右栏，绝不画进摄像画面 ──
        message = (measurement.get('reason', '') if measurement and (
                       not measurement.get('ok') or measurement.get('direction_conforms') is False)
                   else view.get('reason', '') if not measurement and view['completed'] in (2, 5)
                   else '')
        warning = state.banner or ('第三步检测未完成，请复位后按六步操作' if view.get('early_pick') else '')
        if warning or message:
            _, step = wrap('字', sw, 18, 1)
            padv = max(3, round(5 * s))
            total = max(1, (rules_top - y - gap - 2 * padv) // step)
            msg_n = min(2, total // 2) if warning and message else total
            warn_n = total - msg_n if warning and message else total
            if warning:
                chunks, _ = wrap(warning, sw - 2 * padv, 18, warn_n)
                box_h = len(chunks) * step + 2 * padv
                cv2.rectangle(canvas, (sx, y), (sx + sw, y + box_h), WARN_BG, -1)
                cv2.rectangle(canvas, (sx, y), (sx + max(3, round(4 * s)), y + box_h), RED, -1)
                geo['banner'] = (sx, y, sw, box_h)
                for i, line in enumerate(chunks):
                    text(line, sx + padv + round(6 * s), y + padv + i * step, 18, INK)
                y += box_h + gap
            if message:
                lines(message, sx, y, sw, 18, msg_n, AMBER)
        for i, (name, rule) in enumerate(rules):
            text('%s  %s' % (name, rule), sx, rules_top + i * rule_step, 16, MUTED)

        # ── 六步卡 ──
        for i, (label, status) in enumerate(zip(view['labels'], view['statuses'])):
            ry = steps_top + i * (row_h + gap)
            color = (GREEN if status == 'done' else RED if status == 'failed'
                     else AMBER if status == 'current' else MUTED)
            cv2.rectangle(canvas, (sx, ry), (sx + sw, ry + row_h), CARD, -1)
            cv2.rectangle(canvas, (sx, ry), (sx + max(3, round(5 * s)), ry + row_h), color, -1)
            if status in ('current', 'failed'):
                cv2.rectangle(canvas, (sx, ry), (sx + sw, ry + row_h), color, 2)
            geo['cells'].append((sx, ry, sw, row_h))
            ty = ry + (row_h - f(20)) // 2 - round(f(20) * .12)
            text('%02d' % (i + 1), sx + round(14 * s) + 4, ty, 20, color)
            text(label, sx + round(14 * s) + f(20) * 2 + 6, ty, 20,
                 INK if status != 'pending' else MUTED)
            text(STATUS_TEXT[status], sx + sw - round(8 * s), ty + round(f(20) * .1), 16, color, 'ra')

        text('I 检测  /  R 复位  /  F 全屏  /  Q 退出', pad, height - footer + round(6 * s), 16, MUTED)
        self.text.draw(canvas, items)

        # ★ 第一次实际渲染才开始计展示时长；缓存不能冻结到期判断。
        now = self.clock()
        ident = tuple(view['completion_id'])
        safe = view['complete'] and not warning and not view.get('fault')
        if safe and ident != self.seen:
            self.seen, self.popup_at = ident, now
        if not safe:
            self.popup_at = None
        if self.popup_at is not None and now - self.popup_at < view['completion_seconds']:
            self._completion(canvas, view, s, geo)
        return canvas

    def _completion(self, canvas, view, scale, geo):
        # 完成卡只占右栏上部，不盖摄像画面。
        sx, sy, sw, _ = geo['side']
        cs = min(scale, sw / 380.)
        ch = round(250 * cs)
        x, y, cw = sx, sy, sw
        geo['popup'] = (x, y, cw, ch)
        cv2.rectangle(canvas, (x, y), (x + cw, y + ch), CARD, -1)
        cv2.rectangle(canvas, (x, y), (x + cw, y + ch), GREEN, 2)
        cx = x + cw // 2
        r = round(20 * cs)
        cy = y + round(36 * cs)
        cv2.circle(canvas, (cx, cy), r, GREEN, -1, cv2.LINE_AA)
        check = np.array([(cx - r // 2, cy), (cx - r // 8, cy + r // 3), (cx + r // 2, cy - r // 3)], np.int32)
        cv2.polylines(canvas, [check], False, BG, max(2, round(3 * cs)), cv2.LINE_AA)
        mx = lambda v: max(18, round(v * cs))      # noqa: E731
        data = [('BINGO!', (cx, y + round(90 * cs)), INK, mx(46), 'mm'),
                ('本轮检测完成', (cx, y + round(135 * cs)), GREEN, mx(24), 'mm'),
                ('组装总用时  ' + view['elapsed'], (cx, y + round(176 * cs)), INK, mx(26), 'mm'),
                ('按 R 开始下一轮', (cx, y + round(220 * cs)), MUTED, 18, 'mm')]
        self.text.draw(canvas, data)
