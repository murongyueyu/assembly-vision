# -*- coding: utf-8 -*-
"""D开工联检 × 轮盘辐条完整性（2026-12-08，老师四项①）。

被测：core/checks.py 的 apply_spoke_to_prestart（纯函数）/ PrestartSpokeStage（编排）/
spoke_settings（配置校验）/ PrestartGate 对新报警状态 incomplete 的确认。
判据本身（core/spoke_check.py）归 A，不在这里测阈值；端到端那条用 A 的真机固定样本
tests/data/spoke_d435/（128x128 裁图）。

口径：只在开工前检查一次；已确认完整 → 照常；已确认缺 → 零件不完整报警（附约 N 号方位）；
未确认 / 未知 → 等待。★ 未知 ≠ 合格。
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _common import ROOT, wp_config                               # noqa: E402

from assemvision.config import load_config                        # noqa: E402
from assemvision.core import spoke_check as sc                    # noqa: E402
from assemvision.core.checks import (EvidenceStamp, PrestartGate,  # noqa: E402
                                     PrestartResult, PrestartSlot, PrestartSpokeStage,
                                     _prestart_summary, apply_spoke_to_prestart,
                                     spoke_settings)
from assemvision.imgio import imread_safe                         # noqa: E402

DATA = os.path.join(ROOT, 'tests', 'data', 'spoke_d435')
EXPECTED = {'slot_base': 'P1_base', 'slot_column': 'P2_column',
            'slot_wheel': 'P3_wheel', 'slot_cap': 'P4_cap'}
SETTINGS = {'freshness': {'max_age_s': 1.0, 'max_gap_s': 0.5},
            'association': {'min_object_inside': 0.8, 'min_slot_covered': 0.8,
                            'min_object_overlap': 0.15, 'other_slot_fraction': 0.05,
                            'max_glove_fraction': 0.0},
            'stability': {'match_frames': 3, 'match_hold_s': 0.0, 'alarm_frames': 3}}
SPOKE = {'enabled': True, 'slot': 'slot_wheel', 'config': 'spoke_check.yaml', 'every_n_frames': 1}


class _Obj:
    def __init__(self, contour):
        self.contour = contour


def _circle(cx, cy, r=30.0):
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1).astype('float32').reshape(-1, 1, 2)


def _result(index=0, wheel='match', captured_at=0.0):
    out = PrestartResult(EvidenceStamp(index, captured_at, (480, 640)), valid=True)
    for i, (sid, pid) in enumerate(EXPECTED.items()):
        state = wheel if sid == 'slot_wheel' else 'match'
        out.slots[sid] = PrestartSlot(pid, pid if state in ('match', 'wrong') else '', state,
                                      'x', i if state == 'match' else None)
    _prestart_summary(out)
    return out


def _objects():
    return [_Obj(_circle(100 + 60 * i, 200)) for i in range(4)]


def _fake(status, missing=(), reason=''):
    return sc.SpokeCheckResult(status=status, missing=list(missing),
                               missing_angles=[45.0 * (m - 1) for m in missing], reason=reason)


def _signature(r):
    return (r.state, r.allow_start, r.reason, r.valid,
            tuple((sid, s.state, s.observed, s.reason, s.object_index) for sid, s in r.slots.items()))


class _Counter:
    """check_spokes 计数桩：按顺序吐出预设结论。"""
    def __init__(self, *results):
        self.results, self.calls, self.seeds = list(results), 0, []

    def __call__(self, image, seed, p):
        self.calls += 1
        self.seeds.append(seed)
        return self.results[min(self.calls - 1, len(self.results) - 1)]


def _params(n=3, gap=15):
    return {'confirm_frames': n, 'max_unknown_gap': gap, 'vote_angle_tol_deg': 15.0}


def test_pure_function():
    print('\n[1] 纯函数：完整 / 缺 1 / 缺 2 / 未确认 / 未知 / 轮盘不匹配')
    base = _result()
    assert base.state == 'ready'
    out = apply_spoke_to_prestart(base, _fake(sc.COMPLETE))
    assert out is base and out.state == 'ready', '已确认完整 → 原样'
    for missing in ([3], [2, 6]):
        out = apply_spoke_to_prestart(base, _fake(sc.INCOMPLETE, missing))
        row = out.slots['slot_wheel']
        assert out.state == 'alarm' and row.state == 'incomplete' and not out.allow_start
        assert ('缺 %d 根' % len(missing)) in row.reason and '约 %s 号方位' % '、'.join(map(str, missing)) in row.reason, row.reason
        assert '零件不完整' in row.reason and '错' not in row.reason
        assert base.slots['slot_wheel'].state == 'match', '不改入参'
        print('   缺', missing, '->', row.reason)
    out = apply_spoke_to_prestart(base, None)
    assert out.state == 'wait' and out.slots['slot_wheel'].state == 'unknown'
    assert out.slots['slot_wheel'].reason == '辐条检查中'
    out = apply_spoke_to_prestart(base, None, pending=_fake(sc.UNKNOWN, reason='找不到外圈'))
    assert out.slots['slot_wheel'].reason == '辐条检查中：找不到外圈'
    out = apply_spoke_to_prestart(base, _fake(sc.UNKNOWN, reason='x'))
    assert out.state == 'wait', '未知 ≠ 合格'
    for state in ('missing', 'wrong', 'unknown'):
        r = _result(wheel=state)
        for c in (None, _fake(sc.INCOMPLETE, [1]), _fake(sc.COMPLETE)):
            assert apply_spoke_to_prestart(r, c) is r, '轮盘槽非匹配 → 辐条不参与'
    bad = replace(base, valid=False)
    assert apply_spoke_to_prestart(bad, _fake(sc.INCOMPLETE, [1])) is bad
    print('   OK')


def test_stage_flow():
    print('\n[2] 编排：多帧确认后沿用、不再调用；轮盘离槽清零；E 已开始不调用')
    stub = _Counter(_fake(sc.COMPLETE))
    st = PrestartSpokeStage(SPOKE, _params(3), check_fn=stub)
    img = np.zeros((480, 640, 3), 'uint8')
    states = [st.apply(_result(i), _objects(), img).state for i in range(6)]
    assert states == ['wait', 'wait', 'ready', 'ready', 'ready', 'ready'], states
    assert stub.calls == 3, '确认后不再调用（%d）' % stub.calls
    cx, cy = stub.seeds[0]
    assert abs(cx - 220) < 0.5 and abs(cy - 200) < 0.5, '种子 = 轮盘槽匹配物体的轮廓质心'
    # 轮盘离槽 → 清零；放回后重新检查
    st.apply(_result(6, wheel='missing'), _objects(), img)
    assert st.confirmed is None and st.last is None
    assert st.apply(_result(7), _objects(), img).state == 'wait'
    assert stub.calls == 4
    # 被手挡住（unknown）也清零：可能在手下换了件
    st.apply(_result(8, wheel='unknown'), _objects(), img)
    assert st.confirmed is None
    # E 已开始：不调用、不改结果
    st2 = PrestartSpokeStage(SPOKE, _params(3), check_fn=_Counter(_fake(sc.INCOMPLETE, [1])))
    for i in range(5):
        r = _result(i)
        assert st2.apply(r, _objects(), img, started=True) is r
    assert st2.calls == 0 and st2._check.calls == 0, 'E 已开始 → 不再调用辐条检查'
    # 缺辐条：确认前等待，确认后报警
    st3 = PrestartSpokeStage(SPOKE, _params(3), check_fn=_Counter(_fake(sc.INCOMPLETE, [4])))
    states = [st3.apply(_result(i), _objects(), img).state for i in range(4)]
    assert states == ['wait', 'wait', 'alarm', 'alarm'], states
    # 未知不投票：一直未知 → 一直等待，不放行
    st4 = PrestartSpokeStage(SPOKE, _params(3), check_fn=_Counter(_fake(sc.UNKNOWN, reason='手套遮挡')))
    outs = [st4.apply(_result(i), _objects(), img) for i in range(10)]
    assert all(o.state == 'wait' and not o.allow_start for o in outs)
    assert outs[-1].slots['slot_wheel'].reason == '辐条检查中：手套遮挡'
    # 复位（按 R）
    st3.reset()
    assert st3.confirmed is None
    print('   OK')


def test_interval():
    print('\n[3] 调用间隔：every_n_frames=4 → 每 4 个 D 帧调一次')
    stub = _Counter(_fake(sc.COMPLETE))
    st = PrestartSpokeStage(dict(SPOKE, every_n_frames=4), _params(3), check_fn=stub)
    img = np.zeros((480, 640, 3), 'uint8')
    for i in range(8):
        st.apply(_result(i), _objects(), img)
    assert stub.calls == 2, stub.calls
    for i in range(8, 20):
        st.apply(_result(i), _objects(), img)
    assert stub.calls == 3 and st.confirmed is not None, '第 3 次调用后确认，之后不再调用'
    print('   OK')


def test_gate():
    print('\n[4] PrestartGate：incomplete 按 alarm_frames 确认；完整才累计放行')
    gate = PrestartGate(EXPECTED, SETTINGS)
    seen = []
    for i in range(4):
        r = apply_spoke_to_prestart(_result(i, captured_at=0.1 * i), _fake(sc.INCOMPLETE, [2]))
        out = gate.update(r, 0.1 * i)
        seen.append((out.state, out.slots['slot_wheel'].state, out.allow_start))
    assert seen[0][:2] == ('wait', 'unknown') and seen[2][:2] == ('alarm', 'incomplete'), seen
    assert not any(a for _, _, a in seen)
    gate = PrestartGate(EXPECTED, SETTINGS)
    outs = [gate.update(apply_spoke_to_prestart(_result(i, captured_at=0.1 * i), None), 0.1 * i)
            for i in range(5)]
    assert not any(o.allow_start for o in outs), '未确认辐条 → 永不放行'
    gate = PrestartGate(EXPECTED, SETTINGS)
    outs = [gate.update(apply_spoke_to_prestart(_result(i, captured_at=0.1 * i), _fake(sc.COMPLETE)), 0.1 * i)
            for i in range(4)]
    assert outs[2].allow_start and outs[3].allow_start, '已确认完整 → 照常放行'
    print('   OK')


def test_switch_off():
    print('\n[5] 开关：缺省 / enabled=false → None（不接入，结果逐字段不变）；键集合严格')
    assert spoke_settings(SETTINGS) is None
    assert spoke_settings(dict(SETTINGS, spoke=dict(SPOKE, enabled=False))) is None
    assert spoke_settings(dict(SETTINGS, spoke=SPOKE)) == SPOKE
    for bad in (dict(SPOKE, extra=1), {k: v for k, v in SPOKE.items() if k != 'slot'},
                dict(SPOKE, enabled='yes'), dict(SPOKE, every_n_frames=0),
                dict(SPOKE, every_n_frames=1.5)):
        try:
            spoke_settings(dict(SETTINGS, spoke=bad))
        except ValueError:
            continue
        raise AssertionError('应拒绝非法辐条配置：%r' % bad)
    # 正式D配置（有 spoke 段就必须合法且默认关）
    for name in ('prestart_check_size_candidate.yaml',):
        path = os.path.join(ROOT, 'config', name)
        if os.path.exists(path):
            data = load_config(path).data
            assert spoke_settings(data) is None, name + ' 的辐条开关默认必须关'
            if 'spoke' in data:
                assert os.path.exists(os.path.join(ROOT, 'config', data['spoke']['config']))
    # 关闭时 pipeline 不构造 stage；这里钉：同一组结果不经 apply 与原结果逐字段一致
    r = _result()
    assert _signature(r) == _signature(_result())
    print('   OK')


def test_real_samples():
    print('\n[6] 端到端：A 的真机样本（128x128 裁图）经真 check_spokes + 投票 → 联检结论')
    p = sc.load_params(load_config(os.path.join(ROOT, 'config', 'spoke_check.yaml')), wp_config())
    meta = json.load(open(os.path.join(DATA, 'samples.json'), encoding='utf-8'))
    for name, state, needle in (('full_01', 'ready', None),
                                ('miss1_01', 'alarm', '约 1 号方位'),
                                ('miss2gap_04', 'alarm', '约 1、3 号方位')):
        img = imread_safe(os.path.join(DATA, name + '.png'))
        assert img is not None, name
        cx, cy = meta[name]['center_in_crop'] or (64.0, 64.0)
        st = PrestartSpokeStage(SPOKE, p)
        objs = [_Obj(_circle(10, 10, 3)) for _ in range(4)]
        objs[2] = _Obj(_circle(cx + 2.0, cy - 2.0, 30.0))     # 种子故意偏 2px
        outs = [st.apply(_result(i), objs, img) for i in range(int(p['confirm_frames']) + 1)]
        assert outs[0].state == 'wait', '第一帧未确认 → 等待'
        out = outs[-1]
        assert out.state == state, (name, out.state, out.slots['slot_wheel'].reason)
        if needle:
            assert needle in out.slots['slot_wheel'].reason, out.slots['slot_wheel'].reason
        print('   %-12s -> %s %s' % (name, out.state, out.slots['slot_wheel'].reason if needle else ''))
    print('   OK')


def main():
    test_pure_function()
    test_stage_flow()
    test_interval()
    test_gate()
    test_switch_off()
    test_real_samples()
    print('\n[test_prestart_spoke] 全部通过')


if __name__ == '__main__':
    main()
