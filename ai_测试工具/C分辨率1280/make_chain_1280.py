# -*- coding: utf-8 -*-
"""Pi 上仓库根目录跑：另存 1280 整链试验配置（不改任何正式文件）：
prestart_check_1280_trial.yaml（observer→1280试验模板；workpiece/camera 哈希→试验文件；回放内参→1280）
process_sequence_1280_trial.yaml（prestart→上面）、abcde_integration_pi_ui6_1280_trial.yaml（sequence→上面+新哈希；沿用 live_trial 的 process+live_preview）。"""
import hashlib, re
sha = lambda p: hashlib.sha256(open(p, 'rb').read()).hexdigest()
C = 'config/'
t = open(C + 'prestart_check_size_candidate.yaml', encoding='utf-8').read()
t = t.replace('observer: tray_observation_v2.yaml', 'observer: tray_observation_1280_trial.yaml')
t = re.sub(r'workpiece_sha256: \w+', 'workpiece_sha256: ' + sha(C + 'workpiece_1280_trial.yaml'), t)
t = re.sub(r'camera_sha256: \w+', 'camera_sha256: ' + sha(C + 'camera_1280_trial.yaml'), t)
t = t.replace('fx: 603.8248', 'fx: 905.74').replace('width: 640', 'width: 1280').replace('height: 480', 'height: 720')
open(C + 'prestart_check_1280_trial.yaml', 'w', encoding='utf-8').write('# ★ 1280x720 整链试验（另存，C交接）；A模型/策略沿用640训练，未重标。\n' + t)
s = open(C + 'process_sequence_size_candidate.yaml', encoding='utf-8').read().replace('prestart: prestart_check_size_candidate.yaml', 'prestart: prestart_check_1280_trial.yaml')
open(C + 'process_sequence_1280_trial.yaml', 'w', encoding='utf-8').write(s)
i = open(C + 'abcde_integration_pi_ui6_live_trial.yaml', encoding='utf-8').read()
i = i.replace('sequence: process_sequence_size_candidate.yaml', 'sequence: process_sequence_1280_trial.yaml')
i = re.sub(r'sequence_sha256: \w+', 'sequence_sha256: ' + sha(C + 'process_sequence_1280_trial.yaml'), i)
open(C + 'abcde_integration_pi_ui6_1280_trial.yaml', 'w', encoding='utf-8').write(i)
print('ok'); [print(f, sha(C + f)[:12]) for f in ('prestart_check_1280_trial.yaml', 'process_sequence_1280_trial.yaml', 'abcde_integration_pi_ui6_1280_trial.yaml')]
