import sys, os, yaml
p = 'config/tray_observation_1280_trial.yaml'
s = yaml.safe_load(open(p, encoding='utf-8')); s['outline']['v_max'] = 40; s['outline']['s_max'] = 255
s['outline_note_1280'] = '2026-12-03 1280试验：s_max 120->255、v_max 140->40，使轮廓中心与空盘四角中心差<2px（s120会漏掉高饱和暗像素致偏心约14px）'
txt = open(p, encoding='utf-8').read().split('\n', 1)[0] + '\n' + yaml.safe_dump(s, allow_unicode=True, sort_keys=False)
open(p, 'w', encoding='utf-8').write(txt); print('ok', s['outline'])
