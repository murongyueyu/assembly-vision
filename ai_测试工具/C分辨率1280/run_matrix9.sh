cd /home/pi/assembly_vision
P=~/miniforge3/envs/assembly/bin/python
I=config/abcde_integration_pi_ui6_live_trial.yaml
for cap in 15; do
  echo "== 整链640(正式配置) 同样放着四件零件 ui封顶$cap"; DISPLAY=:0 timeout 90 $P data/probe/res1280_20261203/disp_fps.py 640 480 asis $cap 25 $I 2>&1 | grep -E "RESULT|rror|Trace"; sleep 3
done
