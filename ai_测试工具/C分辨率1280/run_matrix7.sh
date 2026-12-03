cd /home/pi/assembly_vision
P=~/miniforge3/envs/assembly/bin/python
I=config/abcde_integration_pi_ui6_live_trial.yaml
for cap in 30 20 15; do for res in "1280 720" "640 480"; do
  echo "== wrapcache $res cap$cap"; DISPLAY=:0 timeout 90 $P data/probe/res1280_20261203/disp_fps.py $res asis $cap 20 $I 2>&1 | grep -E "RESULT|rror|Trace"; sleep 3
done; done
