cd /home/pi/assembly_vision
P=~/miniforge3/envs/assembly/bin/python
I=config/abcde_integration_pi_ui6_live_trial.yaml
for args in "640 480 asis 30" "1280 720 asis 30"; do
  echo "== PROFILE $args"; DISPLAY=:0 timeout 90 $P data/probe/res1280_20261203/disp_fps.py $args 20 $I 2>&1 | grep -E "RESULT|rror|Trace"; sleep 3
done
