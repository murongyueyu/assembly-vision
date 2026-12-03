cd /home/pi/assembly_vision
P=~/miniforge3/envs/assembly/bin/python
I=config/abcde_integration_pi_ui6_live_trial.yaml
run(){ echo "== $1 | $2"; env $1 DISPLAY=:0 timeout 90 $P data/probe/res1280_20261203/disp_fps.py 1280 720 asis $2 20 $I 2>&1 | grep -E "RESULT|rror|Trace"; sleep 3; }
run SWITCH=0.001 30
run X=1 15
run SWITCH=0.001 15
run SWITCH=0.0005 12
