cd /home/pi/assembly_vision
P=~/miniforge3/envs/assembly/bin/python
I=config/abcde_integration_pi_ui6_candidate.yaml
for args in "640 480 asis 8" "1280 720 asis 8" "1280 720 asis 30" "1280 720 live 8" "1280 720 live 30" "640 480 live 30"; do
  echo "== $args"; DISPLAY=:0 timeout 80 $P data/probe/res1280_20261203/disp_fps.py $args 25 $I 2>&1 | grep -E "RESULT|Error|Traceback|rror"; sleep 3
done
