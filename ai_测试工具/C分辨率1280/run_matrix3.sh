cd /home/pi/assembly_vision
P=~/miniforge3/envs/assembly/bin/python
sed 's/^  correlation_backend: box_sum_cached/  correlation_backend: box_sum_cached\n  execution_backend: process/' config/abcde_integration_pi_ui6_candidate.yaml > config/abcde_integration_pi_ui6_proc_trial.yaml
grep -n "execution_backend" config/abcde_integration_pi_ui6_proc_trial.yaml
I=config/abcde_integration_pi_ui6_proc_trial.yaml
for args in "640 480 asis 8" "640 480 live 30" "1280 720 live 30"; do
  echo "== PROC $args"; DISPLAY=:0 timeout 90 $P data/probe/res1280_20261203/disp_fps.py $args 25 $I 2>&1 | grep -E "RESULT|rror|Trace"; sleep 3
done
