cd /home/pi/assembly_vision
P=~/miniforge3/envs/assembly/bin/python
export CAM_YAML=config/camera_1280_trial.yaml WP=config/workpiece_1280_trial.yaml CAL=config/calibration_1280_trial.yaml NO_GUARD_PATCH=1
I=config/abcde_integration_pi_ui6_1280_trial.yaml
sed -i 's/^  ui_fps: 30/  ui_fps: 30/' $I
for cap in 15 30; do
  echo "== 整链1280 ui封顶$cap"; DISPLAY=:0 timeout 90 $P data/probe/res1280_20261203/disp_fps.py 1280 720 asis $cap 25 $I 2>&1 | grep -E "RESULT|rror|Trace"; sleep 3
done
