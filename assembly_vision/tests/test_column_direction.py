"""Recorded positive/negative/re-tightened samples and real workflow gating."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import threading
import cv2
import numpy as np
from assemvision.config import load_config
from assemvision.core.column_direction import ColumnDirectionDetector
from assemvision.core.checks import EvidenceStamp
from assemvision.integration import Integration, build_height_stages
from assemvision.pipeline import Pipeline, Shared
from assemvision.ui.workflow import SixStepWorkflow
from assemvision.types import Frame

ROOT=Path(__file__).resolve().parents[1]


def image(path):
    return cv2.imdecode(np.frombuffer(Path(path).read_bytes(),np.uint8),cv2.IMREAD_COLOR)


def main():
    cfg=load_config(str(ROOT/'config/column_direction.yaml')).data
    detector=ColumnDirectionDetector(cfg,ROOT/'config')
    good=image(ROOT/'config'/cfg['aligned_image'])
    bad=image(ROOT/'config'/cfg['misaligned_image'])
    recheck=image(ROOT/'tests/fixtures/column_direction/recheck.png')
    assert detector.observe(good)['direction_conforms'] is True
    assert detector.observe(bad)['direction_conforms'] is False
    assert detector.observe(recheck)['direction_conforms'] is True
    shifted=image(ROOT/'tests/fixtures/column_direction/shifted_position.png')
    assert detector.observe(shifted)['direction_conforms'] is True
    shifted_bad=cv2.warpAffine(bad,np.float32([[1,0,-30],[0,1,10]]),(640,480))
    assert detector.observe(shifted_bad).get('direction_conforms') is not True
    for value in (-10,10):
        changed=np.clip(recheck.astype(np.int16)+value,0,255).astype(np.uint8)
        assert detector.observe(changed)['direction_conforms'] is True
    assert not detector.observe(np.zeros_like(good))['ok']
    hand=good.copy();cv2.rectangle(hand,(327,227),(350,255),(210,100,20),-1)
    assert not detector.observe(hand)['ok']
    no_marker=good.copy();cv2.rectangle(no_marker,(311,233),(337,245),(105,140,165),-1)
    assert not detector.observe(no_marker)['ok']
    away=cv2.warpAffine(good,np.float32([[1,0,40],[0,1,0]]),(640,480))
    assert not detector.observe(away)['ok']
    # Rotate only the raised center, preserving the paper: an opposite column
    # cannot be rescued by a black rectangle that is still clearly visible.
    opposite=good.copy();opposite[230:253,331:354]=cv2.rotate(
        good[230:253,331:354],cv2.ROTATE_180)
    assert detector.observe(opposite).get('direction_conforms') is not True

    settings=load_config(str(ROOT/'config/abcde_integration_pi_ui6_candidate.yaml')).data
    stages=build_height_stages(settings,68.025,settings['association'])
    assert stages[0]['mode']=='direction' and stages[0]['baseline_mm'] is None
    if (ROOT.parent/'ai_测试工具').exists():
        actual=Integration(str(ROOT/'config/abcde_integration_pi_ui6_candidate.yaml'),
                           load_config(str(ROOT/'config/camera.yaml')))
        assert actual.workflow.direction and actual.stages[0]['mode']=='direction'
    integration=Integration.__new__(Integration)
    integration.path=ROOT/'config/abcde_integration_pi_ui6_candidate.yaml'
    integration.stages=stages;integration.results={};integration.generation=0
    integration.workflow=SixStepWorkflow(dict(completion_seconds=5.5,column_check='direction'))
    pipe=Pipeline.__new__(Pipeline);pipe.integration=integration
    pipe.sh=Shared();pipe.sh.lock=threading.RLock();pipe._e_generation=0;pipe.c_error=''
    pipe.sequence=SimpleNamespace(started=True,done=[1,2],verdict=SimpleNamespace(level='warn'))
    pipe._d_snapshot=(None,SimpleNamespace(valid=True),None,None,None)
    def tick(index,t,raw):
        frame=Frame(index,t,left=raw);stamp=EvidenceStamp(index,t,raw.shape[:2])
        with patch('assemvision.pipeline.time.monotonic',return_value=t):
            pipe._auto_direction_tick(frame,stamp,pipe._e_generation,len(pipe.sequence.done))
    for i in range(4):tick(i,10+i*.2,recheck)
    assert integration.results['column']['direction_conforms'] is False
    tick(4,10.8,bad) # a wrong observation clears the accumulated hold
    assert not integration.results['column']['direction_conforms']
    for i in range(5,10):tick(i,11.+(i-5)*.2,recheck)
    assert not integration.results['column']['direction_conforms']
    tick(10,12.,recheck)
    assert integration.results['column']['direction_conforms'] is True
    view=integration.workflow.update(2,True,integration.results,0)
    assert view['completed']==3 and view['labels'][2]=='方向/紧固检测'
    assert 'length_mm' not in integration.results['column']
    integration.workflow.update(1,True,integration.results,0)
    assert 'column' not in integration.results
    # A new generation must not inherit either the reference vote or success.
    pipe._e_generation=1;integration.generation=1
    tick(11,20.,recheck)
    assert not integration.results['column']['direction_conforms']
    assert integration.workflow.update(4,True,integration.results,1)['completed']==2
    pipe._d_snapshot=(None,SimpleNamespace(valid=False),None,None,None)
    for i in range(12,20):tick(i,20.+(i-11)*.3,recheck)
    assert not integration.results['column']['direction_conforms']
    print('column direction: recorded aligned/misaligned/re-tightened, unknown, '
          'occlusion, opposite direction, uninterrupted hold and reset PASS')


if __name__=='__main__':main()
