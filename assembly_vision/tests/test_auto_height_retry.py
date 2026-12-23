"""Exercise actual automatic-height scheduler and measurement worker without camera."""
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import copy
import threading
import numpy as np
from assemvision.config import Config, load_config
from assemvision.integration import Integration, build_height_stages
from assemvision.pipeline import Pipeline, Shared
from assemvision.types import Frame
from assemvision.core.checks import EvidenceStamp
from assemvision.ui.workflow import SixStepWorkflow

ROOT=Path(__file__).resolve().parents[1]

class Gate:
    def __init__(self): self.resets=0; self.calls=0
    def reset(self): self.resets+=1
    def update(self,*args,**kw):
        self.calls+=1
        return dict(state='ready',center=(16.,16.),hold_s=2.)

class Job:
    def __init__(self,*args,**kw): self.target=kw['target'];self.args=kw['args'];self.started=False
    def start(self): self.started=True


def fixture():
    settings=load_config(str(ROOT/'config/abcde_integration_pi_ui6_candidate.yaml')).data
    stages=build_height_stages(settings,68.025,settings['association'])
    i=Integration.__new__(Integration)
    i.stages=stages;i.generation=0;i.results={}
    i.workflow=SixStepWorkflow(dict(completion_seconds=5.5,column_check='direction'))
    i.results['column']=dict(generation=0,step=2,ok=True,direction_conforms=True)
    p=Pipeline.__new__(Pipeline);p.integration=i;p.sh=Shared();p.sh.lock=threading.RLock()
    p._e_generation=0;p._integration_depth_request=None;p.c_error=''
    p.sequence=SimpleNamespace(started=True,done=[1,2,3,4],verdict=SimpleNamespace(level='warn'))
    p._auto_height_cfg=dict(hold_seconds=2.,arm_delay_seconds=0.,green_hsv_lower=[46,40,0],green_hsv_upper=[95,255,255])
    p._auto_height_gate=Gate();p._auto_height_armed=1.;p._auto_height_busy=False;p._auto_height_retry=0
    frame=Frame(10,10.,left=np.full((32,32,3),100,np.uint8))
    frame.depth_points_mm=np.ones((32,32,3),np.float32)
    seg=SimpleNamespace(metal_mask=np.ones((32,32),np.uint8)*255,
                        brass_mask=np.zeros((32,32),np.uint8),glove_mask=np.zeros((32,32),np.uint8))
    p.segmenter=SimpleNamespace(segment=lambda *a,**k:seg)
    return p,frame,seg,stages[1]


def main():
    p,frame,seg,stage=fixture()
    column=copy.deepcopy(p.integration.results['column'])
    invalid=dict(ok=False,height_mm=None,reason='定位无效')
    wrong=dict(ok=True,height_mm=64.99,reason='ok')
    passed=dict(ok=True,height_mm=68.06,reason='ok')
    jobs=[]
    def job(*a,**kw):
        j=Job(*a,**kw);jobs.append(j);return j
    def tick():
        with patch('assemvision.pipeline.threading.Thread',side_effect=job):
            p._auto_height_tick(frame,seg,EvidenceStamp(10,10.,(32,32)),p._e_generation,4)
    class SampleReady:
        def wait(self,timeout):
            p._integration_depth_request['sample']=(frame,10.)
            return True
    outcomes=[invalid]*4+[wrong]*2+[passed]
    for attempt,outcome in enumerate(outcomes,1):
        before=len(jobs);tick()
        assert len(jobs)==before+1 and jobs[-1].started,('must retry',attempt)
        # Busy worker cannot be duplicated by another detection tick.
        tick();assert len(jobs)==before+1
        tracker=SimpleNamespace(k=1,add=lambda *a,**k:None,stable=lambda:dict(outcome))
        with patch('assemvision.core.depth.CapTracker',return_value=tracker), \
             patch('assemvision.pipeline.threading.Event',return_value=SampleReady()), \
             patch('assemvision.pipeline.load_config',return_value=Config({'auto_cap':{}})):
            jobs[-1].target(*jobs[-1].args)
        assert p.c_error=='' and not p._auto_height_busy
        assert p.integration.results['column']==column and len(p.sequence.done)==4
        result=p.integration.results['cap']
        view=p.integration.workflow.update(4,True,p.integration.results,0)
        if attempt<len(outcomes):
            assert not view['complete'] and view['completed']==5
            assert '继续自动检测' in p._auto_ui['message']
            assert p._auto_height_retry==attempt
            if outcome['ok']: assert result['ok'] and result['height_conforms'] is False
        else:
            assert result['ok'] and result['height_conforms'] is True and view['complete']
            assert p._auto_height_retry==0
    count=len(jobs);tick();assert len(jobs)==count,'pass stops automatic measurement'
    # No premature stop on a valid reading without conformance.
    p.integration.results['cap']=dict(ok=True,height_mm=68.,height_conforms=None)
    tick();assert len(jobs)==count+1
    p._auto_height_busy=False
    # Faults, quit-stage and a process not started must still suppress measurements.
    p.c_error='camera unavailable';count=len(jobs);tick();assert len(jobs)==count
    p.c_error='';p.sequence.started=False;tick();assert len(jobs)==count
    p.sequence.started=True;p.sequence.done=[1,2,3]
    with patch('assemvision.pipeline.threading.Thread',side_effect=job):
        p._auto_height_tick(frame,seg,None,0,3)
    assert len(jobs)==count
    # A reset during a pending sample cannot write evidence into the new round.
    p,frame,seg,stage=fixture()
    class ResetReady:
        def wait(self,timeout):
            p._e_generation+=1;p.integration.results.clear();return True
    with patch('assemvision.core.depth.CapTracker',return_value=SimpleNamespace(k=1)), \
         patch('assemvision.pipeline.threading.Event',return_value=ResetReady()), \
         patch('assemvision.pipeline.load_config',return_value=Config({'auto_cap':{}})):
        p._auto_height_measure(0,stage,[0,0,10,10])
    assert not p.integration.results and not p._auto_height_busy
    print('PASS: >3 invalid retries, valid NG retries, no duplicate workers, pass stops, prior steps preserved, fault/stage/reset isolation')

if __name__=='__main__':main()
