"""Verify continuous interaction on the real model. Allocates one bounded GPU session."""
import json
from pathlib import Path
import time
import urllib.request

BASE = 'http://127.0.0.1:8768'
def get():
    return json.load(urllib.request.urlopen(BASE+'/api/state',timeout=15))
def post(path,data=None):
    req=urllib.request.Request(BASE+path,data=json.dumps(data or {}).encode(),headers={'Content-Type':'application/json'})
    return json.load(urllib.request.urlopen(req,timeout=60))
def wait_for(predicate,seconds=300):
    deadline=time.monotonic()+seconds
    previous=None
    while time.monotonic()<deadline:
        s=get()
        summary=(s['phase'],s.get('step'),s.get('benchmark_success'))
        if summary!=previous:
            print(summary,flush=True);previous=summary
        if s['phase']=='error':raise RuntimeError(s['message'])
        if predicate(s):return s
        time.sleep(0.5)
    raise TimeoutError('Timed out waiting for session state')
def finish(run):
    post('/api/control',{'mode':'end_attempt'})
    s=wait_for(lambda s:s.get('session_ready') and not s.get('attempt_active'),90)
    report=json.loads((Path('results')/run['run_id']/'report.json').read_text())
    assert report['reason']=='stopped' and report['interaction_mode']=='continuous'
    assert s['expires_at']==proof['expires_at'] and s['app_id']==proof['app_id']
    proof['instructions'].append(report)
    return report

proof={'started_at':time.time(),'instructions':[]}
try:
    started=post('/api/session/start');proof.update(started)
    s=wait_for(lambda s:s.get('session_ready'))
    proof['app_id']=s['app_id']
    assert not s.get('world_loaded')
    loaded=post('/api/scene/reset',{'scene':'bowl','initial_state':0})
    s=wait_for(lambda s:s.get('session_ready') and s.get('world_loaded'))
    original_hash=s['world_state_hash'];world_id=s['world_id']
    assert s['world_step']==0
    run=post('/api/run',{'prompt':'pick up the black bowl from table center and place it on the plate'})
    s=wait_for(lambda s:s.get('benchmark_success') or s.get('step',0)>350,180)
    assert s.get('benchmark_success'),'Model did not reach the test scene goal'
    goal_step=s['world_step'];proof['goal_first_observed_step']=goal_step
    s=wait_for(lambda s:s.get('world_step',0)>=goal_step+10,60)
    assert s['attempt_active'] and s['world_id']==world_id
    proof['continued_past_goal']=True
    post('/api/control',{'mode':'pause'})
    s=wait_for(lambda s:s['phase']=='paused',60)
    paused_hash=s['world_state_hash'];paused_step=s['world_step']
    time.sleep(1)
    s=get();assert s['world_state_hash']==paused_hash and s['world_step']==paused_step
    proof['pause_preserved_world']=True
    first=finish(run)
    run=post('/api/run',{'prompt':'pick up the black bowl from the plate and place it at the center of the table'})
    s=wait_for(lambda s:s.get('step',0)>=15,90)
    second=finish(run)
    assert second['world_id']==first['world_id']==world_id
    assert second['start_state_hash']==first['end_state_hash']
    assert second['world_start_step']==first['world_end_step']
    proof['exact_world_continuity']=True
    reset=post('/api/scene/reset',{'scene':'bowl','initial_state':0})
    s=wait_for(lambda s:s.get('session_ready') and s.get('world_id')==reset['reset_id'],90)
    assert s['world_id']!=world_id and s['world_step']==0
    proof['explicit_reset_verified']=True
    proof['reset_matches_initial_state']=s['world_state_hash']==original_hash
    post('/api/session/stop');wait_for(lambda s:not s['active'],60)
    proof['manual_stop_verified']=True
    proof['ended_at']=time.time()
finally:
    s=get()
    if s['active'] and s.get('session_id')==proof.get('session_id'):post('/api/session/stop')
    Path('results/continuous-verification.json').write_text(json.dumps(proof,indent=2))
