"""Finish manual-control validation, retaining the four verified comparisons."""
import base64
import json
import math
import time
from verify_live import api, wait_for, ROOT

if __name__ == '__main__':
    if api('/api/state').get('active'):
        raise RuntimeError('A user session is active; leaving it untouched')
    previous = json.loads((ROOT/'results/motion-automatic-verification.json').read_text())
    assert previous['stopped'] and len(previous['runs']) == 4
    initial = None
    for run in previous['runs']:
        report = json.loads((ROOT/run['report'].lstrip('/')).read_text())
        initial = initial or report['initial_state']
        if run['label'] != 'clear':
            assert report['obstacle_motion']['revision'] == 'kinematic-v4'
            for field in ('target_xyz_m', 'scene_position_xyz_m', 'planner_position_xyz_m'):
                assert max(math.dist(v['position_xyz_m'], v[field]) for v in report['obstacle_trajectory']) < .002
            assert all(v['planner_updates_this_step'] >= 1 for v in report['obstacle_trajectory'])
    auto = [r['obstacle_motion'] for r in previous['runs'] if r['label'].startswith('automatic')]
    assert len(auto) == 2 and abs(auto[0]['trigger_seconds'] - auto[1]['trigger_seconds']) < .05
    proof = {'passed':False, 'runs':previous['runs'], 'sessions':[previous['session']],
             'automatic_evidence':'results/motion-automatic-verification.json', 'repeatable_trigger':True}
    started = api('/api/start', {})
    proof['sessions'].append(started)
    try:
        state = wait_for(lambda s:s.get('phase') == 'ready' and s.get('frame'), 800)
        old_world = state['world_id']
        api('/api/control', {'mode':'set_scenario','scenario':'moving'})
        wait_for(lambda s:s.get('phase') == 'ready' and s.get('world_id') != old_world)
        api('/api/control', {'mode':'run','destination':'left','payload_enabled':True,
                             'motion_mode':'manual','manual_wait':True,'trigger_phase':'LIFT'})
        waiting = wait_for(lambda s:s.get('phase') == 'paused' and s.get('obstacle_motion',{}).get('status') == 'waiting', 180)
        time.sleep(.5)
        waiting = api('/api/state')
        time.sleep(1)
        still = api('/api/state')
        assert waiting['world_steps'] == still['world_steps']
        assert waiting['task_status']['phase'] == 'LIFT'
        proof['manual_wait_preserves_world'] = True
        api('/api/control', {'mode':'move_obstacle'})
        wait_for(lambda s:s.get('phase') == 'running' and s.get('obstacle_motion',{}).get('progress',0) > .01)
        api('/api/control', {'mode':'pause'})
        wait_for(lambda s:s.get('phase') == 'paused')
        time.sleep(.5)
        paused = api('/api/state')
        assert 0 < paused['obstacle_motion']['progress'] < 1, 'Pause did not catch the moving obstacle'
        time.sleep(1)
        still = api('/api/state')
        assert paused['world_steps'] == still['world_steps']
        assert paused['obstacle_motion'] == still['obstacle_motion']
        proof['pause_freezes_obstacle'] = True
        proof['paused_progress'] = paused['obstacle_motion']['progress']
        proof['paused_camera_age_seconds'] = time.time() - still['frame_emitted_at']
        api('/api/control', {'mode':'resume'})
        state = wait_for(lambda s:s.get('phase') == 'ready' and s.get('report_url'),180)
        report = api(state['report_url'])
        motion = report['obstacle_motion']
        assert motion['revision'] == 'kinematic-v4' and motion['trigger_source'] == 'manual'
        assert motion['actual_trigger_phase'] == 'LIFT' and motion['progress'] == 1
        for field in ('cube','joints'):
            assert max(abs(a-b) for a,b in zip(initial[field],report['initial_state'][field])) < .005
        samples = report['obstacle_trajectory']
        checks = {}
        for label,field in (('target','target_xyz_m'),('scene','scene_position_xyz_m'),('planner','planner_position_xyz_m')):
            checks[f'max_{label}_error_m'] = max(math.dist(v['position_xyz_m'],v[field]) for v in samples)
            assert checks[f'max_{label}_error_m'] < .002
        assert all(v['planner_updates_this_step'] >= 1 for v in samples)
        speed = max(math.dist(v['velocity_xyz_m_s'],[0,0,0]) for v in samples)
        assert .10 < speed < .125
        assert report['measurements']['maximum_sample_gap_seconds'] < .018
        assert state['expires_at'] == started['expires_at']
        assert report['outcome']['done'] or report['outcome']['failed']
        proof['runs'].append({'label':'manual','outcome':report['outcome'],'measurements':report['measurements'],
                              'obstacle_motion':motion,'video':state['video_url'],'report':state['report_url'], **checks})
        (ROOT/'results/motion-manual.jpg').write_bytes(base64.b64decode(state['frame']))
        proof.update(passed=True, same_initial_robot_state=True, unchanged_deadlines=True)
    except Exception as exc:
        proof['error'] = str(exc) or type(exc).__name__
        raise
    finally:
        api('/api/stop', {})
        wait_for(lambda s:not s.get('active'),45)
        proof['stopped'] = True
        (ROOT/'results/motion-verification.json').write_text(json.dumps(proof,indent=2))
        print(json.dumps(proof),flush=True)
