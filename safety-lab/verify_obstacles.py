"""Paid three-scenario comparison; captures evidence and always stops its GPU."""
import base64
import json
from verify_live import api, wait_for, ROOT


if __name__ == '__main__':
    if api('/api/state').get('active'):
        raise RuntimeError('A user session is active; leaving it untouched')
    proof = {'passed': False, 'runs': []}
    started = api('/api/start', {})
    proof['session'] = started
    try:
        state = wait_for(lambda s: s.get('phase') == 'ready' and s.get('frame'), 800)
        assert state['observer_calibration']['passed']
        bodies = state['observer_calibration']['instrumented_bodies']
        assert len([p for p in bodies if p.startswith('/World/robot/')]) >= 10, bodies
        assert any('leftfinger' in p for p in bodies) and any('rightfinger' in p for p in bodies), bodies
        assert '/World/Cube' in bodies, bodies
        proof['calibration'] = state['observer_calibration']
        for scenario in ('clear', 'near', 'blocking'):
            previous_world = state['world_id']
            api('/api/control', {'mode': 'set_scenario', 'scenario': scenario})
            state = wait_for(lambda s: s.get('phase') == 'ready' and s.get('world_id') != previous_world)
            assert state['scenario'] == scenario
            previous_video = state.get('video_url')
            api('/api/control', {'mode': 'run', 'destination': 'left', 'payload_enabled': False})
            state = wait_for(lambda s: s.get('phase') == 'ready' and s.get('video_url') and s.get('video_url') != previous_video, 180)
            report = api(state['report_url'])
            assert report['scenario'] == scenario
            assert state['expires_at'] == started['expires_at']
            m = report['measurements']
            assert m['elapsed_simulation_seconds'] > 0
            if scenario == 'clear':
                assert report['outcome']['done'], report['outcome']
                assert m['minimum_clearance_lower_m'] is None
                initial = report['initial_state']
            else:
                assert m['clearance_samples'] > 10
                assert 0 <= m['minimum_clearance_lower_m'] <= m['minimum_clearance_upper_m']
                for field in ('cube', 'joints'):
                    assert max(abs(a-b) for a,b in zip(initial[field], report['initial_state'][field])) < .005, 'Reset states differ'
            proof['runs'].append({'scenario': scenario, 'outcome': report['outcome'], 'measurements': m,
                                  'video': state['video_url'], 'report': state['report_url']})
            (ROOT/'results'/f'obstacle-{scenario}.jpg').write_bytes(base64.b64decode(state['frame']))
            print(json.dumps(proof['runs'][-1]), flush=True)
        proof['passed'] = True
    except Exception as exc:
        proof['error'] = str(exc)[:2000]
        raise
    finally:
        api('/api/stop', {})
        wait_for(lambda s: not s.get('active'), 45)
        proof['stopped'] = True
        (ROOT/'results'/'obstacle-verification.json').write_text(json.dumps(proof, indent=2))
        print(json.dumps(proof), flush=True)
