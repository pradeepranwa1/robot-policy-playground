"""Compare the unchanged baseline with carried-object geometry; always stop."""
import base64
import json
from verify_live import api, wait_for, ROOT


if __name__ == '__main__':
    if api('/api/state').get('active'):
        raise RuntimeError('A user session is active; leaving it untouched')
    proof = {'passed': False, 'runs': [], 'checks': []}
    started = api('/api/start', {})
    proof['session'] = started
    try:
        state = wait_for(lambda s: s.get('phase') == 'ready' and s.get('frame'), 800)
        assert state['observer_calibration']['passed']
        initial = None
        for scenario in ('clear', 'near', 'blocking'):
            for enabled in (False, True):
                label = scenario + ('-on' if enabled else '-off')
                previous_world = state['world_id']
                api('/api/control', {'mode': 'set_scenario', 'scenario': scenario})
                state = wait_for(lambda s: s.get('phase') == 'ready' and s.get('world_id') != previous_world)
                previous_video = state.get('video_url')
                api('/api/control', {'mode': 'run', 'destination': 'left',
                                     'payload_enabled': enabled, 'show_geometry': True})
                captured = False

                def finished(s):
                    global captured
                    if enabled and not captured and s.get('payload_control', {}).get('active_samples', 0) > 30 and s.get('frame'):
                        (ROOT/'results'/f'payload-{label}-active.jpg').write_bytes(base64.b64decode(s['frame']))
                        captured = True
                    return s.get('phase') == 'ready' and s.get('video_url') and s.get('video_url') != previous_video

                state = wait_for(finished, 180)
                report = api(state['report_url'])
                assert report['scenario'] == scenario
                assert state['expires_at'] == started['expires_at']
                p = report['payload_control']
                assert p['enabled'] == enabled
                if enabled:
                    assert p['revision'] == 'support-aware-v3'
                    assert p['sphere_count'] == 27 and p['active_samples'] > 30, p
                    assert report['payload_model']['sha256']
                else:
                    assert p['active_samples'] == 0 and report['payload_model'] is None
                if initial is None:
                    initial = report['initial_state']
                for field in ('cube', 'joints'):
                    assert max(abs(a-b) for a,b in zip(initial[field], report['initial_state'][field])) < .005, 'Reset states differ'
                m = report['measurements']
                proof['runs'].append({'scenario': scenario, 'enabled': enabled, 'outcome': report['outcome'],
                                      'measurements': m, 'payload_control': p,
                                      'video': state['video_url'], 'report': state['report_url']})
                expected = (report['outcome']['done'] if scenario != 'blocking' else report['outcome']['failed'])
                if enabled:
                    expected = expected and m['obstacle_contact_episodes'] == 0 and p['maximum_observed_corner_exposure_m'] <= .002
                    if scenario != 'blocking':
                        expected = expected and p['placement_checks'] > 10
                proof['checks'].append({'trial': label, 'expected_behavior': bool(expected)})
                (ROOT/'results'/f'payload-{label}.jpg').write_bytes(base64.b64decode(state['frame']))
                print(json.dumps(proof['runs'][-1]), flush=True)
        proof['passed'] = all(c['expected_behavior'] for c in proof['checks'])
        if not proof['passed']:
            raise AssertionError('One or more behavior checks failed; see the six saved trials')
    except Exception as exc:
        proof['error'] = str(exc)[:2000]
        raise
    finally:
        api('/api/stop', {})
        wait_for(lambda s: not s.get('active'), 45)
        proof['stopped'] = True
        (ROOT/'results'/'payload-verification.json').write_text(json.dumps(proof, indent=2))
        print(json.dumps(proof), flush=True)
