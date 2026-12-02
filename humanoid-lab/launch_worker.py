"""Keep model and simulator in their upstream Python environments on one GPU."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

ROOT = '/opt/factory'
MODEL_PYTHON = ROOT + '/submodules/Isaac-GR00T/.venv/bin/python'

def emit(event):
    print('HUMANOID_EVENT:' + json.dumps(event), flush=True)

def main(request_path, controls_path):
    request = json.loads(Path(request_path).read_text())
    emit({'type': 'status', 'phase': 'loading', 'message': 'Loading GR00T N1.7 for the G1 humanoid.'})
    model = subprocess.check_output([MODEL_PYTHON, '-c', 'from model_cache import prepare_models; print(prepare_models())'], text=True).strip().splitlines()[-1]
    proc = subprocess.Popen([MODEL_PYTHON, ROOT + '/submodules/Isaac-GR00T/gr00t/eval/run_gr00t_server.py',
                             '--model-path', model, '--embodiment-tag', 'NEW_EMBODIMENT', '--device', 'cuda',
                             '--host', '127.0.0.1', '--port', '5555'], stdout=sys.stderr, stderr=sys.stderr)
    try:
        while time.time() < request['expires_at'] - 10:
            if proc.poll() is not None:
                raise RuntimeError('GR00T server exited during model loading')
            try:
                with socket.create_connection(('127.0.0.1', 5555), timeout=1):
                    break
            except OSError:
                time.sleep(.5)
        else:
            raise TimeoutError('Session expired while loading GR00T')
        emit({'type': 'status', 'phase': 'loading', 'message': 'Model loaded. Opening the G1 factory and balance controller.'})
        sim = subprocess.run([ROOT + '/.venv/bin/python', '-u', '/opt/humanoid-lab/humanoid_worker.py',
                              request_path, controls_path], cwd=ROOT)
        if sim.returncode:
            raise RuntimeError(f'Humanoid simulator exited with code {sim.returncode}')
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

if __name__ == '__main__':
    main(*sys.argv[1:])
