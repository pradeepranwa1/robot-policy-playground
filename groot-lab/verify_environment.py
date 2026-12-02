"""CPU-only install/render check. This does NOT claim GR00T inference works."""
import json
from pathlib import Path
import modal
from groot_app import image

app = modal.App("groot-n17-environment-check", include_source=False)
check_image = image.add_local_file(__file__, "/root/verify_environment.py") if modal.is_local() else None


@app.function(image=check_image, cpu=4, memory=16384, timeout=240, startup_timeout=60,
              max_containers=1, min_containers=0, single_use_containers=True)
def check():
    import os
    import subprocess
    import time
    import urllib.request
    import urllib.error
    policy_import = subprocess.run(["/opt/groot/.venv/bin/python", "-c",
        "import gr00t; from gr00t.policy.gr00t_policy import Gr00tPolicy; import torch; print(torch.__version__)"],
        text=True, capture_output=True, timeout=90)
    if policy_import.returncode:
        raise RuntimeError(policy_import.stderr[-6000:])
    env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa",
               PYTHONPATH="/opt/groot/external_dependencies/LIBERO")
    proc = subprocess.Popen(["/opt/libero-env/bin/python", "-u", "/opt/groot-lab/sim_worker.py"], env=env)
    try:
        for _ in range(90):
            if proc.poll() is not None:
                raise RuntimeError("Simulator failed to start")
            try:
                urllib.request.urlopen("http://127.0.0.1:8765/health", timeout=2).close()
                break
            except urllib.error.URLError:
                time.sleep(.5)
        body = {"reset_id": "environment-check", "scene": "bowl", "suite": "libero_spatial",
                "task_id": 2, "initial_state": 0}
        req = urllib.request.Request("http://127.0.0.1:8765/reset", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                snapshot = json.load(response)
        except urllib.error.HTTPError as exc:
            raise RuntimeError(exc.read().decode()) from None
        return {"passed": True, "gpu_used": False, "model_inference_tested": False,
                "torch": policy_import.stdout.strip(), "task": snapshot["task"],
                "shape": snapshot["shape"], "frame": snapshot["frame"], "state": snapshot["state"]}
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.local_entrypoint()
def main():
    import base64
    result = check.remote()
    root = Path(__file__).resolve().parent / "results"
    root.mkdir(exist_ok=True)
    (root / "environment-check.jpg").write_bytes(base64.b64decode(result.pop("frame")))
    (root / "environment-check.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result))
