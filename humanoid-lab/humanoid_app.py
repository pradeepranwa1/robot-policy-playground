"""Private Modal job for the local GR00T Lab. Only these explicit source files upload."""
from pathlib import Path
import modal

from config import CODE_REVISION, FACTORY_REVISION, ARENA_REVISION, SECRET_NAME
ROOT = Path(__file__).resolve().parent
app = modal.App("g1-humanoid-live", include_source=False)
cache = modal.Volume.from_name("g1-factory-model-cache", create_if_missing=True)
render_cache = modal.Volume.from_name("g1-factory-render-cache", create_if_missing=True)
controls = modal.Dict.from_name("g1-humanoid-live-controls", create_if_missing=True)
hf_secret = modal.Secret.from_name(SECRET_NAME, required_keys=["HF_TOKEN"])


def build_image():
    image = (modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
        .apt_install("git", "git-lfs", "ca-certificates", "build-essential", "cmake", "ffmpeg",
                     "libvulkan1", "libegl1", "libgl1", "libglib2.0-0", "libsm6", "libxrender1",
                     "libxext6", "libxt6", "libxi6", "libxrandr2", "libxkbcommon0", "libglu1-mesa", "libgomp1")
        .pip_install("uv==0.11.30")
        .env({"GIT_LFS_SKIP_SMUDGE": "1", "UV_LINK_MODE": "copy", "PYTHONUNBUFFERED": "1",
              "HF_HOME": "/cache/huggingface", "OMP_NUM_THREADS": "4", "TOKENIZERS_PARALLELISM": "false",
              "NVIDIA_DRIVER_CAPABILITIES": "all", "OMNI_KIT_ACCEPT_EULA": "YES", "PRIVACY_CONSENT": "N",
              "XDG_RUNTIME_DIR": "/tmp", "G1_FACTORY_ROOT": "/cache/factory",
              "ISAACLAB_ARENA_FORCE_EXIT_ON_COMPLETE": "1"})
        .run_commands("git clone https://github.com/NVlabs/G1-Factory.git /opt/factory",
                      f"git -C /opt/factory checkout {FACTORY_REVISION}",
                      "git -C /opt/factory submodule update --init --depth 1 submodules/IsaacLab-Arena submodules/Isaac-GR00T",
                      "git -C /opt/factory/submodules/IsaacLab-Arena -c url.https://github.com/.insteadOf=git@github.com: submodule update --init --depth 1 submodules/IsaacLab",
                      f"test $(git -C /opt/factory/submodules/IsaacLab-Arena rev-parse HEAD) = {ARENA_REVISION}",
                      f"test $(git -C /opt/factory/submodules/Isaac-GR00T rev-parse HEAD) = {CODE_REVISION}")
        .workdir("/opt/factory")
        .run_commands("uv sync --python 3.12",
                      "uv sync --project submodules/Isaac-GR00T --frozen --no-dev --python 3.12",
                      "uv pip install --python .venv/bin/python imageio==2.37.2 imageio-ffmpeg==0.6.0",
                      "uv pip install --python submodules/Isaac-GR00T/.venv/bin/python imageio==2.37.2 imageio-ffmpeg==0.6.0")
        .env({"PYTHONPATH": "/opt/humanoid-lab"})
        # The Factory project's uv override must not leak NumPy 2 into GR00T's locked runtime.
        .run_commands("uv --no-config pip install --python /opt/factory/submodules/Isaac-GR00T/.venv/bin/python --no-deps numpy==1.26.4"))
    for name in ("model_cache.py", "config.py"):
        image = image.add_local_file(ROOT / name, "/opt/humanoid-lab/" + name, copy=True)
    for name in ("humanoid_worker.py", "launch_worker.py"):
        if (ROOT / name).exists():
            image = image.add_local_file(ROOT / name, "/opt/humanoid-lab/" + name)
    return image.add_local_file(ROOT / "humanoid_app.py", "/root/humanoid_app.py")


image = build_image() if modal.is_local() else None


@app.function(image=image, gpu="L40S", cpu=8, memory=65536, secrets=[hf_secret],
              volumes={"/cache": cache, "/root/.cache/ov": render_cache}, timeout=900, startup_timeout=180,
              max_containers=1, min_containers=0, single_use_containers=True)
def session(request: dict):
    """Stream events from a bounded GPU job; no public cloud endpoint."""
    import json
    import os
    import queue
    import subprocess
    import threading
    import time

    session_id = request["session_id"]
    if not isinstance(session_id, str) or not session_id.replace("-", "").isalnum():
        raise ValueError("Invalid session identifier")
    request["expires_at"] = min(float(request["expires_at"]), time.time() + 900)
    if request["expires_at"] <= time.time():
        yield {"type": "session_ended", "reason": "time_limit"}
        return
    request_path = "/tmp/groot-request.json"
    Path(request_path).write_text(json.dumps(request))
    control_path = "/tmp/groot-control.json"
    Path(control_path).write_text(json.dumps({"mode": "idle"}))
    stop_poller = threading.Event()
    stop_requested = threading.Event()

    def poll_controls():
        while not stop_poller.wait(0.2):
            try:
                cmd = controls.get(session_id)
                if cmd:
                    Path(control_path + ".tmp").write_text(json.dumps(cmd))
                    os.replace(control_path + ".tmp", control_path)
                    if cmd.get("mode") == "stop_session":
                        stop_requested.set()
            except Exception as exc:
                print("Control update:", type(exc).__name__, flush=True)

    threading.Thread(target=poll_controls, daemon=True).start()
    proc = subprocess.Popen(["/opt/factory/.venv/bin/python", "-u", "/opt/humanoid-lab/launch_worker.py", request_path, control_path],
                            stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1, start_new_session=True)
    messages = queue.Queue()

    def read_output():
        for line in proc.stdout:
            if line.startswith("HUMANOID_EVENT:"):
                messages.put(json.loads(line[15:]))
            else:
                print(line.rstrip(), flush=True)
        messages.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    shutdown_at = None
    ended = False
    try:
        yield {"type": "status", "phase": "starting", "message": "GPU connected. Starting the session."}
        while time.time() < request["expires_at"]:
            if stop_requested.is_set():
                shutdown_at = shutdown_at or time.monotonic() + 10
                if time.monotonic() >= shutdown_at:
                    break
            try:
                event = messages.get(timeout=2)
            except queue.Empty:
                yield {"type": "heartbeat"}
                continue
            if event is None:
                code = proc.wait(timeout=5)
                if code:
                    raise RuntimeError(f"Simulation process exited with code {code}. See the Modal logs.")
                break
            ended = ended or event.get("type") == "session_ended"
            yield event
        else:
            shutdown_at = None
        if not ended:
            yield {"type": "session_ended", "reason": "stopped" if shutdown_at else "time_limit"}
    finally:
        import signal
        stop_poller.set()
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
        cache.commit()



# Warm the image and download model assets without renting a GPU. The actual
# interactive session retains its separate, absolute 15-minute limit.
@app.function(image=image, cpu=4, memory=16384, timeout=1800, secrets=[hf_secret],
              volumes={"/cache": cache}, max_containers=1, min_containers=0,
              single_use_containers=True)
def prepare():
    import subprocess
    result = subprocess.run(["/opt/factory/submodules/Isaac-GR00T/.venv/bin/python", "-c",
        "from model_cache import prepare_models; print(prepare_models())"],
        text=True, capture_output=True, timeout=1750)
    cache.commit()
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])
    for python, code in (
        ("/opt/factory/submodules/Isaac-GR00T/.venv/bin/python", "import numpy; assert numpy.__version__ == '1.26.4'; from gr00t.policy.gr00t_policy import Gr00tPolicy; print('GR00T import passed')"),
        ("/opt/factory/.venv/bin/python", "from isaaclab.app import AppLauncher; print('Isaac Lab launcher import passed')"),
    ):
        check = subprocess.run([python, "-c", code], text=True, capture_output=True, timeout=120)
        if check.returncode:
            raise RuntimeError(check.stderr[-5000:])
    versions = subprocess.check_output(["/opt/factory/.venv/bin/python", "-c",
        "import json; from importlib.metadata import version; print(json.dumps({p:version(p) for p in ['isaacsim','isaaclab','isaaclab-arena','torch','numpy']}))"], text=True)
    import json
    return {"prepared": True, "gpu_used": False, "versions": json.loads(versions),
            "isaac_lab_release": Path("/opt/factory/submodules/IsaacLab-Arena/submodules/IsaacLab/VERSION").read_text().strip(),
            "model_path": result.stdout.strip().splitlines()[-1]}

@app.local_entrypoint()
def main():
    import json
    result = prepare.remote()
    print(json.dumps(result))
