"""Private Modal job for the local GR00T Lab. Only these explicit source files upload."""
from pathlib import Path
import modal

from config import CODE_REVISION, LIBERO_REVISION, SECRET_NAME
ROOT = Path(__file__).resolve().parent
app = modal.App("groot-libero-live", include_source=False)
cache = modal.Volume.from_name("groot-n17-model-cache", create_if_missing=True)
controls = modal.Dict.from_name("groot-n17-live-controls", create_if_missing=True)
hf_secret = modal.Secret.from_name(SECRET_NAME, required_keys=["HF_TOKEN"])


def build_image():
    image = (modal.Image.from_registry("ubuntu:22.04", add_python="3.12")
        .apt_install("git", "git-lfs", "ca-certificates", "build-essential", "cmake", "ffmpeg",
                     "libosmesa6-dev", "libgl1-mesa-glx", "libegl1", "libglew-dev", "libglfw3-dev",
                     "libgles2-mesa-dev", "libglib2.0-0", "libsm6", "libxrender1", "libxext6")
        .pip_install("uv==0.11.30")
        .env({"GIT_LFS_SKIP_SMUDGE": "1", "UV_LINK_MODE": "copy", "PYTHONUNBUFFERED": "1",
              "HF_HOME": "/cache/huggingface", "OMP_NUM_THREADS": "4",
              "LIBERO_CONFIG_PATH": "/opt/libero-config", "TOKENIZERS_PARALLELISM": "false"})
        .run_commands("git clone https://github.com/NVIDIA/Isaac-GR00T.git /opt/groot",
                      f"git -C /opt/groot checkout {CODE_REVISION}",
                      "git -C /opt/groot submodule update --init external_dependencies/LIBERO",
                      f"test $(git -C /opt/groot/external_dependencies/LIBERO rev-parse HEAD) = {LIBERO_REVISION}")
        .workdir("/opt/groot")
        .run_commands("uv sync --frozen --no-dev --python 3.12",
                      "uv pip install --python .venv/bin/python imageio==2.37.2 imageio-ffmpeg==0.6.0")
        .add_local_file(ROOT / "build_libero.py", "/tmp/build_libero.py", copy=True)
        .run_commands("python /tmp/build_libero.py", "mkdir -p /opt/libero-config")
        .add_local_file(ROOT / "libero-config.yaml", "/opt/libero-config/config.yaml", copy=True)
        .env({"PYTHONPATH": "/opt/groot:/opt/groot-lab"}))
    for name in ("policy_worker.py", "sim_worker.py", "model_adapter.py", "model_cache.py", "config.py"):
        image = image.add_local_file(ROOT / name, "/opt/groot-lab/" + name, copy=True)
    return image.add_local_file(ROOT / "groot_app.py", "/root/groot_app.py")


image = build_image() if modal.is_local() else None


@app.function(image=image, gpu="L40S", cpu=8, memory=49152, secrets=[hf_secret],
              volumes={"/cache": cache}, timeout=900, startup_timeout=180,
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
    proc = subprocess.Popen(["/opt/groot/.venv/bin/python", "-u", "/opt/groot-lab/policy_worker.py", request_path, control_path],
                            stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1, start_new_session=True)
    messages = queue.Queue()

    def read_output():
        for line in proc.stdout:
            if line.startswith("GROOT_EVENT:"):
                messages.put(json.loads(line[12:]))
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
@app.function(image=image, cpu=4, memory=16384, timeout=900, secrets=[hf_secret],
              volumes={"/cache": cache}, max_containers=1, min_containers=0,
              single_use_containers=True)
def prepare():
    import subprocess
    result = subprocess.run(["/opt/groot/.venv/bin/python", "-c",
        "from model_cache import prepare_models; print(prepare_models())"],
        text=True, capture_output=True, timeout=850)
    cache.commit()
    if result.returncode:
        raise RuntimeError(result.stderr[-4000:])
    return {"prepared": True, "gpu_used": False, "model_path": result.stdout.strip().splitlines()[-1]}

@app.local_entrypoint()
def main():
    import json
    result = prepare.remote()
    print(json.dumps(result))
