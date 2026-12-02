"""Private Modal job for the local Pi Lab. Only these explicit source files upload."""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent
OPENPI_SHA = "215abfb217dbac7d5f1273282331b9b1866c0479"
LIBERO_SHA = "f78abd68ee283de9f9be3c8f7e2a9ad60246e95c"
app = modal.App("pi-libero-live", include_source=False)
cache = modal.Volume.from_name("pi-libero-model-cache", create_if_missing=True)
controls = modal.Dict.from_name("pi-libero-live-controls", create_if_missing=True)


def build_image():
    image = (
        modal.Image.from_registry("ubuntu:22.04", add_python="3.11")
        .apt_install("git", "git-lfs", "ca-certificates", "build-essential", "cmake",
                     "ffmpeg", "libosmesa6-dev", "libgl1-mesa-glx", "libegl1",
                     "libglew-dev", "libglfw3-dev", "libgles2-mesa-dev", "libglib2.0-0",
                     "libsm6", "libxrender1", "libxext6")
        .pip_install("uv==0.11.30")
        .env({"GIT_LFS_SKIP_SMUDGE": "1", "UV_LINK_MODE": "copy",
              "PYTHONUNBUFFERED": "1", "OPENPI_DATA_HOME": "/cache/openpi",
              "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.7", "OMP_NUM_THREADS": "4",
              "LIBERO_CONFIG_PATH": "/opt/libero-config"})
        .run_commands(
            "git clone https://github.com/Physical-Intelligence/openpi.git /opt/openpi",
            f"cd /opt/openpi && git checkout {OPENPI_SHA}",
            "cd /opt/openpi && git submodule update --init third_party/libero",
        )
        .workdir("/opt/openpi")
        .env({"CC": "gcc", "CXX": "g++"})
        .run_commands("uv sync --frozen --no-dev --python 3.11",
                      "uv venv --python 3.8 /opt/libero-env",
                      "uv pip sync --python /opt/libero-env/bin/python examples/libero/requirements.txt third_party/libero/requirements.txt packages/openpi-client/pyproject.toml --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match",
                      "uv pip install --python /opt/libero-env/bin/python --no-deps -e third_party/libero -e packages/openpi-client")
        .env({"PYTHONPATH": "/opt/openpi/src:/opt/openpi/packages/openpi-client/src"})
        .run_commands("mkdir -p /opt/libero-config")
        .add_local_file(ROOT / "libero-config.yaml", "/opt/libero-config/config.yaml", copy=True)
    )
    for name in ("sim_worker.py", "policy_worker.py"):
        image = image.add_local_file(ROOT / name, "/opt/pi-lab/" + name, copy=True)
    return image.add_local_file(ROOT / "pi_app.py", "/root/pi_app.py")


image = build_image() if modal.is_local() else None


@app.function(image=image, gpu=["L40S", "A10", "L4"], cpu=4, memory=32768,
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
    request_path = "/tmp/pi-request.json"
    Path(request_path).write_text(json.dumps(request))
    control_path = "/tmp/pi-control.json"
    Path(control_path).write_text(json.dumps({"mode": "idle"}))
    stop_poller = threading.Event()
    stop_requested = threading.Event()

    def poll_controls():
        while not stop_poller.wait(0.4):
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
    proc = subprocess.Popen(["/opt/openpi/.venv/bin/python", "-u", "/opt/pi-lab/policy_worker.py", request_path, control_path],
                            stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1, start_new_session=True)
    messages = queue.Queue()

    def read_output():
        for line in proc.stdout:
            if line.startswith("PI_EVENT:"):
                messages.put(json.loads(line[9:]))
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
