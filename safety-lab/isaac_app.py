"""Isaac Sim on a bounded Modal GPU, using NVIDIA's supplied assets."""
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parent
app = modal.App("isaac-safety-lab", include_source=False)
cache = modal.Volume.from_name("isaac-safety-cache", create_if_missing=True)
controls = modal.Dict.from_name("isaac-safety-controls", create_if_missing=True)

def build_image():
    return (modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
        .apt_install("libvulkan1", "libegl1", "libgl1", "libglib2.0-0", "libsm6",
                     "libxrender1", "libxext6", "libxt6", "libxi6", "libxrandr2",
                     "libxkbcommon0", "libglu1-mesa", "libgomp1", "ffmpeg")
        .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "OMNI_KIT_ACCEPT_EULA": "YES",
              "PRIVACY_CONSENT": "N", "PYTHONUNBUFFERED": "1", "XDG_RUNTIME_DIR": "/tmp"})
        .pip_install("isaacsim[all,extscache]==6.2.0.0", "pillow", "imageio", "imageio-ffmpeg",
                     extra_index_url="https://pypi.nvidia.com")
        .add_local_file(ROOT / "setup.json", "/opt/safety-lab/setup.json", copy=True)
        .add_local_file(ROOT / "isaac_worker.py", "/opt/safety-lab/isaac_worker.py", copy=True)
        .add_local_file(ROOT / "safety_observer.py", "/opt/safety-lab/safety_observer.py", copy=True)
         .add_local_file(ROOT / "obstacle_motion.py", "/opt/safety-lab/obstacle_motion.py", copy=True)
        .add_local_file(ROOT / "payload_control.py", "/opt/safety-lab/payload_control.py", copy=True)
        .add_local_file(ROOT / "isaac_check.py", "/opt/safety-lab/isaac_check.py", copy=True)
        .add_local_file(ROOT / "isaac_app.py", "/root/isaac_app.py"))

image = build_image() if modal.is_local() else None

@app.function(image=image, gpu="L40S", cpu=8, memory=65536, timeout=900,
              startup_timeout=180, volumes={"/root/.cache": cache}, min_containers=0,
              max_containers=1, single_use_containers=True)
def check():
    import subprocess
    result = subprocess.run(["python", "-u", "/opt/safety-lab/isaac_check.py"],
                            text=True, capture_output=True, timeout=840)
    return {"code": result.returncode, "stdout": result.stdout[-60000:],
            "stderr": result.stderr[-30000:],
            "frame": Path("/tmp/isaac-check.png").read_bytes() if Path("/tmp/isaac-check.png").exists() else None}

@app.local_entrypoint()
def main():
    import json
    result = check.remote()
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    frame = result.pop("frame")
    if frame:
        (out / "isaac-check.png").write_bytes(frame)
    (out / "isaac-check.json").write_text(json.dumps(result, indent=2))
    print(result["stdout"][-10000:])
    print(result["stderr"][-8000:])
    print("Isaac Sim exit code:", result["code"], "Rendered image:", bool(frame))
    if result["code"]:
        raise RuntimeError("Isaac Sim check failed; see results/isaac-check.json")


@app.function(image=image, gpu="L40S", cpu=8, memory=65536,
              volumes={"/root/.cache": cache}, timeout=900, startup_timeout=180,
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
    request_path = "/tmp/isaac-request.json"
    Path(request_path).write_text(json.dumps(request))
    control_path = "/tmp/isaac-control.json"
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
    proc = subprocess.Popen(["/usr/local/bin/python", "-u", "/opt/safety-lab/isaac_worker.py", request_path, control_path],
                            stdout=subprocess.PIPE, stderr=None, text=True, bufsize=1, start_new_session=True)
    messages = queue.Queue()

    def read_output():
        for line in proc.stdout:
            if line.startswith("SAFETY_EVENT:"):
                messages.put(json.loads(line[13:]))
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
