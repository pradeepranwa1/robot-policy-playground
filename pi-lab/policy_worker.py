"""OpenPI inference; genuine camera frames and model actions, no scripted motion."""
import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request


def emit(event):
    print("PI_EVENT:" + json.dumps(event), flush=True)


def call_sim(path, data=None):
    req = urllib.request.Request("http://127.0.0.1:8765" + path,
                                 data=None if data is None else json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            return json.load(response)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(exc.read().decode()) from exc


def reset_world(request):
    if request.get("suite") not in ("libero_spatial", "libero_object", "libero_goal"):
        raise ValueError("Unknown scene suite")
    if not 0 <= int(request["task_id"]) < 10 or not 0 <= int(request["initial_state"]) < 50:
        raise ValueError("Invalid scene or arrangement")
    result = call_sim("/reset", request)
    emit({"type": "scene_loaded", "phase": "ready", "world_loaded": True,
          "scene": request["scene"], "initial_state": request["initial_state"],
          "task": result["task"], "frame": result["frame"], "world_id": result["world_id"],
          "world_step": result["step"], "world_state_hash": result["state_hash"], "step": 0,
          "benchmark_success": result["success"], "message": "Scene loaded. It will stay as you leave it between instructions."})
    return result["world_id"]


def current_world(request):
    result = call_sim("/snapshot")
    if result["world_id"] != request["world_id"]:
        raise ValueError("The scene changed. Send the instruction again.")
    return result


def run_attempt(request, control_path, policy, deadline, session_id):
    import numpy as np
    from PIL import Image
    import imageio.v2 as imageio
    from openpi_client import image_tools

    if not request["run_id"].replace("-", "").isalnum():
        raise ValueError("Invalid run identifier")
    start = time.monotonic()
    prompt_log = []
    result = current_world(request)
    start_step, start_hash = result["step"], result["state_hash"]
    benchmark_ever_met = bool(result["success"])
    output = Path("/cache/runs") / request["run_id"]
    output.mkdir(parents=True, exist_ok=True)
    video = output / "replay.mp4"
    # Encode incrementally: a continuous instruction has no benchmark step limit.
    writer = imageio.get_writer(video, fps=20, codec="libx264", quality=8)
    def record(frame):
        writer.append_data(np.array(Image.open(io.BytesIO(base64.b64decode(frame)))))
    record(result["frame"])
    emit({"type": "frame", "frame": result["frame"], "step": 0, "phase": "running",
          "world_step": start_step, "world_id": result["world_id"], "world_state_hash": start_hash,
          "benchmark_success": result["success"], "task": result["task"], "run_id": request["run_id"]})
    prompt = request["prompt"].strip()
    prompt_log.append({"step": 0, "prompt": prompt})
    emit({"type": "status", "phase": "running", "message": "Following your instruction from the current position.", "prompt": prompt})
    last_mode = "run"
    reason = "time_limit"
    try:
        while time.time() < deadline - 5:
            cmd = read_control(control_path)
            mode = cmd.get("mode", "run")
            if mode in ("end_attempt", "stop_session"):
                reason = "stopped"
                break
            if mode == "pause":
                if last_mode != "pause":
                    emit({"type": "status", "phase": "paused", "message": "Paused. The world is held in place."})
                last_mode = mode
                time.sleep(0.5)
                continue
            new_prompt = str(cmd.get("prompt", "")).strip() or prompt
            if new_prompt != prompt:
                prompt = new_prompt
                prompt_log.append({"step": result["step"] - start_step, "prompt": prompt})
            if last_mode == "pause":
                emit({"type": "status", "phase": "running", "message": "Resumed from the current position.", "prompt": prompt})
            last_mode = mode
            observation = {"observation/state": np.asarray(result["state"], dtype=np.float32), "prompt": prompt}
            for name, key in (("front", "observation/image"), ("wrist", "observation/wrist_image")):
                pixels = np.frombuffer(base64.b64decode(result[name]), np.uint8).reshape(result["shape"])
                observation[key] = image_tools.convert_to_uint8(image_tools.resize_with_pad(pixels, 224, 224))
            t0 = time.monotonic()
            actions = np.asarray(policy.infer(observation)["actions"])
            infer_ms = round((time.monotonic() - t0) * 1000)
            if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
                raise ValueError("Model returned invalid actions")
            if time.time() >= deadline - 5:
                break
            latest = read_control(control_path)
            if latest.get("mode", "run") != "run" or (latest.get("prompt", "").strip() and latest["prompt"].strip() != prompt):
                continue
            previous_step = result["step"]
            result = call_sim("/step", {"actions": actions[:5].tolist()})
            benchmark_ever_met = benchmark_ever_met or bool(result["success"])
            for index, frame in enumerate(result.pop("frames")):
                record(frame)
                emit({"type": "frame", "frame": frame, "step": previous_step + index + 1 - start_step,
                      "world_step": previous_step + index + 1, "world_id": result["world_id"],
                      "phase": "running", "prompt": prompt, "inference_ms": infer_ms,
                      "elapsed": round(time.monotonic() - start, 1)})
            emit({"type": "world_state", "world_state_hash": result["state_hash"],
                  "world_step": result["step"], "benchmark_success": result["success"]})
            # LIBERO success is informational. Continue until the human or session stops us.
    finally:
        writer.close()
    report = {"run_id": request["run_id"], "session_id": session_id, "reason": reason,
              "interaction_mode": "continuous", "benchmark_success": bool(result["success"]),
              "benchmark_ever_met": benchmark_ever_met, "steps": result["step"] - start_step,
              "world_id": result["world_id"], "world_start_step": start_step, "world_end_step": result["step"],
              "start_state_hash": start_hash, "end_state_hash": result["state_hash"],
              "task": result["task"], **result["scene_config"],
              "prompt_history": prompt_log, "model": "pi05_libero", "seed": 7,
              "wall_seconds": round(time.monotonic() - start, 2), "video_fps": 20,
              "note": "Benchmark success refers only to the original scene goal. It does not score this instruction or stop motion."}
    (output / "report.json").write_text(json.dumps(report, indent=2))
    # Bound each transport event even when an instruction's recording is long.
    with video.open("rb") as recording:
        index = 0
        while chunk := recording.read(512 * 1024):
            emit({"type": "video_chunk", "run_id": request["run_id"], "index": index,
                  "data": base64.b64encode(chunk).decode()})
            index += 1
    emit({"type": "complete", **report, "video_chunks": index, "video_bytes": video.stat().st_size})
    return reason

def read_control(path):
    return json.loads(Path(path).read_text())


def serve_session(request, control_path, load_policy, attempt=run_attempt, reset=reset_world):
    """Load once, run distinct attempts, and keep the original deadline unchanged."""
    deadline = request["expires_at"]
    reason = "time_limit"
    def end_reason():
        if time.time() >= deadline - 5:
            return "time_limit"
        if read_control(control_path).get("mode") == "stop_session":
            return "stopped"
        return None

    reason = end_reason()
    if reason:
        emit({"type": "session_ended", "reason": reason})
        return
    policy = load_policy()
    processed = set()
    world_id = None
    while True:
        reason = end_reason()
        if reason:
            break
        emit({"type": "session_ready", "phase": "ready", "attempt_active": False,
              "session_ready": True, "world_loaded": world_id is not None,
              "message": "Ready for your next instruction. The world is unchanged." if world_id else "Model ready. Choose and load a scene.",
              "expires_at": deadline})
        while not end_reason():
            command = read_control(control_path)
            scene = command.get("reset")
            if scene and scene["reset_id"] not in processed:
                processed.add(scene["reset_id"])
                world_id = reset(scene)
                break
            task = command.get("attempt")
            if task and task["run_id"] not in processed:
                processed.add(task["run_id"])
                if world_id is None or task.get("world_id") != world_id:
                    raise ValueError("Load the scene before giving an instruction")
                attempt(task, control_path, policy, deadline, request["session_id"])
                break
            time.sleep(0.2)
    emit({"type": "session_ended", "reason": reason})


def main(request, control_path):
    env = dict(os.environ, MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa",
               PYTHONPATH="/opt/openpi/third_party/libero:/opt/openpi/packages/openpi-client/src")
    sim = subprocess.Popen(["/opt/libero-env/bin/python", "-u", "/opt/pi-lab/sim_worker.py"], env=env,
                           stdout=sys.stderr, stderr=sys.stderr)
    try:
        for _ in range(120):
            if sim.poll() is not None:
                raise RuntimeError("Simulator exited during startup")
            try:
                call_sim("/health")
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(0.5)
        else:
            raise TimeoutError("Simulator did not start")

        def load_policy():
            emit({"type": "status", "phase": "loading", "message": "Loading π₀.₅ once for this session."})
            from openpi.training import config as training_config
            from openpi.policies import policy_config
            from openpi.shared import download
            checkpoint = download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero", token="anon")
            emit({"type": "status", "phase": "loading", "message": "Initializing the model on the GPU."})
            return policy_config.create_trained_policy(training_config.get_config("pi05_libero"), checkpoint)

        serve_session(request, control_path, load_policy)
    finally:
        sim.terminate()
        try:
            sim.wait(timeout=5)
        except subprocess.TimeoutExpired:
            sim.kill()


if __name__ == "__main__":
    try:
        main(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
    except Exception:
        emit({"type": "error", "message": traceback.format_exc()})
        raise
