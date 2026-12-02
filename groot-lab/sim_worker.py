"""LIBERO in a separate Python 3.12 environment; local-only HTTP to the policy."""
import base64
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import math
import os
from pathlib import Path
import traceback

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", "osmesa")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
from PIL import Image
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

env = None
obs = None
task = None
steps = 0
success = False
world_id = None
scene_config = None


def snapshot():
    if env is None:
        raise ValueError("Load a scene first")
    # Preserve the official GR00T LIBERO evaluation's image orientation and state format.
    front = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
    quat = obs["robot0_eef_quat"].copy()
    quat[3] = np.clip(quat[3], -1, 1)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    rotation = np.zeros(3) if math.isclose(den, 0.0) else quat[:3] * (2.0 * math.acos(quat[3]) / den)
    state = np.concatenate((obs["robot0_eef_pos"], rotation, obs["robot0_gripper_qpos"]))
    out = io.BytesIO()
    Image.fromarray(np.concatenate((front, wrist), axis=1)).save(out, format="JPEG", quality=88)
    return {"front": base64.b64encode(front.tobytes()).decode(),
            "wrist": base64.b64encode(wrist.tobytes()).decode(),
            "shape": list(front.shape), "state": state.tolist(),
            "frame": base64.b64encode(out.getvalue()).decode(), "step": steps,
            "success": bool(success), "task": task.language,
            "world_id": world_id, "scene_config": scene_config,
            "state_hash": hashlib.sha256(env.get_sim_state().tobytes()).hexdigest()}


def reset(data):
    global env, obs, task, steps, success, world_id, scene_config
    if env is not None:
        env.close()
    np.random.seed(7)
    suite = benchmark.get_benchmark_dict()[data["suite"]]()
    task = suite.get_task(int(data["task_id"]))
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    # Keep physics usable beyond the benchmark horizon; success is only a signal.
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256,
                            ignore_done=True)
    env.seed(7)
    env.reset()
    # LIBERO's pinned saved states contain NumPy arrays. PyTorch 2.9 defaults
    # to the restricted weights-only loader; allow only these array types for
    # this read, rather than disabling the restricted loader globally.
    import torch
    with torch.serialization.safe_globals([
        np.core.multiarray._reconstruct, np.ndarray, np.dtype,
        np.dtypes.Float64DType, np.dtypes.Float32DType,
    ]):
        initial_states = suite.get_task_init_states(int(data["task_id"]))
    state_id = int(data.get("initial_state", 0))
    if not 0 <= state_id < len(initial_states):
        raise ValueError("Initial state must be within the scene's saved states")
    obs = env.set_init_state(initial_states[state_id])
    for _ in range(10):
        obs, _, _, _ = env.step([0.0] * 6 + [-1.0])
    steps, success = 0, False
    world_id = data["reset_id"]
    scene_config = {k: data[k] for k in ("scene", "suite", "task_id", "initial_state")}
    return snapshot()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        try:
            if self.path == "/health":
                result = {"ready": True}
            elif self.path == "/snapshot":
                result = snapshot()
            else:
                raise ValueError("Unknown simulator command")
            payload = json.dumps(result).encode()
            self.send_response(200)
        except Exception:
            payload = json.dumps({"error": traceback.format_exc()}).encode()
            self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self):
        global obs, steps, success
        try:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/reset":
                result = reset(data)
            elif self.path == "/step":
                frames = []
                for action in data["actions"]:
                    action = np.asarray(action, dtype=np.float32)
                    if action.shape != (7,) or not np.isfinite(action).all():
                        raise ValueError("Expected seven finite action values")
                    obs, _, done, _ = env.step(action.tolist())
                    steps += 1
                    success = bool(env.check_success())
                    frames.append(snapshot()["frame"])
                result = snapshot()
                result["frames"] = frames
            else:
                raise ValueError("Unknown simulator command")
            payload = json.dumps(result).encode()
            self.send_response(200)
        except Exception:
            payload = json.dumps({"error": traceback.format_exc()}).encode()
            self.send_response(500)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", 8765), Handler).serve_forever()
