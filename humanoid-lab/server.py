"""Loopback-only viewer; model credentials go directly into Modal Secrets."""
import base64
from collections import deque
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import hashlib
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
import traceback
from urllib.parse import urlparse
from uuid import uuid4

ROOT = Path(__file__).resolve().parent
# Use the signed-in Modal profile, or an explicit MODAL_CONFIG_PATH override.
import modal
import modal._functions as modal_functions
modal_functions.OUTPUTS_TIMEOUT = min(modal_functions.OUTPUTS_TIMEOUT, 10.0)
from humanoid_app import app, controls, session, prepare
from access import check_accounts, connect_huggingface

PORT = 8771
SESSION_SECONDS = 15 * 60
command_lock = threading.RLock()
current_command = {"mode": "idle"}
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
BUILD_FINGERPRINT = hashlib.sha256(b"".join((ROOT / p).read_bytes() for p in
    ("humanoid_app.py", "config.py", "model_cache.py"))).hexdigest()
setup_state = {"busy": False, "prepared": False, "message": "Connect accounts, then prepare the environment once."}
try:
    saved = json.loads((RESULTS / "prepared.json").read_text())
    setup_state["prepared"] = saved.get("fingerprint") == BUILD_FINGERPRINT and saved.get("prepared", False)
except (OSError, ValueError):
    pass
condition = threading.Condition()
events = deque(maxlen=160)
event_id = 0
state = {"active": False, "attempt_active": False, "session_ready": False, "world_loaded": False, "phase": "idle",
         "message": "Start a session to load the model, then run as many tasks as you like.", "step": 0}

SCENES = [
    {"id":"box", "label":"G1 factory · walk to table and lift box", "suite":"g1_factory", "task_id":0,
     "prompt":"Walk to the table and pick up the box"},
]



def publish(event):
    global event_id
    with condition:
        event_id += 1
        event = {**event, "id": event_id, "received_at": time.time()}
        for key in ("phase", "message", "step", "prompt", "task", "inference_ms", "elapsed", "video_url", "success", "reason", "active", "attempt_active", "session_ready",
                    "expires_at", "session_id", "run_id", "scene", "initial_state", "world_loaded",
                    "world_id", "world_step", "world_state_hash", "benchmark_success", "base_world_z_m", "simulation_seconds"):
            if key in event:
                state[key] = event[key]
        if event.get("frame"):
            state["frame"] = event["frame"]
        events.append(event)
        condition.notify_all()


def history():
    runs = []
    for path in sorted(RESULTS.glob("*/report.json"), reverse=True)[:30]:
        report = json.loads(path.read_text())
        runs.append({**report, "video_url": "/results/" + path.parent.name + "/replay.mp4"})
    return runs


def prepare_environment():
    try:
        with modal.enable_output(), app.run():
            result = prepare.remote()
        result.update(fingerprint=BUILD_FINGERPRINT, prepared_at=time.time())
        (RESULTS / "prepared.json").write_text(json.dumps(result, indent=2))
        setup_state.update(prepared=True, message="Environment and model files prepared. Start a GPU session when ready.")
    except Exception:
        (RESULTS / "prepare-error.txt").write_text(traceback.format_exc())
        setup_state.update(prepared=False, message="Preparation failed. Check account access and retry; details are in results/prepare-error.txt.")
    finally:
        setup_state["busy"] = False
        publish({"type": "setup", "setup": dict(setup_state)})


def force_stop(session_id):
    # Serialize with Start: an old shutdown timer must never stop a new session.
    with command_lock:
        with condition:
            if state.get("session_id") != session_id or not state["active"]:
                return
        if app.app_id:
            try:
                app.stop()
            except Exception as exc:
                print("Session shutdown:", exc, flush=True)


def stop_session(reason="stopped"):
    global current_command
    with command_lock:
        with condition:
            if not state["active"]:
                return
            session_id = state["session_id"]
            phase = state["phase"]
            state["stop_reason"] = reason
        current_command = {**current_command, "mode": "stop_session"}
        publish({"type": "status", "phase": "stopping", "session_ready": False,
                 "message": "Session time is up. Shutting down." if reason == "time_limit" else "Stopping session and releasing the GPU…"})
        # Startup may be waiting for a GPU or loading a model that cannot yet accept controls.
        if phase in ("preparing", "queued", "starting", "loading") or reason == "time_limit":
            force_stop(session_id)
        else:
            try:
                controls.put(session_id, current_command)
            finally:
                timer = threading.Timer(10, force_stop, args=(session_id,))
                timer.daemon = True
                timer.start()


def session_watchdog(request, finished):
    if not finished.wait(max(0, request["expires_at"] - time.time())):
        with command_lock:
            if state.get("session_id") == request["session_id"] and state["active"]:
                stop_session("time_limit")


def run_job(request, finished):
    session_id = request["session_id"]
    session_dir = RESULTS / "sessions"
    session_dir.mkdir(exist_ok=True)
    reason, failed = "stopped", False
    video_parts = {}
    try:
        with modal.enable_output(), app.run():
            with condition:
                state["app_id"] = app.app_id
                cancelled = state.get("stop_reason")
            if cancelled or time.time() >= request["expires_at"]:
                reason = cancelled or "time_limit"
                return
            publish({"type": "status", "phase": "queued", "message": "Environment ready. Waiting for a GPU."})
            for event in session.remote_gen(request):
                if event.get("type") == "heartbeat":
                    continue
                if event.get("type") == "video_chunk":
                    run_id = event["run_id"]
                    if not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
                        raise ValueError("Invalid recording identifier")
                    chunks, size = video_parts.get(run_id, (0, 0))
                    if event["index"] != chunks:
                        raise ValueError("Recording chunks arrived out of order")
                    output = RESULTS / run_id
                    output.mkdir(exist_ok=True)
                    payload = base64.b64decode(event["data"], validate=True)
                    with (output / "replay.mp4.part").open("wb" if chunks == 0 else "ab") as recording:
                        recording.write(payload)
                    video_parts[run_id] = (chunks + 1, size + len(payload))
                    continue
                if event.get("type") == "complete":
                    output = RESULTS / event["run_id"]
                    output.mkdir(exist_ok=True)
                    if event.get("video"):
                        (output / "replay.mp4").write_bytes(base64.b64decode(event.pop("video")))
                        event["video_url"] = "/results/" + event["run_id"] + "/replay.mp4"
                    if "video_chunks" in event:
                        if video_parts.pop(event["run_id"], (0, 0)) != (event["video_chunks"], event["video_bytes"]):
                            raise ValueError("Incomplete recording transfer")
                        (output / "replay.mp4.part").replace(output / "replay.mp4")
                        event["video_url"] = "/results/" + event["run_id"] + "/replay.mp4"
                    event["attempt_active"] = False
                    event["message"] = {
                        "success": "Original scene goal reached. Replay saved.",
                        "limit": "Attempt reached its step limit. Replay saved.",
                        "fall_detected": "Robot base dropped sharply. Motion frozen; inspect the replay or reset the scene.",
                        "stopped": "Instruction ended. Replay saved; the world is preserved.",
                        "time_limit": "Session time is up. Replay saved."
                    }.get(event.get("reason"), "Attempt finished.")
                    (output / "report.json").write_text(json.dumps(event, indent=2))
                if event.get("type") == "session_ended":
                    reason = event["reason"]
                    event.update(phase="stopping", session_ready=False, attempt_active=False,
                                 message="Releasing the GPU…")
                if event.get("type") == "error":
                    failed = True
                    event["phase"] = "error"
                    (session_dir / (session_id + ".error.txt")).write_text(event["message"])
                with condition:
                    stopping = state.get("stop_reason")
                if stopping and event.get("type") not in ("complete", "error", "session_ended"):
                    event.pop("phase", None)
                    event.pop("message", None)
                    event.pop("session_ready", None)
                    event.pop("world_loaded", None)
                publish(event)
    except Exception:
        with condition:
            cancelled = state.get("stop_reason")
        if cancelled:
            reason = cancelled
        else:
            failed = True
            error = traceback.format_exc()
            (session_dir / (session_id + ".error.txt")).write_text(error)
            publish({"type": "error", "phase": "error", "message": error})
    finally:
        finished.set()
        with condition:
            reason = state.get("stop_reason") or reason
        (session_dir / (session_id + ".json")).write_text(json.dumps({**request, "reason": reason,
                                                                        "ended_at": time.time(), "failed": failed}, indent=2))
        publish({"type": "idle", "active": False, "attempt_active": False, "session_ready": False, "world_loaded": False,
                 "phase": "error" if failed else "idle", "reason": reason,
                 "message": "Session ended after an error." if failed else
                            "15-minute session finished. GPU released." if reason == "time_limit" else
                            "Session stopped. GPU released. Start a session when you are ready."})
        try:
            controls.pop(session_id, None)
        except Exception:
            pass


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if self.command == "POST":
            print(fmt % args, flush=True)

    def respond(self, content, code=200, content_type="application/json"):
        payload = json.dumps(content).encode() if content_type == "application/json" else content
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self):
        if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
            return self.respond({"error": "Local access only"}, 403)
        path = urlparse(self.path).path
        if path == "/api/state":
            with condition:
                snapshot = dict(state)
            return self.respond({**snapshot, "scenes": SCENES, "history": history(), "setup": dict(setup_state)})
        if path == "/api/access":
            return self.respond({**check_accounts(), "setup": dict(setup_state)})
        if path == "/api/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            last = int(self.headers.get("Last-Event-ID", event_id))
            try:
                while True:
                    with condition:
                        condition.wait_for(lambda: event_id > last, timeout=10)
                        fresh = [e for e in events if e["id"] > last]
                    if not fresh:
                        self.wfile.write(b": heartbeat\n\n")
                    for event in fresh:
                        self.wfile.write((f'id: {event["id"]}\ndata: {json.dumps(event)}\n\n').encode())
                        last = event["id"]
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
        if path == "/":
            return self.respond((ROOT / "index.html").read_bytes(), content_type="text/html; charset=utf-8")
        if re.fullmatch(r"/results/[a-zA-Z0-9_-]+/(replay\.mp4|report\.json)", path):
            file = ROOT / path.lstrip("/")
            if file.is_file():
                # Browser video seeking uses byte ranges.
                data = file.read_bytes()
                range_header = self.headers.get("Range", "")
                match = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header)
                if match:
                    start = int(match[1]); end = min(int(match[2]) if match[2] else len(data)-1, len(data)-1)
                    if start >= len(data) or end < start:
                        return self.respond({"error": "Invalid range"}, 416)
                    self.send_response(206)
                    self.send_header("Content-Type", mimetypes.guess_type(file)[0] or "application/octet-stream")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                    self.send_header("Content-Length", str(end-start+1))
                    self.send_header("Accept-Ranges", "bytes")
                    self.end_headers()
                    try:
                        self.wfile.write(data[start:end+1])
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return
                return self.respond(data, content_type=mimetypes.guess_type(file)[0] or "application/octet-stream")
        self.respond({"error": "Not found"}, 404)

    def do_POST(self):
        try:
            if self.headers.get("Host") not in (f"127.0.0.1:{PORT}", f"localhost:{PORT}"):
                return self.respond({"error": "Local access only"}, 403)
            origin = self.headers.get("Origin")
            if origin and origin not in (f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
                return self.respond({"error": "Local access only"}, 403)
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.respond({"error": "JSON required"}, 415)
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 4096:
                return self.respond({"error": "Invalid request size"}, 400)
            data = json.loads(self.rfile.read(length))
            if self.path == "/api/access/huggingface":
                with command_lock:
                    if state["active"] or setup_state["busy"]:
                        return self.respond({"error": "Finish the running session or setup before changing the connection."}, 409)
                    result = connect_huggingface(data.pop("token", ""))
                return self.respond(result)
            if self.path == "/api/setup/prepare":
                with command_lock:
                    if state["active"] or setup_state["busy"]:
                        return self.respond({"error": "A session or setup is already running."}, 409)
                    access = check_accounts()
                    if not access["ready"]:
                        return self.respond({"error": access["message"]}, 409)
                    setup_state.update(busy=True, prepared=False, message="Preparing packages and downloading model files. This uses CPU only; no GPU session is running.")
                    publish({"type": "setup", "setup": dict(setup_state)})
                    threading.Thread(target=prepare_environment, daemon=True).start()
                return self.respond(dict(setup_state))
            if self.path == "/api/session/start":
                global current_command
                with command_lock:
                    if setup_state["busy"] or not setup_state["prepared"]:
                        return self.respond({"error": "Prepare the environment before starting a GPU session."}, 409)
                    access = check_accounts()
                    if not access["ready"]:
                        return self.respond({"error": access["message"]}, 409)
                    with condition:
                        if state["active"]:
                            return self.respond({"error": "A session is already active"}, 409)
                        session_id = "session-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
                        expires_at = time.time() + SESSION_SECONDS
                        state.clear()
                        state.update({"active": True, "attempt_active": False, "session_ready": False, "world_loaded": False,
                                      "phase": "preparing", "step": 0, "session_id": session_id, "expires_at": expires_at})
                    current_command = {"mode": "idle"}
                    request = {"session_id": session_id, "expires_at": expires_at}
                    finished = threading.Event()
                    publish({"type": "status", "phase": "preparing", "active": True, "attempt_active": False,
                             "session_ready": False, "world_loaded": False, "expires_at": expires_at, "session_id": session_id,
                             "message": "Starting your 15-minute session. Loading the model once."})
                    threading.Thread(target=run_job, args=(request, finished), daemon=True).start()
                    threading.Thread(target=session_watchdog, args=(request, finished), daemon=True).start()
                return self.respond(request)
            if self.path == "/api/session/stop":
                stop_session()
                return self.respond({"ok": True})
            if self.path == "/api/scene/reset":
                scene = next((s for s in SCENES if s["id"] == data.get("scene")), None)
                if scene is None:
                    raise ValueError("Choose a scene")
                initial = int(data.get("initial_state", 0))
                if not 0 <= initial < 50:
                    raise ValueError("Starting arrangement must be 0–49")
                with command_lock:
                    with condition:
                        if not state["active"] or not state["session_ready"] or state.get("stop_reason") or time.time() >= state["expires_at"] - 5:
                            return self.respond({"error": "Wait for the session to be ready; end the current instruction before resetting"}, 409)
                        if state["attempt_active"]:
                            return self.respond({"error": "End the current instruction before resetting"}, 409)
                        session_id = state["session_id"]
                        was_loaded = state.get("world_loaded", False)
                    request = {"reset_id": "world-" + uuid4().hex[:12], "scene": scene["id"],
                               "suite": scene["suite"], "task_id": scene["task_id"], "initial_state": initial}
                    command = {"mode": "reset_scene", "reset": request}
                    publish({"type": "status", "phase": "resetting", "world_loaded": False, "session_ready": False,
                             "message": "Loading the selected scene and starting arrangement."})
                    try:
                        controls.put(session_id, command)
                    except Exception:
                        publish({"type": "status", "phase": "ready", "world_loaded": was_loaded, "session_ready": True})
                        raise
                    current_command = command
                return self.respond(request)
            if self.path == "/api/run":
                prompt = str(data.get("prompt", "")).strip()
                if not prompt or len(prompt) > 500:
                    raise ValueError("Enter an instruction of 1–500 characters")
                with command_lock:
                    with condition:
                        if not state["active"] or not state["session_ready"] or state.get("stop_reason") or time.time() >= state["expires_at"] - 5:
                            return self.respond({"error": "Wait for the session to be ready; end the current instruction first"}, 409)
                        if state["attempt_active"]:
                            return self.respond({"error": "End the current instruction first"}, 409)
                        if not state.get("world_loaded"):
                            return self.respond({"error": "Load a scene first"}, 409)
                        if (("scene" in data and data["scene"] != state["scene"]) or
                            ("initial_state" in data and int(data["initial_state"]) != state["initial_state"])):
                            return self.respond({"error": "Use Load scene / Reset scene to change the world explicitly"}, 409)
                        session_id, world_id = state["session_id"], state["world_id"]
                    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:6]
                    request = {"run_id": run_id, "prompt": prompt, "world_id": world_id}
                    command = {"mode": "run", "prompt": prompt, "attempt": request}
                    output = RESULTS / run_id
                    output.mkdir(exist_ok=True)
                    (output / "request.json").write_text(json.dumps({**request, "session_id": session_id}, indent=2))
                    publish({"type": "status", "phase": "running", "attempt_active": True, "session_ready": False,
                             "run_id": run_id, "prompt": prompt, "step": 0,
                             "message": "Continuing from the current world. No reset."})
                    try:
                        controls.put(session_id, command)
                    except Exception:
                        publish({"type": "status", "phase": "ready", "attempt_active": False, "session_ready": True})
                        raise
                    current_command = command
                return self.respond({"run_id": run_id, "session_id": session_id, "world_id": world_id})
            if self.path == "/api/control":
                mode = data.get("mode")
                if mode not in ("run", "pause", "end_attempt"):
                    raise ValueError("Unknown control")
                with command_lock:
                    with condition:
                        if not state["attempt_active"] or state.get("stop_reason"):
                            raise ValueError("There is no active instruction")
                        session_id = state["session_id"]
                    prompt = str(data.get("prompt", current_command.get("prompt", ""))).strip()
                    if not prompt or len(prompt) > 500:
                        raise ValueError("Enter an instruction of 1–500 characters")
                    command = {**current_command, "mode": mode, "prompt": prompt}
                    controls.put(session_id, command)
                    current_command = command
                    publish({"type": "command", "requested_mode": mode, "requested_prompt": prompt,
                             "message": {"run": "Instruction sent; waiting for the model.", "pause": "Pause requested.",
                                         "end_attempt": "Ending this instruction. The world and model will stay ready."}[mode]})
                return self.respond({"ok": True})
            self.respond({"error": "Not found"}, 404)
        except Exception as exc:
            self.respond({"error": str(exc)}, 400)


if __name__ == "__main__":
    print(f"Humanoid Lab: http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
