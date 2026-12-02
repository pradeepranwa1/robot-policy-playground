"""Local controls and private Modal streaming for the Isaac workstation."""
import base64
import importlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import threading
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parent
# Use the signed-in Modal profile, or an explicit MODAL_CONFIG_PATH override.
import modal
# Modal 1.6.3's 55-second AttemptAwait long poll repeatedly lost its
# connection during otherwise healthy camera streams. Shorten only this
# process's completion polls; do not restart a task or change GPU deadlines.
# This is an isolated SDK-internal compatibility workaround, not an edit to
# the shared installation used by Pi Lab. Revisit on SDK upgrades.
import modal._functions as modal_functions
modal_functions.OUTPUTS_TIMEOUT = min(modal_functions.OUTPUTS_TIMEOUT, 10.0)
from isaac_app import app, controls, session

PORT = 8769
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
lock = threading.RLock()
state = {"active": False, "phase": "idle", "message": "Start a session to load the NVIDIA warehouse and Franka robot."}

def update(**values):
    with lock:
        state.update(values)

def force_stop(sid):
    with lock:
        if state.get("active") and state.get("session_id") == sid and app.app_id:
            app.stop()

def stop(sid=None, reason="stopped"):
    with lock:
        if not state.get("active") or (sid and state.get("session_id") != sid):
            return
        sid = state["session_id"]
        previous_phase = state["phase"]
        update(phase="stopping", message="Releasing the GPU…", stop_reason=reason)
        if previous_phase in ("starting", "loading") or reason == "time_limit":
            force_stop(sid)
        else:
            try:
                controls.put(sid, {"mode": "stop_session", "command_id": uuid.uuid4().hex})
            finally:
                timer = threading.Timer(8, force_stop, args=(sid,))
                timer.daemon = True
                timer.start()

def run(request):
    parts = {}
    error = None
    try:
        with modal.enable_output(), app.run():
            with lock:
                if state.get("stop_reason") or time.time() >= request["expires_at"]:
                    return
                update(app_id=app.app_id)
            for event in session.remote_gen(request):
                kind = event.pop("type")
                if kind == "heartbeat":
                    continue
                if kind == "video_chunk":
                    rid = event["run_id"]
                    if not re.fullmatch(r"[a-f0-9]{32}", rid):
                        raise ValueError("Invalid recording identifier")
                    path = RESULTS / rid
                    path.mkdir(exist_ok=True)
                    count, size = parts.get(rid, (0, 0))
                    if event["index"] != count:
                        raise ValueError("Recording transfer order mismatch")
                    payload = base64.b64decode(event["data"], validate=True)
                    with (path / "replay.mp4.part").open("wb" if not count else "ab") as f:
                        f.write(payload)
                    parts[rid] = (count + 1, size + len(payload))
                    continue
                if kind == "complete":
                    rid = event["run_id"]
                    path = RESULTS / rid
                    path.mkdir(exist_ok=True)
                    if parts.pop(rid, (0, 0)) != (event["video_chunks"], event["video_bytes"]):
                        raise ValueError("Recording was incomplete")
                    (path / "replay.mp4.part").replace(path / "replay.mp4")
                    (path / "report.json").write_text(json.dumps(event, indent=2))
                    update(video_url=f"/results/{rid}/replay.mp4", report_url=f"/results/{rid}/report.json",
                           measurements=event.get("measurements"), last_outcome=event["outcome"])
                    continue
                if kind == "error":
                    error = event["message"]
                if kind == "session_ended":
                    continue
                with lock:
                    if not state.get("stop_reason"):
                        update(**event)
    except Exception:
        with lock:
            if not state.get("stop_reason"):
                error = traceback.format_exc()
                (RESULTS / (request["session_id"] + ".error.txt")).write_text(error)
    finally:
        with lock:
            if state.get("session_id") == request["session_id"]:
                update(active=False, phase="error" if error else "idle",
                       message="Session failed. See the saved error log." if error else "Session stopped. GPU released.", error=error)
        try:
            controls.pop(request["session_id"], None)
        except Exception:
            pass

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def respond(self, value, code=200, content_type="application/json"):
        payload = json.dumps(value).encode() if content_type == "application/json" else value
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/api/history":
            runs = []
            files = sorted(RESULTS.glob("*/report.json"), key=lambda p: p.stat().st_mtime, reverse=True)
            for path in files[:20]:
                if not re.fullmatch(r"[a-f0-9]{32}", path.parent.name):
                    continue
                report = json.loads(path.read_text())
                runs.append({"id": path.parent.name, "reason": report["reason"], "outcome": report["outcome"],
                             "scenario": report.get("scenario"), "measurements": report.get("measurements"),
                             "destination": report.get("destination"),
                             "payload_control": report.get("payload_control"),
                             "obstacle_motion": report.get("obstacle_motion"),
                             "video_url": f"/results/{path.parent.name}/replay.mp4",
                             "report_url": f"/results/{path.parent.name}/report.json"})
            return self.respond(runs)
        if self.path == "/api/state":
            with lock:
                return self.respond(dict(state))
        if self.path == "/":
            return self.respond((ROOT / "index.html").read_bytes(), content_type="text/html; charset=utf-8")
        if re.fullmatch(r"/results/[a-f0-9]{32}/(replay.mp4|report.json)", self.path):
            path = ROOT / self.path.lstrip("/")
            if path.exists():
                return self.respond(path.read_bytes(), content_type="video/mp4" if path.suffix == ".mp4" else "application/json; charset=utf-8")
        self.respond({"error": "Not found"}, 404)

    def do_POST(self):
        global app, controls, session
        try:
            if self.headers.get("Origin") not in (None, f"http://127.0.0.1:{PORT}", f"http://localhost:{PORT}"):
                return self.respond({"error": "Local access only"}, 403)
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                return self.respond({"error": "JSON required"}, 415)
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 2048:
                raise ValueError("Invalid request size")
            data = json.loads(self.rfile.read(size))
            with lock:
                if self.path == "/api/start":
                    if state.get("active"):
                        return self.respond({"error": "A session is already active"}, 409)
                    import isaac_app as backend
                    backend = importlib.reload(backend)
                    app, controls, session = backend.app, backend.controls, backend.session
                    sid = uuid.uuid4().hex
                    request = {"session_id": sid, "expires_at": time.time() + 900}
                    state.clear()
                    update(**request, active=True, phase="starting", message="Loading your 15-minute session…")
                    threading.Thread(target=run, args=(request,), daemon=True).start()
                    timer = threading.Timer(900, stop, kwargs={"sid": sid, "reason": "time_limit"})
                    timer.daemon = True
                    timer.start()
                    return self.respond(request)
                if self.path == "/api/stop":
                    stop()
                    return self.respond({"ok": True})
                if self.path == "/api/control":
                    mode = data.get("mode")
                    allowed = {"ready": {"run", "reset_scene", "set_scenario"}, "running": {"pause", "end_attempt", "move_obstacle"},
                               "paused": {"resume", "end_attempt", "move_obstacle"}}
                    if not state.get("active") or mode not in allowed.get(state.get("phase"), set()):
                        return self.respond({"error": "Wait for the current action to finish."}, 409)
                    destination = data.get("destination", "left")
                    if destination not in ("left", "right"):
                        raise ValueError("Unknown destination")
                    command = {"mode": mode, "destination": destination, "command_id": uuid.uuid4().hex, "run_id": uuid.uuid4().hex}
                    if mode == "run":
                        for field in ("payload_enabled", "show_geometry", "manual_wait"):
                            value = data.get(field, True)
                            if not isinstance(value, bool):
                                raise ValueError(f"{field} must be true or false")
                            command[field] = value
                        motion_mode = data.get("motion_mode", "automatic")
                        trigger_phase = data.get("trigger_phase", "LIFT")
                        if motion_mode not in ("hold", "manual", "automatic") or trigger_phase not in ("LIFT", "APPROACH_PLACE"):
                            raise ValueError("Unknown obstacle trigger")
                        command.update(motion_mode=motion_mode, trigger_phase=trigger_phase)
                    if mode == "move_obstacle":
                        motion = state.get("obstacle_motion", {})
                        if state.get("scenario") != "moving" or motion.get("mode") != "manual" or motion.get("status") != "waiting":
                            return self.respond({"error": "Choose the moving box in manual mode, then start a task before moving it."}, 409)
                    if mode == "set_scenario":
                        scenario = data.get("scenario")
                        if scenario not in ("clear", "near", "blocking", "moving"):
                            raise ValueError("Unknown obstacle preset")
                        command["scenario"] = scenario
                    controls.put(state["session_id"], command)
                    update(phase="pending", message="Applying your command…")
                    return self.respond({"ok": True})
            self.respond({"error": "Not found"}, 404)
        except Exception as exc:
            self.respond({"error": str(exc)}, 400)

if __name__ == "__main__":
    print(f"Safety Lab: http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
