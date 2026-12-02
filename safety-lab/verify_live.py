"""One paid, bounded integration check. Always requests GPU shutdown."""
import base64
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
BASE = "http://127.0.0.1:8769"

def api(path, data=None):
    request = urllib.request.Request(BASE + path, data=json.dumps(data).encode() if data is not None else None,
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)

def wait_for(predicate, timeout=120):
    deadline = time.monotonic() + timeout
    previous = None
    while time.monotonic() < deadline:
        value = api("/api/state")
        if value.get("phase") != previous:
            print(value.get("phase"), value.get("message"), flush=True)
            previous = value.get("phase")
        if predicate(value):
            return value
        if value.get("phase") == "error":
            raise RuntimeError(value.get("error") or value["message"])
        time.sleep(1)
    raise TimeoutError("Simulation did not reach the expected state")

if __name__ == "__main__":
    if api("/api/state").get("active"):
        raise RuntimeError("A user session is active; leaving it untouched")
    proof = {"passed": False}
    started = api("/api/start", {})
    try:
        state = wait_for(lambda s: s.get("phase") == "ready" and s.get("frame"), 800)
        (ROOT / "results" / "workstation.jpg").write_bytes(base64.b64decode(state["frame"]))
        proof["session"] = started
        proof["initial_world"] = state["world_id"]
        api("/api/control", {"mode": "run", "destination": "left", "payload_enabled": False})
        wait_for(lambda s: s.get("phase") == "running")
        time.sleep(2)
        api("/api/control", {"mode": "pause"})
        wait_for(lambda s: s.get("phase") == "paused")
        time.sleep(1)
        paused = api("/api/state")
        time.sleep(1)
        still = api("/api/state")
        assert paused["world_steps"] == still["world_steps"], "Physics advanced while paused"
        assert paused["cube_position"] == still["cube_position"], "Object moved while paused"
        proof["pause_preserved_state"] = True
        api("/api/control", {"mode": "resume"})
        first = wait_for(lambda s: s.get("phase") == "ready" and s.get("video_url"), 180)
        proof["first_recording"] = first["video_url"]
        first_report = api(first["report_url"])
        assert first_report["outcome"]["done"], first_report
        api("/api/control", {"mode": "run", "destination": "right", "payload_enabled": False})
        second = wait_for(lambda s: s.get("phase") == "ready" and s.get("video_url") != first["video_url"], 180)
        second_report = api(second["report_url"])
        assert second_report["outcome"]["done"], second_report
        assert second["world_id"] == first["world_id"] == proof["initial_world"]
        assert second["expires_at"] == started["expires_at"]
        proof["second_recording"] = second["video_url"]
        proof["persistent_world"] = True
        api("/api/control", {"mode": "reset_scene"})
        reset = wait_for(lambda s: s.get("phase") == "ready" and s.get("world_id") != proof["initial_world"])
        proof["explicit_reset"] = True
        proof["unchanged_session_deadline"] = reset["expires_at"] == started["expires_at"]
        proof["passed"] = True
    except Exception as exc:
        proof["error"] = str(exc)[:2000]
        raise
    finally:
        api("/api/stop", {})
        wait_for(lambda s: not s.get("active"), 45)
        proof["stopped"] = True
        (ROOT / "results" / "live-verification.json").write_text(json.dumps(proof, indent=2))
        print(json.dumps(proof), flush=True)
