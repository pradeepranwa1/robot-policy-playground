"""A real GR00T rollout and lifecycle check, followed by GPU shutdown.

Run only after the viewer's account connection and CPU preparation succeed.
Task success is reported separately from whether the integration works.
"""
import json
from pathlib import Path
import time
import urllib.request

BASE = "http://127.0.0.1:8771"
ROOT = Path(__file__).resolve().parent


def get():
    with urllib.request.urlopen(BASE + "/api/state", timeout=15) as response:
        return json.load(response)


def post(path, data=None):
    request = urllib.request.Request(BASE + path, data=json.dumps(data or {}).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def wait_for(predicate, seconds=300):
    deadline = time.monotonic() + seconds
    previous = None
    while time.monotonic() < deadline:
        state = get()
        summary = (state["phase"], state.get("step"), state.get("benchmark_success"))
        if summary != previous:
            print(summary, flush=True)
            previous = summary
        if state["phase"] == "error":
            raise RuntimeError(state.get("message", "Session error"))
        if predicate(state):
            return state
        time.sleep(.5)
    raise TimeoutError("Timed out waiting for session state")


def main():
    proof = {"passed": False, "stopped": False, "started_at": time.time(), "instructions": []}

    def finish(run):
        post("/api/control", {"mode": "end_attempt"})
        state = wait_for(lambda s: s.get("session_ready") and not s.get("attempt_active"), 90)
        report = json.loads((ROOT / "results" / run["run_id"] / "report.json").read_text())
        assert report["model"] == "nvidia/G1-Factory-GR00T-1.7"
        assert report["balance_controller"] == "Homie v2" and report["steps"] > 0
        assert report["reason"] == "stopped" and report["interaction_mode"] == "continuous"
        assert state["expires_at"] == proof["expires_at"] and state["app_id"] == proof["app_id"]
        video = ROOT / "results" / run["run_id"] / "replay.mp4"
        assert video.stat().st_size == report["video_bytes"] and video.stat().st_size > 1000
        proof["instructions"].append(report)
        return report

    try:
        wait_for(lambda s: s.get("setup", {}).get("prepared") and not s.get("setup", {}).get("busy"), 300)
        proof.update(post("/api/session/start"))
        state = wait_for(lambda s: s.get("session_ready"), 600)
        proof["app_id"] = state["app_id"]
        reset = post("/api/scene/reset", {"scene": "box", "initial_state": 42})
        state = wait_for(lambda s: s.get("session_ready") and s.get("world_loaded"), 90)
        world = state["world_id"]
        original = state["world_state_hash"]
        run = post("/api/run", {"prompt": "Walk to the table and pick up the box"})
        state = wait_for(lambda s: s.get("benchmark_success") or s.get("step", 0) >= 1000, 300)
        proof["benchmark_goal_observed"] = bool(state.get("benchmark_success"))
        post("/api/control", {"mode": "pause"})
        paused = wait_for(lambda s: s["phase"] == "paused", 60)
        time.sleep(1)
        state = get()
        assert state["world_state_hash"] == paused["world_state_hash"] and state["world_step"] == paused["world_step"]
        proof["pause_preserves_world"] = True
        post("/api/control", {"mode": "run"})
        wait_for(lambda s: s.get("world_step", 0) >= paused["world_step"] + 8, 90)
        proof["resume_advances_world"] = True
        first = finish(run)
        run = post("/api/run", {"prompt": "Hold the box steady"})
        wait_for(lambda s: s.get("step", 0) >= 16, 90)
        second = finish(run)
        assert first["end_state_hash"] == second["start_state_hash"]
        assert first["world_end_step"] == second["world_start_step"]
        assert first["world_id"] == second["world_id"] == world
        proof["world_continuity"] = True
        reset = post("/api/scene/reset", {"scene": "box", "initial_state": 42})
        state = wait_for(lambda s: s.get("session_ready") and s.get("world_id") == reset["reset_id"], 90)
        assert state["world_step"] == 0 and state["world_id"] != world
        proof["explicit_reset"] = True
        proof["reset_matches_initial_state"] = state["world_state_hash"] == original
        proof["passed"] = True
    except Exception as exc:
        proof["error"] = str(exc)
        raise
    finally:
        try:
            state = get()
            if state["active"] and state.get("session_id") == proof.get("session_id"):
                post("/api/session/stop")
                wait_for(lambda s: not s["active"], 60)
            proof["stopped"] = not get()["active"]
        finally:
            proof["ended_at"] = time.time()
            (ROOT / "results/live-verification.json").write_text(json.dumps(proof, indent=2))


if __name__ == "__main__":
    main()
