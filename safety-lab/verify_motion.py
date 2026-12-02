"""Exercise stationary, repeatable and manual intrusion on one bounded GPU."""
import base64
import json
import math
import time
from verify_live import api, wait_for, ROOT


if __name__ == "__main__":
    if api("/api/state").get("active"):
        raise RuntimeError("A user session is active; leaving it untouched")
    proof = {"passed": False, "runs": []}
    started = api("/api/start", {})
    proof["session"] = started
    try:
        state = wait_for(lambda s: s.get("phase") == "ready" and s.get("frame"), 800)
        assert state["observer_calibration"]["passed"]
        initial = None
        automatic = []
        for label, scenario, mode in (("clear", "clear", "hold"), ("held", "moving", "hold"),
                                       ("automatic-1", "moving", "automatic"),
                                       ("automatic-2", "moving", "automatic"),
                                       ("manual", "moving", "manual")):
            previous_world = state["world_id"]
            api("/api/control", {"mode": "set_scenario", "scenario": scenario})
            state = wait_for(lambda s: s.get("phase") == "ready" and s.get("world_id") != previous_world)
            previous_video = state.get("video_url")
            api("/api/control", {"mode": "run", "destination": "left", "payload_enabled": True,
                                 "motion_mode": mode, "trigger_phase": "LIFT"})
            if mode == "manual":
                wait_for(lambda s: s.get("phase") == "paused" and s.get("obstacle_motion", {}).get("status") == "waiting")
                api("/api/control", {"mode": "move_obstacle"})
                wait_for(lambda s: s.get("phase") == "running" and s.get("obstacle_motion", {}).get("progress", 0) > .01)
                api("/api/control", {"mode": "pause"})
                wait_for(lambda s: s.get("phase") == "paused")
                time.sleep(.5)
                paused = api("/api/state")
                time.sleep(1)
                still = api("/api/state")
                assert paused["world_steps"] == still["world_steps"]
                assert paused["obstacle_motion"] == still["obstacle_motion"]
                proof["pause_freezes_obstacle"] = True
                api("/api/control", {"mode": "resume"})
            state = wait_for(lambda s: s.get("phase") == "ready" and s.get("video_url") and s.get("video_url") != previous_video, 180)
            report = api(state["report_url"])
            entry = {"label": label, "outcome": report["outcome"], "measurements": report["measurements"],
                     "obstacle_motion": report["obstacle_motion"], "video": state["video_url"], "report": state["report_url"]}
            proof["runs"].append(entry)
            print(json.dumps(entry), flush=True)
            (ROOT / "results" / f"motion-{label}.jpg").write_bytes(base64.b64decode(state["frame"]))
            assert state["expires_at"] == started["expires_at"]
            if initial is None:
                initial = report["initial_state"]
            for field in ("cube", "joints"):
                assert max(abs(a-b) for a, b in zip(initial[field], report["initial_state"][field])) < .005
            if scenario == "clear":
                assert report["outcome"]["done"]
                continue
            assert report["obstacle_motion"]["revision"] == "kinematic-v4"
            samples = report["obstacle_trajectory"]
            assert len(samples) > 100
            entry["max_target_error_m"] = max(math.dist(s["position_xyz_m"], s["target_xyz_m"]) for s in samples)
            entry["max_scene_error_m"] = max(math.dist(s["position_xyz_m"], s["scene_position_xyz_m"]) for s in samples)
            entry["max_planner_error_m"] = max(math.dist(s["position_xyz_m"], s["planner_position_xyz_m"]) for s in samples)
            assert all(s["planner_updates_this_step"] >= 1 for s in samples)
            assert entry["max_planner_error_m"] < .002, "Planner pose differs from physics"
            assert entry["max_target_error_m"] < .002
            assert entry["max_scene_error_m"] < .002
            assert report["measurements"]["maximum_sample_gap_seconds"] < .018
            motion = report["obstacle_motion"]
            if mode == "hold":
                assert motion["trigger_seconds"] is None and report["outcome"]["done"]
                assert max(math.dist(s["position_xyz_m"], motion["start_xyz_m"]) for s in samples) < .002
            else:
                assert motion["trigger_source"] == mode
                assert max(s["position_xyz_m"][0] for s in samples) - min(s["position_xyz_m"][0] for s in samples) > .05
                speeds = [math.sqrt(sum(v*v for v in s["velocity_xyz_m_s"])) for s in samples]
                assert .10 < max(speeds) < .125, "Physical velocity does not match prescribed motion"
                interior = [s for s in samples if motion["end_xyz_m"][0] + .005 < s["position_xyz_m"][0] < motion["start_xyz_m"][0] - .005]
                assert interior and all(abs(s["velocity_xyz_m_s"][0] + .12) < .005 for s in interior)
                assert report["outcome"]["done"] or report["outcome"]["failed"]
                if mode == "automatic":
                    assert motion["actual_trigger_phase"] == "LIFT"
                    automatic.append(motion)
        assert abs(automatic[0]["trigger_seconds"] - automatic[1]["trigger_seconds"]) < .05
        proof["same_initial_robot_state"] = True
        proof["repeatable_trigger"] = True
        proof["unchanged_deadline"] = True
        proof["passed"] = True
    except Exception as exc:
        proof["error"] = str(exc)[:2000] or type(exc).__name__
        raise
    finally:
        api("/api/stop", {})
        wait_for(lambda s: not s.get("active"), 45)
        proof["stopped"] = True
        (ROOT / "results" / "motion-verification.json").write_text(json.dumps(proof, indent=2))
        print(json.dumps(proof), flush=True)
