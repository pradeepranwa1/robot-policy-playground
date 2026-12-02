"""Ensure a stale timer cannot stop a new paid GPU session."""
import importlib.util
import io
import json
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

fake = types.ModuleType("isaac_app")
fake.app = Mock(app_id="test-app")
fake.controls = Mock()
fake.session = Mock()
sys.modules["isaac_app"] = fake
spec = importlib.util.spec_from_file_location("safety_server", Path(__file__).with_name("server.py"))
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

class LifecycleTest(unittest.TestCase):
    def setUp(self):
        fake.app.reset_mock()
        fake.controls.reset_mock()
        server.state.clear()
        server.state.update(active=True, session_id="new-session", phase="running")

    def test_stale_timeout_does_not_stop_new_session(self):
        server.stop("old-session", "time_limit")
        fake.app.stop.assert_not_called()
        self.assertEqual(server.state["phase"], "running")

    def test_current_timeout_releases_gpu(self):
        server.stop("new-session", "time_limit")
        fake.app.stop.assert_called_once()
        self.assertEqual(server.state["stop_reason"], "time_limit")

    def test_manual_stop_allows_recording_flush_then_bounds_shutdown(self):
        with patch.object(server.threading, "Timer") as timer:
            server.stop()
            fake.controls.put.assert_called_once()
            self.assertEqual(fake.controls.put.call_args.args[1]["mode"], "stop_session")
            self.assertEqual(timer.call_args.args[:2], (8, server.force_stop))
            fake.app.stop.assert_not_called()

    def test_late_forced_stop_is_scoped_to_original_session(self):
        server.force_stop("old-session")
        fake.app.stop.assert_not_called()

    def control(self, data):
        handler = object.__new__(server.Handler)
        payload = json.dumps(data).encode()
        handler.headers = {"Content-Type": "application/json", "Content-Length": str(len(payload))}
        handler.path = "/api/control"
        handler.rfile = io.BytesIO(payload)
        handler.respond = Mock()
        handler.do_POST()
        return handler.respond

    def test_manual_intrusion_requires_running_manual_trial(self):
        server.state.update(scenario="moving", obstacle_motion={"mode": "manual", "status": "waiting"})
        self.control({"mode": "move_obstacle"})
        self.assertEqual(fake.controls.put.call_args.args[1]["mode"], "move_obstacle")
        self.assertEqual(server.state["phase"], "pending")

    def test_manual_intrusion_rejected_for_automatic_or_already_moving(self):
        for motion in ({"mode": "automatic", "status": "waiting"}, {"mode": "manual", "status": "moving"}):
            server.state.update(scenario="moving", obstacle_motion=motion)
            response = self.control({"mode": "move_obstacle"})
            self.assertEqual(response.call_args.args[1], 409)
            fake.controls.put.assert_not_called()

    def test_manual_intrusion_can_resume_waiting_world(self):
        server.state.update(phase="paused", scenario="moving", obstacle_motion={"mode": "manual", "status": "waiting"})
        self.control({"mode": "move_obstacle"})
        self.assertEqual(fake.controls.put.call_args.args[1]["mode"], "move_obstacle")

    def test_invalid_trigger_does_not_start_paid_task(self):
        server.state.update(phase="ready")
        response = self.control({"mode": "run", "motion_mode": "automatic", "trigger_phase": "INVALID"})
        self.assertEqual(response.call_args.args[1], 400)
        fake.controls.put.assert_not_called()

if __name__ == "__main__":
    unittest.main()
