"""Session lifecycle checks with a fake clock/model; no cloud resources allocated."""
import contextlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import policy_worker as worker
import server

class SessionLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.command = {"mode": "idle"}
        self.events = []
        self.model = object()
        self.load = Mock(return_value=self.model)
        self.request = {"session_id": "test-session", "expires_at": 1900.0}
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(worker.time, "time", lambda: self.now))
        self.stack.enter_context(patch.object(worker, "read_control", lambda _: self.command))
        self.stack.enter_context(patch.object(worker, "emit", self.on_event))
        self.stack.enter_context(patch.object(worker.time, "sleep", self.on_sleep))
        self.ready_action = lambda: None
        self.sleep_action = lambda: None
    def on_event(self, event):
        self.events.append(event)
        if event["type"] == "session_ready" and event.get("world_loaded"): self.ready_action()
    def on_sleep(self, _): self.sleep_action()
    def test_two_attempts_share_model_and_original_deadline(self):
        attempts = []
        self.command = {"mode": "reset_scene", "reset": {"reset_id": "world-one"}}
        def ready():
            self.command = {"mode": "stop_session"} if len(attempts)==2 else {"mode": "run", "attempt": {"run_id": str(len(attempts)), "world_id": "world-one"}}
        self.ready_action = ready
        def attempt(task, path, model, deadline, session_id):
            attempts.append(task["run_id"])
            self.assertIs(model, self.model)
            self.assertEqual(deadline, 1900.0)
            self.assertEqual(session_id, "test-session")
            self.now += 100
        worker.serve_session(self.request, "unused", self.load, attempt, reset=lambda _: "world-one")
        self.assertEqual(attempts, ["0", "1"])
        self.load.assert_called_once()
        self.assertEqual(self.events[-1]["reason"], "stopped")
    def test_idle_session_expires_without_an_instruction(self):
        self.sleep_action = lambda: setattr(self, "now", 1900.0)
        attempt = Mock()
        worker.serve_session(self.request, "unused", self.load, attempt)
        attempt.assert_not_called()
        self.assertEqual(self.events[-1]["reason"], "time_limit")
    def test_loading_counts_toward_deadline(self):
        def load():
            self.now = 1900.0
            return self.model
        attempt = Mock()
        worker.serve_session(self.request, "unused", load, attempt)
        attempt.assert_not_called()
        self.assertEqual([e["type"] for e in self.events], ["session_ended"])
        self.assertEqual(self.events[-1]["reason"], "time_limit")
    def test_stop_before_loading_does_not_allocate_model(self):
        self.command = {"mode": "stop_session"}
        worker.serve_session(self.request, "unused", self.load, Mock())
        self.load.assert_not_called()
        self.assertEqual(self.events[-1]["reason"], "stopped")
    def test_completed_command_is_not_replayed(self):
        self.command = {"mode": "reset_scene", "reset": {"reset_id": "world-one"}}
        self.ready_action = lambda: setattr(self, "command", {"mode": "run", "attempt": {"run_id": "one", "world_id": "world-one"}})
        self.sleep_action = lambda: setattr(self, "command", {"mode": "stop_session"})
        attempt = Mock()
        worker.serve_session(self.request, "unused", self.load, attempt, reset=lambda _: "world-one")
        attempt.assert_called_once()

class ServerLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.previous = dict(server.state)
        self.command = server.current_command
        self.addCleanup(self.restore)
        server.state.clear()
        server.state.update(active=True, session_id="new", phase="ready", session_ready=True,
                            attempt_active=False, expires_at=1000)
    def restore(self):
        server.state.clear()
        server.state.update(self.previous)
        server.current_command = self.command
    def test_old_shutdown_timer_cannot_stop_new_session(self):
        with patch.object(server, "app") as app:
            server.force_stop("old")
            app.stop.assert_not_called()
    def test_stop_ready_session_sends_shutdown_and_disables_tasks(self):
        with patch.object(server, "controls") as controls, patch.object(server.threading, "Timer"):
            server.stop_session()
            self.assertEqual(controls.put.call_args.args[0], "new")
            self.assertEqual(controls.put.call_args.args[1]["mode"], "stop_session")
            self.assertFalse(server.state["session_ready"])
            self.assertEqual(server.state["phase"], "stopping")
    def test_timeout_stops_cloud_even_when_model_is_busy(self):
        with patch.object(server, "force_stop") as stop:
            server.stop_session("time_limit")
            stop.assert_called_once_with("new")
            self.assertEqual(server.state["stop_reason"], "time_limit")
    def test_attempt_completion_leaves_session_active_until_session_ends(self):
        events = []
        real_publish = server.publish
        def observe(event):
            real_publish(event)
            events.append((dict(event), dict(server.state)))
        report = {"type": "complete", "run_id": "attempt-one", "steps": 1,
                  "reason": "success", "success": True}
        fake_session = Mock()
        fake_session.remote_gen.return_value = iter([
            {"type": "session_ready", "phase": "ready", "session_ready": True}, report,
            {"type": "session_ready", "phase": "ready", "session_ready": True},
            {"type": "session_ended", "reason": "stopped"}])
        with tempfile.TemporaryDirectory() as directory, patch.object(server, "RESULTS", Path(directory)), \
             patch.object(server, "app"), patch.object(server, "session", fake_session), \
             patch.object(server, "controls"), patch.object(server, "publish", observe):
            server.run_job({"session_id": "new", "expires_at": 10**12}, Mock())
            complete_state = next(s for e, s in events if e["type"] == "complete")
            self.assertTrue(complete_state["active"])
            self.assertFalse(complete_state["attempt_active"])
            self.assertFalse(server.state["active"])
            self.assertTrue((Path(directory) / "attempt-one/report.json").exists())

if __name__ == "__main__": unittest.main()
