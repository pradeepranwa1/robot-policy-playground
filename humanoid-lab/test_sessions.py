"""Lifecycle and persistence checks; no cloud resources allocated."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import server
import humanoid_worker as worker
import numpy as np

class WorldTests(unittest.TestCase):
    def test_upstream_success_remains_observable_without_autoreset(self):
        manager=Mock()
        manager.compute.return_value=np.array([True,False])
        worker.preserve_world(manager)
        self.assertEqual(manager.compute().tolist(),[False,False])
        # Upstream compute still runs so its individual term buffers are updated.

    def test_idle_expiry_and_repeated_commands_do_not_reset_world(self):
        playground=worker.Playground.__new__(worker.Playground)
        playground.request={'expires_at':1900}
        playground.control_path='unused'
        playground.reset=Mock(); playground.run=Mock(); playground.state=lambda:{}
        now=[1000]
        commands=iter([
            {'mode':'reset_scene','reset':{'reset_id':'world-one'}},
            {'mode':'reset_scene','reset':{'reset_id':'world-one'}},
            {'mode':'run','attempt':{'run_id':'first'}},
            {'mode':'run','attempt':{'run_id':'first'}},
            {'mode':'run','attempt':{'run_id':'second'}},
        ])
        def command(_):
            try: return next(commands)
            except StopIteration: now[0]=1900; return {'mode':'idle'}
        with patch.object(worker,'control',command),patch.object(worker.time,'time',lambda:now[0]),patch.object(worker.time,'sleep'),patch.object(worker,'emit') as emit:
            playground.serve()
        self.assertEqual(playground.reset.call_count,1)
        self.assertEqual(playground.run.call_count,2)
        self.assertEqual(playground.request['expires_at'],1900)
        self.assertEqual(emit.call_args.args[0]['reason'],'time_limit')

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
