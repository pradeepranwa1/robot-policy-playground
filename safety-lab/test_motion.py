import unittest
from obstacle_motion import ObstacleMotion


class MotionTest(unittest.TestCase):
    def motion(self, mode="automatic"):
        m = ObstacleMotion((.75, .30, .96), (.45, .30, .96), 2.5)
        m.arm(mode, "LIFT")
        return m

    def test_trigger_is_phase_based_and_once_only(self):
        m = self.motion()
        self.assertFalse(m.maybe_trigger(1, "GRASP"))
        self.assertTrue(m.maybe_trigger(2, "LIFT"))
        self.assertFalse(m.maybe_trigger(3, "LIFT"))
        self.assertEqual(m.trigger_seconds, 2)
        self.assertAlmostEqual(m.target(3.25)[0], .60)
        self.assertEqual(m.target(20), m.end)

    def test_pause_same_simulation_time_preserves_motion(self):
        m = self.motion("manual")
        self.assertFalse(m.maybe_trigger(2, "LIFT"))
        self.assertTrue(m.trigger(3, "APPROACH_PLACE", "manual"))
        pose = m.target(4)
        self.assertEqual(m.target(4), pose)
        self.assertAlmostEqual(m.target(4.5)[0] - pose[0], -.06)

    def test_hold_cannot_be_triggered(self):
        m = self.motion("hold")
        self.assertFalse(m.trigger(3, "LIFT", "manual"))
        self.assertEqual(m.target(30), m.start)

    def test_completed_world_does_not_teleport_on_next_run(self):
        m = ObstacleMotion((.45, .30, .96), (.45, .30, .96), 2.5)
        m.arm("manual", "LIFT")
        self.assertFalse(m.trigger(1, "LIFT", "manual"))
        self.assertEqual(m.snapshot()["status"], "already_at_end")


if __name__ == "__main__":
    unittest.main()
