import math
import unittest
from safety_observer import RunMeasurements, clearance_interval, under


class ObserverTest(unittest.TestCase):
    def test_surface_gap_bounds_for_faces_edges_and_corners(self):
        for gaps in ((.1, 0, 0), (.12, .08, 0), (.1, .1, .1), (.0012, 0, 0)):
            # Independent analytic distance between two axis-aligned boxes.
            actual = math.sqrt(sum(x*x for x in gaps))
            low, high = clearance_interval(lambda d: all(d >= g for g in gaps))
            self.assertLessEqual(low, actual)
            self.assertGreaterEqual(high, actual)
            self.assertLess(max(gaps) - low, .001)

    def test_overlap_and_unobserved_geometry_are_distinct(self):
        self.assertEqual(clearance_interval(lambda d: True), (0, 0))
        with self.assertRaises(RuntimeError):
            clearance_interval(lambda d: False)

    def test_contacts_deduplicate_persistence_and_ignore_positive_separation(self):
        m = RunMeasurements(True)
        pair = ('/World/TestObstacle', '/World/robot/link')
        m.contact(pair, [.001], 0)
        self.assertEqual(m.contact_episodes, 0)
        m.contact(pair, [0, -.001], 1)
        m.contact(pair, [-.002], 2)
        self.assertEqual(m.contact_episodes, 1)
        self.assertEqual(m.contact_points, 3)
        m.contact(pair, [], 3)
        m.contact(pair, [-.001], 4)
        self.assertEqual(m.contact_episodes, 2)
        self.assertEqual(len(m.contacts), 2)

    def test_minima_can_come_from_different_samples(self):
        m = RunMeasurements(True)
        m.sample(.1, (.05, .09))
        m.sample(.2, (.06, .08))
        self.assertEqual(m.snapshot()['minimum_clearance_lower_m'], .05)
        self.assertEqual(m.snapshot()['minimum_clearance_upper_m'], .08)
        self.assertAlmostEqual(m.maximum_sample_gap, .1)
        self.assertIsNone(RunMeasurements(False).snapshot()['minimum_clearance_lower_m'])

    def test_filter_covers_gripper_children_but_not_similar_names(self):
        self.assertTrue(under('/World/robot/finger/collisions/mesh', ('/World/robot',)))
        self.assertFalse(under('/World/robot_extra', ('/World/robot',)))


if __name__ == '__main__':
    unittest.main()
