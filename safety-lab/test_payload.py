import copy
import itertools
import math
import unittest
from payload_control import cube_spheres, extend_world_geometry, placement_bounds, PAYLOAD_MARGIN, PLACEMENT_PATH_MARGIN


class PayloadGeometryTest(unittest.TestCase):
    def test_entire_cube_is_covered_by_circumscribed_cells(self):
        spheres = cube_spheres()
        self.assertEqual(len(spheres), 27)
        # All corners of every partition cell; convex cells are enclosed by
        # their circumspheres, so this verifies more than the outer corners.
        cell = .0515 / 3
        for s in spheres:
            for signs in itertools.product((-1, 1), repeat=3):
                corner = [c + sign*cell/2 for c,sign in zip(s['center'],signs)]
                gap = math.dist(corner,s['center']) - s['radius']
                self.assertAlmostEqual(gap, -PAYLOAD_MARGIN)

    def test_descent_corridor_covers_rotations_and_both_endpoints(self):
        start,target=[.45,.34,1.12],[.45,.35,.8258]
        low,high=placement_bounds(start,target)
        radius=math.sqrt(3)*.0515/2
        for center in (start,target):
            for axis in range(3):
                self.assertLessEqual(low[axis],center[axis]-radius-PLACEMENT_PATH_MARGIN+1e-12)
                self.assertGreaterEqual(high[axis],center[axis]+radius+PLACEMENT_PATH_MARGIN-1e-12)

    def test_payload_does_not_change_self_collision_or_original_config(self):
        original={'world_collision':{'geometry':'arm'},'self_collision':{'geometry':'self'},
                  'geometry':{'arm':{'spheres':{'hand':[{'center':[0,0,0],'radius':.01}]}},
                              'self':{'clone':['arm']}}}
        saved=copy.deepcopy(original)
        result=extend_world_geometry(original,'hand',cube_spheres())
        self.assertEqual(original,saved)
        self.assertEqual(result['geometry']['arm'],saved['geometry']['arm'])
        self.assertEqual(result['self_collision'],saved['self_collision'])
        self.assertEqual(len(result['geometry'][result['world_collision']['geometry']]['spheres']['hand']),28)


if __name__=='__main__':
    unittest.main()
