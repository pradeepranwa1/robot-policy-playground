"""Add a measured, gripper-relative payload to cuMotion's robot geometry."""
import copy
import hashlib
import itertools
import math
from pathlib import Path

HELD_PHASES = frozenset(("LIFT", "APPROACH_PLACE"))
PAYLOAD_MARGIN = .01
PLACEMENT_PATH_MARGIN = .06


def cube_spheres(side=.0515, divisions=3, margin=PAYLOAD_MARGIN):
    """Cover every cell of a cube with its circumsphere plus a small margin."""
    if side <= 0 or divisions < 1 or margin < 0:
        raise ValueError("Invalid payload geometry")
    cell = side / divisions
    radius = math.sqrt(3) * cell / 2 + margin
    coords = [-side / 2 + cell * (i + .5) for i in range(divisions)]
    return [{"center": list(p), "radius": radius} for p in itertools.product(coords, repeat=3)]


def placement_bounds(start, target, side=.0515, margin=PLACEMENT_PATH_MARGIN):
    # A circumscribed ball covers the cube for every possible orientation.
    radius = math.sqrt(3) * side / 2 + margin
    return ([min(a,b)-radius for a,b in zip(start,target)],
            [max(a,b)+radius for a,b in zip(start,target)])


def extend_world_geometry(description, frame, spheres):
    """Leave self-collision geometry intact; append payload to world geometry."""
    result = copy.deepcopy(description)
    source = result["world_collision"]["geometry"]
    target = "safety_lab_payload_world"
    geometry = copy.deepcopy(result["geometry"][source])
    geometry.setdefault("spheres", {}).setdefault(frame, []).extend(copy.deepcopy(spheres))
    result["geometry"][target] = geometry
    result["world_collision"]["geometry"] = target
    return result


def rotation(quaternion):
    import numpy as np
    w, x, y, z = quaternion
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def install_payload_controller(task, stage, exclude_prim_paths):
    """Inject one arm-controller adapter during this single-threaded setup.

    NVIDIA's task has no arm factory argument. Restore its module global
    immediately after initialize; do not modify the installed package.
    """
    import numpy as np
    import yaml
    import isaacsim.robot_motion.experimental.motion_generation as mg
    from isaacsim.robot_motion.cumotion import load_cumotion_robot
    from isaacsim.robot_motion.examples.manipulation import pick_place_task as task_module
    from pxr import UsdGeom, Gf
    from safety_observer import under
    original = task_module.RmpFlowController
    adapters = []

    class PayloadArm(mg.BaseController):
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.normal = original(**kwargs)
            self.payload = None
            self.selected = self.normal
            self.enabled = True
            self.show_geometry = True
            self.spheres = []
            self.model = None
            self.max_corner_exposure = 0.0
            self.active_samples = 0
            self.activations = []
            self.corridor_active = False
            self.corridor = None
            self.corridor_checks = 0
            self.placement_curves = UsdGeom.BasisCurves.Define(stage, "/World/PayloadPlacementCorridor")
            self.placement_curves.CreateTypeAttr("linear")
            self.placement_curves.CreateWrapAttr("nonperiodic")
            self.placement_curves.CreateDisplayColorAttr([Gf.Vec3f(.4, 1, .2)])
            self.placement_curves.CreateWidthsAttr([.0012])
            self.placement_curves.SetWidthsInterpolation("constant")
            self.placement_curves.CreateVisibilityAttr("invisible")
            self.curves = UsdGeom.BasisCurves.Define(stage, task.scenario.robot_prim_path + "/panda_hand/PayloadEnvelope")
            self.curves.CreateTypeAttr("linear")
            self.curves.CreateWrapAttr("periodic")
            self.curves.CreateDisplayColorAttr([Gf.Vec3f(.05, 1, .9)])
            self.curves.CreateWidthsAttr([.00065])
            self.curves.SetWidthsInterpolation("constant")
            self.curves.CreateVisibilityAttr("invisible")

        def start_run(self, enabled, show_geometry=True):
            self.enabled = enabled
            self.show_geometry = show_geometry
            self.payload = None
            self.selected = self.normal
            self.spheres = []
            self.model = None
            self.max_corner_exposure = 0.0
            self.active_samples = 0
            self.activations = []
            self.corridor_active = False
            self.corridor = None
            self.corridor_checks = 0
            self.placement_curves.GetVisibilityAttr().Set("invisible")
            self.curves.GetVisibilityAttr().Set("invisible")

        def capture_payload(self):
            hand_p, hand_q = task.scenario.read_tool_pose()
            cube_p, cube_q = task.cubes[0].get_world_poses()
            hand_p, hand_q = hand_p[0], hand_q[0]
            cube_p, cube_q = cube_p.numpy()[0], cube_q.numpy()[0]
            hand_r, cube_r = rotation(hand_q), rotation(cube_q)
            self.spheres = cube_spheres()
            for sphere in self.spheres:
                sphere["center"] = (hand_r.T @ (cube_p + cube_r @ sphere["center"] - hand_p)).tolist()
            base = self.kwargs["cumotion_robot"]
            config = yaml.safe_load((base.directory / "robot.xrdf").read_text())
            config = extend_world_geometry(config, self.kwargs["tool_frame"], self.spheres)
            text = yaml.safe_dump(config, sort_keys=False)
            directory = Path("/tmp/safety-payload-robot")
            directory.mkdir(exist_ok=True)
            for name in ("robot.urdf", "rmp_flow.yaml"):
                (directory / name).write_bytes((base.directory / name).read_bytes())
            (directory / "robot.xrdf").write_text(text)
            robot = load_cumotion_robot(directory)
            self.payload = original(**{**self.kwargs, "cumotion_robot": robot})
            self.model = {"sha256": hashlib.sha256(text.encode()).hexdigest(),
                          "frame": self.kwargs["tool_frame"], "spheres": copy.deepcopy(self.spheres),
                          "cube_side_m": .0515, "coverage_margin_m": PAYLOAD_MARGIN,
                          "captured_cube_position": cube_p.tolist(),
                          "method": "27 circumscribed cells in measured gripper frame; world-collision geometry only"}
            points = []
            for sphere in self.spheres:
                for axis in range(3):
                    for i in range(24):
                        p = list(sphere["center"])
                        p[(axis+1) % 3] += sphere["radius"] * math.cos(i*math.tau/24)
                        p[(axis+2) % 3] += sphere["radius"] * math.sin(i*math.tau/24)
                        points.append(Gf.Vec3f(*p))
            self.curves.CreatePointsAttr(points)
            self.curves.CreateCurveVertexCountsAttr([24] * (len(self.spheres) * 3))

        def begin_placement(self):
            start = task.cubes[0].get_world_poses()[0].numpy()[0].tolist()
            low, high = placement_bounds(start, task.place_position.tolist())
            self.corridor = {"minimum_m": low, "maximum_m": high,
                             "path_margin_m": PLACEMENT_PATH_MARGIN,
                             "allowed_support": "/World/Workstation/Top",
                             "policy": "Validate the entire payload descent corridor; preserve original arm avoidance; permit tabletop support only"}
            self.corridor_active = True
            self.check_placement()
            points = []
            for axis in range(3):
                other = [i for i in range(3) if i != axis]
                for bits in itertools.product((0,1), repeat=2):
                    a = low.copy()
                    for index,bit in zip(other,bits):
                        a[index] = high[index] if bit else low[index]
                    b = a.copy()
                    b[axis] = high[axis]
                    points.extend((Gf.Vec3f(*a),Gf.Vec3f(*b)))
            self.placement_curves.CreatePointsAttr(points)
            self.placement_curves.CreateCurveVertexCountsAttr([2] * 12)

        def check_placement(self):
            import carb
            import omni.physx
            low, high = np.array(self.corridor["minimum_m"]), np.array(self.corridor["maximum_m"])
            ignored = (task.scenario.robot_prim_path, *task.cube_paths, self.corridor["allowed_support"])
            blocking = []

            def hit(result):
                paths = (str(result.rigid_body), str(result.collision))
                if not any(under(path, ignored) for path in paths):
                    blocking.append(paths[1])
                    return False
                return True

            omni.physx.get_physx_scene_query_interface().overlap_box(
                carb.Float3(*((high-low)/2).tolist()), carb.Float3(*((high+low)/2).tolist()),
                carb.Float4(0,0,0,1), hit, False)
            self.corridor_checks += 1
            if blocking:
                raise RuntimeError("Payload placement corridor is blocked by " + blocking[0])
            cp, cq = task.cubes[0].get_world_poses()
            cr = rotation(cq.numpy()[0])
            for corner in itertools.product((-.0515/2, .0515/2), repeat=3):
                point = cp.numpy()[0] + cr @ corner
                if np.any(point < low) or np.any(point > high):
                    raise RuntimeError("Carried part left the checked placement corridor")

        def reset(self, estimated_state, setpoint_state, t, **kwargs):
            phase = task.controller.phase.name
            self.corridor_active = False
            if self.enabled and phase == "DESCEND_PLACE":
                self.begin_placement()
            if self.enabled and phase in HELD_PHASES:
                if self.payload is None:
                    self.capture_payload()
                    self.activations.append({"phase": phase, "controller_time": t})
                self.selected = self.payload
            else:
                self.selected = self.normal
            self.curves.GetVisibilityAttr().Set("inherited" if self.show_geometry and self.selected is self.payload and self.payload else "invisible")
            self.placement_curves.GetVisibilityAttr().Set("inherited" if self.show_geometry and self.corridor_active else "invisible")
            return self.selected.reset(estimated_state, setpoint_state, t, **kwargs)

        def forward(self, estimated_state, setpoint_state, t, **kwargs):
            if self.corridor_active:
                self.check_placement()
            return self.selected.forward(estimated_state, setpoint_state, t, **kwargs)

        def observe(self):
            if self.payload is None or self.selected is not self.payload:
                return
            self.active_samples += 1
            # Check observed corners for slipping outside the captured envelope.
            # This diagnostic is not a continuous coverage guarantee.
            hp, hq = task.scenario.read_tool_pose()
            cp, cq = task.cubes[0].get_world_poses()
            hr, cr = rotation(hq[0]), rotation(cq.numpy()[0])
            centers = np.array([s["center"] for s in self.spheres])
            radii = np.array([s["radius"] for s in self.spheres])
            for corner in itertools.product((-.0515/2, .0515/2), repeat=3):
                point = hr.T @ (cp.numpy()[0] + cr @ corner - hp[0])
                exposure = float(np.min(np.linalg.norm(centers-point, axis=1)-radii))
                self.max_corner_exposure = max(self.max_corner_exposure, exposure)

        def snapshot(self):
            return {"revision": "support-aware-v3", "enabled": self.enabled, "active": self.payload is not None and self.selected is self.payload,
                    "overlay": self.show_geometry, "sphere_count": len(self.spheres),
                    "active_samples": self.active_samples, "maximum_observed_corner_exposure_m": self.max_corner_exposure,
                    "placement_checked": self.corridor_active, "placement_checks": self.corridor_checks,
                    "placement_corridor": self.corridor,
                    "activations": self.activations}

    def factory(**kwargs):
        arm = PayloadArm(**kwargs)
        adapters.append(arm)
        return arm

    task_module.RmpFlowController = factory
    try:
        task.initialize(exclude_prim_paths=exclude_prim_paths)
    finally:
        task_module.RmpFlowController = original
    if len(adapters) != 1:
        raise RuntimeError("Unexpected NVIDIA arm-controller construction")
    return adapters[0]
