"""Independent PhysX observations. No robot-control commands live here."""
import math


def under(path, roots):
    return any(path == root or path.startswith(root + "/") for root in roots)


def clearance_interval(overlaps, maximum=2.0, tolerance=.001):
    """Bound surface distance by uniformly expanding an axis-aligned box.

    The first overlap is L-infinity distance d. Euclidean surface distance is
    in [d, sqrt(3)*d]. Binary search returns an enclosing interval, not an
    exact Euclidean distance. Only sampled poses are covered.
    """
    if overlaps(0):
        return 0.0, 0.0
    if not overlaps(maximum):
        raise RuntimeError("Monitored bodies are outside the clearance query range")
    low, high = 0.0, maximum
    while high - low > tolerance:
        middle = (low + high) / 2
        if overlaps(middle):
            high = middle
        else:
            low = middle
    return low, math.sqrt(3) * high


class RunMeasurements:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.samples = 0
        self.minimum_lower = None
        self.minimum_upper = None
        self.last_seconds = 0.0
        self.maximum_sample_gap = 0.0
        self.contact_episodes = 0
        self.contact_frames = 0
        self.contact_points = 0
        self.active_pairs = set()
        self.contacts = []

    def sample(self, seconds, interval=None):
        self.maximum_sample_gap = max(self.maximum_sample_gap, seconds - self.last_seconds)
        self.last_seconds = seconds
        self.samples += 1
        if interval is not None:
            lo, hi = interval
            self.minimum_lower = lo if self.minimum_lower is None else min(lo, self.minimum_lower)
            self.minimum_upper = hi if self.minimum_upper is None else min(hi, self.minimum_upper)

    def contact(self, pair, separations, seconds):
        # PhysX also reports anticipatory contacts with positive separation.
        # Count touching/penetrating points only; retain no-contact as distinct.
        touching = [s for s in separations if s <= 0]
        if not touching:
            self.active_pairs.discard(pair)
            return
        self.contact_frames += 1
        self.contact_points += len(touching)
        if pair not in self.active_pairs:
            self.contact_episodes += 1
            if len(self.contacts) < 100:
                self.contacts.append({"pair": pair, "simulation_seconds": seconds,
                                      "separation_m": min(touching)})
        self.active_pairs.add(pair)

    def snapshot(self):
        return {"elapsed_simulation_seconds": self.last_seconds,
                "minimum_clearance_lower_m": self.minimum_lower,
                "minimum_clearance_upper_m": self.minimum_upper,
                "clearance_samples": self.samples if self.enabled else 0,
                "maximum_sample_gap_seconds": self.maximum_sample_gap,
                "obstacle_contact_episodes": self.contact_episodes,
                "obstacle_contact_pair_frames": self.contact_frames,
                "obstacle_contact_points": self.contact_points,
                "obstacle_present": self.enabled}


class SafetyObserver:
    def __init__(self, stage, roots, obstacle_path):
        import omni.physx
        from pxr import UsdPhysics, PhysxSchema
        self.roots = tuple(roots)
        self.obstacle_path = obstacle_path
        self.query = omni.physx.get_physx_scene_query_interface()
        self.measurements = RunMeasurements()
        self.active = False
        self.seconds = 0.0
        self.reported_contacts = 0
        self.body_paths = []
        for prim in stage.Traverse():
            if under(str(prim.GetPath()), self.roots) and (
                prim.HasAPI(UsdPhysics.RigidBodyAPI) or prim.HasAPI(UsdPhysics.ArticulationRootAPI)
            ):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr().Set(0)
                self.body_paths.append(str(prim.GetPath()))
        if not self.body_paths:
            raise RuntimeError("No robot/part bodies were instrumented")
        self.subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(self._contacts)

    def _contacts(self, headers, data):
        from pxr import PhysicsSchemaTools
        for header in headers:
            actors = tuple(str(PhysicsSchemaTools.intToSdfPath(p)) for p in (header.actor0, header.actor1))
            colliders = tuple(str(PhysicsSchemaTools.intToSdfPath(p)) for p in (header.collider0, header.collider1))
            monitored = any(under(p, self.roots) for p in actors + colliders)
            if monitored:
                self.reported_contacts += int(header.num_contact_data)
            if not (self.active and self.measurements.enabled and monitored and
                    any(under(p, (self.obstacle_path,)) for p in actors + colliders)):
                continue
            offset = header.contact_data_offset
            separations = [float(data[i].separation) for i in range(offset, offset + header.num_contact_data)]
            self.measurements.contact(tuple(sorted(colliders)), separations, self.seconds)

    def overlaps(self, center, half_extents, margin, roots=None):
        import carb
        found = False

        def hit(result):
            nonlocal found
            if under(str(result.rigid_body), roots or self.roots) or under(str(result.collision), roots or self.roots):
                found = True
                return False
            return True

        self.query.overlap_box(carb.Float3(*(float(v + margin) for v in half_extents)),
                               carb.Float3(*(float(v) for v in center)), carb.Float4(0, 0, 0, 1), hit, False)
        return found

    def begin(self, enabled, center, size):
        self.measurements = RunMeasurements(enabled)
        self.center = tuple(center)
        self.half_extents = tuple(v / 2 for v in size)
        self.seconds = 0.0
        self.active = True

    def sample(self, seconds):
        self.seconds = seconds
        interval = clearance_interval(lambda margin: self.overlaps(self.center, self.half_extents, margin)) if self.measurements.enabled else None
        self.measurements.sample(seconds, interval)

    def validate(self, cube_position, cube_path):
        # Check a real body is discoverable and a known 10 cm gap is bounded.
        half = (.01, .01, .01)
        roots = (cube_path,)
        if not self.overlaps(cube_position, half, 0, roots):
            raise RuntimeError("Clearance observer cannot see the task object")
        center = list(cube_position)
        center[2] += .0515 / 2 + .01 + .1
        lo, hi = clearance_interval(lambda m: self.overlaps(center, half, m, roots))
        if not (.095 <= lo <= .105 and hi >= .1):
            raise RuntimeError(f"Clearance calibration failed: {lo}, {hi}")
        if self.reported_contacts == 0:
            raise RuntimeError("Contact observer received no calibration contacts")
        return {"known_gap_m": .1, "measured_interval_m": [lo, hi],
                "physx_contact_points_received": self.reported_contacts,
                "instrumented_bodies": self.body_paths,
                "passed": True}
