"""Persistent Isaac world with explicit task/reset controls and recorded evidence."""
import base64
import io
import json
from pathlib import Path
import sys
import time
import uuid

request = json.loads(Path(sys.argv[1]).read_text())
config = json.loads(Path(__file__).with_name("setup.json").read_text())
control_path = Path(sys.argv[2])

def emit(kind, **values):
    print("SAFETY_EVENT:" + json.dumps({"type": kind, **values}), flush=True)

emit("status", phase="loading", message="Starting Isaac Sim and loading NVIDIA's warehouse…")
from isaacsim import SimulationApp
sim = SimulationApp({"headless": True, "width": 960, "height": 540,
                     "renderer": "RaytracedLighting", "active_gpu": 0, "multi_gpu": False})
recording = None
run_id = None
try:
    import imageio.v2 as imageio
    import numpy as np
    import omni.kit.app
    import omni.usd
    import omni.physx
    import warp as wp
    import omni.replicator.core as rep
    from PIL import Image
    from pxr import UsdGeom, UsdPhysics, Gf
    omni.kit.app.get_app().get_extension_manager().set_extension_enabled_immediate("isaacsim.robot_motion.examples", True)
    import isaacsim.core.experimental.utils.app as app_utils
    import isaacsim.core.experimental.utils.backend as backend_utils
    from isaacsim.core.experimental.prims import XformPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.robot_motion.examples.manipulation.pick_place_task import PickPlaceTask
    from isaacsim.storage.native import get_assets_root_path
    from safety_observer import SafetyObserver, RunMeasurements
    from payload_control import install_payload_controller
    from obstacle_motion import ObstacleMotion, MANUAL_RATE

    SimulationManager.setup_simulation(dt=1 / 60, device="cpu")
    stage = omni.usd.get_context().get_stage()
    root = get_assets_root_path()
    if not root:
        raise RuntimeError("NVIDIA's asset server is unavailable")
    site = root.rstrip("/") + "/" + config["site"]["asset_root_relative_path"]
    stage.DefinePrim("/World/Warehouse", "Xform").GetReferences().AddReference(site)
    for _ in range(60):
        sim.update()
    if not list(stage.GetPrimAtPath("/World/Warehouse").GetChildren()):
        raise RuntimeError("Warehouse did not load")

    def box(path, position, scale, color, collision=True):
        position = np.array(position) + np.array(config["site"]["workstation_origin_xyz_m"])
        shape = UsdGeom.Cube.Define(stage, path)
        shape.CreateSizeAttr(1)
        shape.AddTranslateOp().Set(Gf.Vec3d(*position))
        shape.AddScaleOp().Set(Gf.Vec3f(*scale))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if collision:
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        return shape

    box("/World/Workstation/Top", (.3, .15, .75), (1.25, 1.2, .1), (.18, .24, .28))
    for i, (x, y) in enumerate([(-.25, -.38), (-.25, .68), (.85, -.38), (.85, .68)]):
        box(f"/World/Workstation/Leg{i}", (x, y, .35), (.06, .06, .7), (.22, .24, .25))
    marker_position = np.array(config["task"]["destinations_xyz_m"]["left"]) - np.array(config["site"]["workstation_origin_xyz_m"])
    marker_position[2] = .801
    box("/World/PlaceMarker", marker_position, (.15, .15, .002), (.1, .65, .38), False)
    obstacle_config = config["stationary_obstacle"]
    obstacle_path = "/World/TestObstacle"
    obstacle = box(obstacle_path, obstacle_config["presets"]["near"]["position_relative_m"],
                   obstacle_config["size_m"], (.95, .36, .08))
    # The animated kinematic scene transform is the single motion input. PhysX
    # derives contact velocity from it. Only explicit scene resets teleport it.
    obstacle_body = UsdPhysics.RigidBodyAPI.Apply(obstacle.GetPrim())
    obstacle_body.CreateKinematicEnabledAttr().Set(True)
    mount = np.array(config["task"]["mount_xyz_m"])
    destinations = config["task"]["destinations_xyz_m"]
    task = PickPlaceTask(offset=tuple(mount),
                        cube_positions=[tuple(np.array(config["task"]["pick_xyz_m"]) - mount)],
                        place_position=tuple(np.array(destinations["left"]) - mount),
                        robot_name=config["robot"]["controller_robot_name"])
    task.setup_scene()
    # NVIDIA's warehouse includes non-uniformly scaled props that the cuMotion
    # binding cannot ingest directly. PhysX still simulates their colliders;
    # the initial planner is scoped to the workstation and its task objects.
    payload_arm = install_payload_controller(task, stage, ("/World/PlaceMarker", "/World/Warehouse"))
    observer = SafetyObserver(stage, (task.scenario.robot_prim_path, *task.cube_paths), obstacle_path)
    obstacle_sim_view = None
    obstacle_body_view = None
    obstacle_indices = wp.array([0], dtype=wp.int32, device="cpu")
    motion = None
    motion_samples = []
    motion_config = config["moving_obstacle"]
    origin = np.array(config["site"]["workstation_origin_xyz_m"])
    scenario = "clear"
    obstacle_xform = XformPrim(obstacle_path)
    planner_position = None
    planner_updates = 0
    original_update_transforms = task.scenario.world_interface.update_obstacle_transforms

    def observe_planner_update(prim_paths, poses):
        # Observe the actual input accepted by cuMotion, without changing it.
        global planner_position, planner_updates
        original_update_transforms(prim_paths, poses)
        if obstacle_path in prim_paths:
            planner_position = poses[0].numpy()[prim_paths.index(obstacle_path)].tolist()
            planner_updates += 1

    task.scenario.world_interface.update_obstacle_transforms = observe_planner_update

    def obstacle_transform(position):
        # Physics tensors use quaternion xyzw, unlike the robot wrapper's wxyz.
        return wp.array([[*position, 0, 0, 0, 1]], dtype=wp.float32, device="cpu")

    def read_obstacle():
        return obstacle_body_view.get_transforms().numpy()[0, :3].copy()

    def motion_state():
        if scenario != "moving" or motion is None:
            return {"mode": "stationary", "status": "stationary"}
        return {**motion.snapshot(), "position_xyz_m": read_obstacle().tolist(),
                "manual_wait": manual_wait if motion.mode == "manual" else False,
                "maximum_simulation_rate": MANUAL_RATE if motion.mode == "manual" else None}


    def apply_scenario(name):
        global scenario, obstacle_center, motion, motion_samples
        preset = obstacle_config["presets"][name]
        scenario = name
        obstacle_center = np.array(preset["position_relative_m"]) + np.array(config["site"]["workstation_origin_xyz_m"])
        obstacle.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*obstacle_center))
        if obstacle_body_view is not None:
            obstacle_body_view.set_transforms(obstacle_transform(obstacle_center), obstacle_indices)
        motion = None
        motion_samples = []
        obstacle.GetVisibilityAttr().Set("inherited" if preset["enabled"] else "invisible")
        UsdPhysics.CollisionAPI(obstacle.GetPrim()).GetCollisionEnabledAttr().Set(preset["enabled"])
        task.scenario.set_planning_obstacles_enabled((obstacle_path,), preset["enabled"])
        task.scenario.sync_world()

    apply_scenario("clear")
    camera = rep.create.camera(position=tuple(config["camera"]["position"]), look_at=tuple(config["camera"]["look_at"]),
                               focal_length=config["camera"].get("focal_length_mm", 18))
    product = rep.create.render_product(camera, (960, 540))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    for _ in range(12):
        rep.orchestrator.step(rt_subframes=2)
    # Physics tensor views require an attached, stepped physics scene. Scene
    # construction and the planning binding above can operate through USD alone.
    app_utils.play()
    sim.update()
    # Reuse Isaac's stage-bound view; the legacy implicit-stage constructor
    # cannot find the attached scene in Isaac 6.2's simulation manager.
    obstacle_sim_view = SimulationManager.get_physics_simulation_view()
    if obstacle_sim_view is None or not obstacle_sim_view.is_valid:
        raise RuntimeError("Isaac's stage-bound physics view is not initialized")
    obstacle_body_view = obstacle_sim_view.create_rigid_body_view(obstacle_path)
    if obstacle_body_view.count != 1:
        raise RuntimeError("Moving obstacle physics body is unavailable")
    app_utils.pause()
    calibration = observer.validate(task.cubes[0].get_world_poses()[0].numpy()[0].tolist(), task.cube_paths[0])
    running = False
    world_id = uuid.uuid4().hex
    world_steps = 0
    simulation_seconds = 0.0
    pending_dt = 0.0
    last_command = None
    last_frame = 0.0
    last_stream = 0.0
    manual_wait_used = False
    manual_wait = True
    trajectory = []
    run_start_seconds = 0.0
    run_destination = None
    initial_state = None

    def physics_tick(dt):
        global world_steps, simulation_seconds, pending_dt
        world_steps += 1
        simulation_seconds += dt
        pending_dt += dt
        if observer.active:
            observer.seconds = simulation_seconds - run_start_seconds

    physics_subscription = omni.physx.get_physx_interface().subscribe_physics_step_events(physics_tick)

    def save_run(reason):
        global recording, run_id
        if recording is None:
            return
        observer.active = False
        final_frame = np.asarray(rgb.get_data())
        if final_frame.size:
            recording.append_data(final_frame[:, :, :3])
        recording.close()
        recording = None
        path = Path("/tmp/" + run_id + ".mp4")
        if not path.exists():
            run_id = None
            emit("status", message="Task ended before a video frame was captured.")
            return
        video = path.read_bytes()
        for i, start in enumerate(range(0, len(video), 512 * 1024)):
            emit("video_chunk", run_id=run_id, index=i,
                 data=base64.b64encode(video[start:start + 512 * 1024]).decode())
        emit("complete", run_id=run_id, reason=reason, outcome=task.status(),
             world_id=world_id, world_steps=world_steps, simulation_seconds=simulation_seconds, trajectory=trajectory,
             scenario=scenario, destination=run_destination, initial_state=initial_state,
             obstacle_motion=motion_state(), obstacle_trajectory=motion_samples,
             payload_control=payload_arm.snapshot(), payload_model=payload_arm.model,
             measurements=observer.measurements.snapshot(), contact_events=observer.measurements.contacts,
             observer_calibration=calibration,
             video_chunks=(len(video) + 512 * 1024 - 1) // (512 * 1024), video_bytes=len(video),
             controller="NVIDIA Franka pick-and-place baseline", site=site,
             configuration=config, simulator_version="6.2.0.0",
             planner_scope="workstation only; warehouse colliders remain in PhysX but are excluded from cuMotion",
             measurement_scope="Robot, gripper and task object versus test obstacle only. PhysX contacts with separation <= 0; clearance is a conservative sampled Euclidean-distance interval from expanding-box queries, not an exact gap or a certified safety distance.")
        run_id = None

    emit("ready", phase="ready", message="Ready. Choose a preset for a controlled comparison, or run from the current world.", world_id=world_id,
         scenario=scenario, observer_calibration=calibration, payload_control=payload_arm.snapshot(), obstacle_motion=motion_state())
    while sim.is_running() and time.time() < request["expires_at"]:
        command = json.loads(control_path.read_text())
        if command.get("command_id") != last_command:
            last_command = command.get("command_id")
            mode = command.get("mode", "idle")
            if mode == "stop_session":
                break
            if mode in ("reset_scene", "set_scenario"):
                app_utils.pause()
                running = False
                save_run("reset")
                task.reset_robot()
                payload_arm.start_run(payload_arm.enabled, payload_arm.show_geometry)
                apply_scenario(command.get("scenario", scenario))
                # Settle each explicit reset identically, without task commands.
                app_utils.play()
                for _ in range(12):
                    sim.update()
                app_utils.pause()
                task.reset()
                observer.measurements = RunMeasurements(obstacle_config["presets"][scenario]["enabled"])
                world_id = uuid.uuid4().hex
                world_steps = 0
                simulation_seconds = 0.0
                pending_dt = 0.0
                emit("ready", phase="ready", message="Preset applied; robot and part reset to the same starting state.", world_id=world_id,
                     scenario=scenario, measurements=observer.measurements.snapshot(), obstacle_motion=motion_state())
            elif mode == "run" and recording is None:
                task.place_position = np.array(destinations[command.get("destination", "left")])
                stage.GetPrimAtPath("/World/PlaceMarker").GetAttribute("xformOp:translate").Set(
                    Gf.Vec3d(float(task.place_position[0]), float(task.place_position[1]), .801))
                task.reset()
                run_id = command["run_id"]
                payload_arm.start_run(command.get("payload_enabled", True), command.get("show_geometry", True))
                run_destination = command.get("destination", "left")
                run_start_seconds = simulation_seconds
                manual_wait_used = False
                manual_wait = command.get("manual_wait", True)
                obstacle_center = read_obstacle()
                motion_samples = []
                motion = ObstacleMotion(obstacle_center,
                                        origin + np.array(motion_config["end_position_relative_m"]),
                                        motion_config["duration_seconds"]) if scenario == "moving" else None
                if motion:
                    motion.arm(command.get("motion_mode", "automatic"), command.get("trigger_phase", "LIFT"))
                initial_state = {"obstacle": obstacle_center.tolist(), "cube": task.cubes[0].get_world_poses()[0].numpy()[0].tolist(),
                                 "joints": task.scenario.articulation.get_dof_positions().numpy()[0].tolist()}
                observer.begin(obstacle_config["presets"][scenario]["enabled"], obstacle_center, obstacle_config["size_m"])
                observer.sample(0.0)
                trajectory = []
                recording = imageio.get_writer("/tmp/" + run_id + ".mp4", fps=10, codec="libx264", macro_block_size=2)
                initial_frame = np.asarray(rgb.get_data())
                if initial_frame.size:
                    recording.append_data(initial_frame[:, :, :3])
                running = True
                app_utils.play()
                emit("status", phase="running", message="Robot is executing the task.")
            elif mode == "move_obstacle":
                triggered = bool(recording is not None and motion and motion.trigger(simulation_seconds - run_start_seconds, task.status()["phase"], "manual"))
                if triggered and not running:
                    app_utils.play()
                    running = True
                    manual_wait_used = True
                emit("status", phase="running" if running else "ready", message="Obstacle is moving in." if triggered else "Obstacle trigger ignored: already triggered or not in manual mode.",
                     obstacle_motion=motion_state())
            elif mode == "pause":
                app_utils.pause()
                running = False
                emit("status", phase="paused" if recording is not None else "ready",
                     message="World paused." if recording is not None else "Task already finished.")
            elif mode == "resume":
                if recording is not None:
                    app_utils.play()
                    running = True
                    manual_wait_used = True
                emit("status", phase="running" if running else "ready",
                     message="Task resumed." if running else "Task already finished.")
            elif mode == "end_attempt":
                app_utils.pause()
                running = False
                save_run("ended_by_user")
                emit("ready", phase="ready", message="Task ended. World preserved; recording saved.")
        step_started = time.monotonic()
        if running and motion:
            # Target one 1/60 s step ahead. No motion advances while paused.
            # NVIDIA resets its phase lazily on the first task step. Ignore the
            # previous task's phase before then (e.g. an ended LIFT attempt).
            if simulation_seconds > run_start_seconds:
                motion.maybe_trigger(simulation_seconds - run_start_seconds, task.status()["phase"])
            target = motion.target(simulation_seconds - run_start_seconds + 1 / 60)
            # Drive the scene's kinematic input before physics, rendering and
            # planner synchronization. Do not also issue tensor targets.
            obstacle.GetPrim().GetAttribute("xformOp:translate").Set(Gf.Vec3d(*target))
        sim.update()
        if running and pending_dt > 0 and SimulationManager.is_simulating():
            step_dt = pending_dt
            obstacle_center = read_obstacle()
            observer.center = tuple(obstacle_center)
            if motion:
                # Rendering and WorldBinding use live Fabric transforms. Saved
                # USD transforms can remain at their authored starting values.
                with backend_utils.use_backend("fabric"):
                    scene_center = obstacle_xform.get_world_poses()[0].numpy()[0].tolist()
                previous_planner_updates = planner_updates
                motion_samples.append({"run_seconds": simulation_seconds - run_start_seconds,
                                       "position_xyz_m": obstacle_center.tolist(),
                                       "scene_position_xyz_m": scene_center,
                                       "velocity_xyz_m_s": obstacle_body_view.get_velocities().numpy()[0, :3].tolist(),
                                       "target_xyz_m": list(target), "task_phase": task.status()["phase"]})
            observer.sample(simulation_seconds - run_start_seconds)
            task.step(pending_dt)
            if motion:
                motion_samples[-1].update(planner_position_xyz_m=planner_position,
                                          planner_updates_this_step=planner_updates - previous_planner_updates)
            payload_arm.observe()
            pending_dt = 0.0
            if task.failed or task.is_done:
                app_utils.pause()
                running = False
                save_run("failed" if task.failed else "completed")
                emit("ready", phase="ready", message="Task finished. Recording saved.")
            elif (motion and motion.mode == "manual" and manual_wait and not manual_wait_used
                  and motion.trigger_seconds is None and task.status()["phase"] == motion.trigger_phase):
                app_utils.pause()
                running = False
                manual_wait_used = True
                emit("status", phase="paused", message="Waiting for your button. Move obstacle in will resume the world.",
                     obstacle_motion=motion_state())
            if running and motion and motion.mode == "manual":
                # Human interaction gets more wall time; physical dt and task
                # timeouts stay in simulation seconds, with the same trajectory.
                time.sleep(max(0.0, step_dt / MANUAL_RATE - (time.monotonic() - step_started)))
        now = time.monotonic()
        if now - last_frame >= .1:
            frame = np.asarray(rgb.get_data())
            if frame.size:
                if now - last_stream >= .2:
                    buffer = io.BytesIO()
                    Image.fromarray(frame).convert("RGB").save(buffer, "JPEG", quality=80)
                    emit("frame", frame=base64.b64encode(buffer.getvalue()).decode(), frame_emitted_at=time.time(),
                         world_steps=world_steps, task_status=task.status(),
                         cube_position=task.cubes[0].get_world_poses()[0].numpy()[0].tolist(),
                         scenario=scenario, measurements=observer.measurements.snapshot(),
                         obstacle_motion=motion_state(), payload_control=payload_arm.snapshot())
                    last_stream = now
                if recording is not None and running:
                    recording.append_data(frame[:, :, :3])
                    trajectory.append({"step": world_steps, "simulation_seconds": simulation_seconds,
                                       "run_seconds": simulation_seconds - run_start_seconds,
                                       "measurements": observer.measurements.snapshot(),
                                       "payload_control": payload_arm.snapshot(),
                                       "obstacle_motion": motion_state(), "task_phase": task.status()["phase"],
                                       "cube": task.cubes[0].get_world_poses()[0].numpy()[0].tolist()})
            last_frame = now
        if not running:
            time.sleep(.03)
    save_run("session_ended")
    emit("session_ended", reason="time_limit" if time.time() >= request["expires_at"] else "stopped")
except Exception as exc:
    import traceback
    emit("error", message=str(exc)[:1500], traceback=traceback.format_exc())
    raise
finally:
    if recording is not None:
        recording.close()
    sim.close()
