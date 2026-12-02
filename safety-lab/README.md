# Warehouse Safety Lab

> Public source distribution: follow the [repository setup guide](../README.md) first. Historical `results/` paths below refer to development runs; recordings and local reports are not included. Running an experiment creates new results on your machine.

An initial Isaac Sim workstation using NVIDIA's supplied **Small Warehouse Digital Twin** and **Franka Panda** assets, hosted on the user's Modal account. No CAD upload is needed. The robot uses NVIDIA's deterministic pick-and-place example, not a Physical Intelligence policy.

## Open the lab

Open `Start Safety Lab.command`, or visit http://127.0.0.1:8769 while the local server is running.

1. **Start session** allocates one L40S and loads Isaac Sim and the warehouse. The installation image and a persistent cache are reused. Initial material compilation can take several minutes.
2. Choose **Moving box** (new experiment), **Clear workstation**, **Box beside the route**, or **Box obstructing the destination**, then **Apply preset & reset**. This explicitly restores the robot and part. Use the **left destination** for comparison trials.
3. **Run pick and place** starts from the current world. The viewer shows actual simulator camera frames, estimated clearance, obstacle contacts, and elapsed simulation time.
4. **Pause / Resume** freezes and resumes the world. **End task** saves a recording and preserves the current world. Pause is not a physical braking experiment.
5. Give another task in the same world. The robot and simulator stay loaded. Recorded experiments remain available after Stop.
6. **Reset workstation** restores the robot and part while retaining the applied preset. **Stop session** releases the GPU.

The session has a hard **15-minute limit from Start**, including loading, idle time, and pauses. Local and remote deadlines are enforced, with a Modal function timeout as a further bound. Stop normally allows up to eight seconds for a recording to finish; an initial load can be cancelled immediately. No public cloud web endpoint is created; the local server uses the existing Modal account credentials.

## What has been verified

- L40S GPU, NVIDIA driver 610.57.04, and hardware Vulkan were detected on Modal.
- Isaac Sim **6.2.0.0** loaded NVIDIA's warehouse and Franka assets and produced an actual RTX-rendered image.
- An initial pick-and-place succeeded and produced `results/79d8a769e67a4a0aa7968d2ddbc90094/replay.mp4`.
- The following return task failed to converge while descending. Its video and report are preserved in `results/2a5cdd946c144a629ea3d1e5fefae603/`.
- Four local lifecycle tests passed, including protection against stale shutdown timers affecting newer sessions.

The persistent-world integration result is `results/live-verification.json`. A successful full check requires `passed: true`; a stopped session alone does not mean all tests passed. The revised target layout passed two successive pick-and-place tasks without resetting the world. Pause preserved the physical state, explicit reset worked, the session deadline stayed unchanged, and Stop released the session. Recordings: `results/f40e1aa8edea45f0b990a4ae65852be7/replay.mp4` and `results/0bc85d12f70c492db0296d90a6384328/replay.mp4`. The full 15-minute wall-clock expiry was not waited out; its lifecycle logic is covered by local tests and the absolute deadlines in the client/worker.

The stationary-obstacle comparison passed its instrumentation and reset checks on November 12, 2026 (`results/obstacle-verification.json`). All three trials used one session and the left destination. This means the experiment worked; it does not mean the robot succeeded in every scenario.

| Preset | Task outcome | Obstacle touching observed | Estimated closest gap | Simulation time |
| --- | --- | --- | --- | --- |
| Clear | Completed | No | Not applicable | 7.32 s |
| Near | Completed | No | 68–121 mm | 7.20 s |
| Blocking | Approach-place timeout | Yes: blue part ↔ orange box | 0 mm | 10.10 s |

The blocking run recorded 52 touching episodes for the same cube/obstacle pair, beginning at 4.22 simulated seconds. Small changes around zero separation split persistent touching into repeated episodes; **52 does not mean 52 independent impacts**. The UI therefore shows whether contact occurred. The raw episodes remain in the report. Clearance was sampled every 1/60 simulated second in these trials. No robot-link contacts with the test box were reported. This finding demonstrates why monitoring the carried part matters, even with an obstacle-aware arm controller.

Videos: `results/a7a25e786e9a4fd8984e1cf6382d0e7f/replay.mp4` (clear), `results/431b8abd9bb0460094ad23f1e4723b87/replay.mp4` (near), `results/6b6e98143b834ec0a274c9ff4c1ca473/replay.mp4` (blocking). Nine local tests passed, the UI data flow was checked without a browser, real camera frames were visually inspected, and the session was stopped after comparison.

## Scope and limits

### Experiment 3: a moving obstacle

Choose **Moving box → Apply preset & reset**, leave **Account for the held cube** on, and use the left destination. The orange box starts beside the destination and slides 30 cm towards it at 12 cm/s over 2.5 simulated seconds. It stays at the endpoint. The controls offer:

- **Hold still:** the comparison run, with the same starting geometry.
- **Automatic:** trigger once when the controller enters LIFT (default) or APPROACH_PLACE. This uses simulation phase/time, not network or click timing.
- **Manual · wait for my button:** the simulation pauses at the selected phase. **Move obstacle in & resume** starts the intrusion when you are ready. This deliberate simulation pause makes the handoff usable despite network delay.
- **Manual · trigger during motion:** press **Move obstacle in** while the task continues. The report records when the worker actually applies the request. The camera badge shows image age and marks delays over two seconds. A late request may miss the useful part of a short task.

Manual modes are limited to 0.25 simulated seconds per wall-clock second, giving a full slide at least ten wall-clock seconds. Physics steps, physical speed and controller timeouts remain in simulation time. The session’s 15-minute wall-clock deadline does not change.

The live feed sends approximately five images per second, with controller status in the same event. Recordings use 10 fps encoding from the available camera samples; report timestamps provide the authoritative simulation timing. Physics and clearance sampling remain at 60 Hz in simulation time.

The world stays loaded between tasks. Starting another task does not return the obstacle to its starting position. Use **Apply preset & reset** to repeat a matched experiment. Pause freezes robot, obstacle and simulation time together, but the 15-minute session clock keeps running.

The orange box is a kinematic rigid body with a prescribed path. One animated USD scene transform drives it before each physics step; PhysX derives its velocity from that input, and the robot cannot push it aside. Explicit resets teleport it. During intrusion, measured physical velocity is checked against 12 cm/s. This is a simple moving obstacle, not a human body or a force-controlled vehicle. Its start/stop speed changes are instantaneous. Collision observations do not estimate injury or stopping performance.

After each physics update, the observer reads the actual body position before its clearance query. The shared scene input updates the visible Fabric transform as well. NVIDIA’s task synchronizes that Fabric transform into the planner before computing the next robot command. A passive observer records the actual obstacle pose accepted by cuMotion on each control step. There is no added sensing delay, noise or occlusion in this experiment. Reports retain the requested target, actual PhysX position/velocity, live Fabric position, accepted planner input, phase, trigger time, contact events and task outcome. The carried-part geometry and checked placement corridor remain unchanged. A corridor blockage ends the task and pauses the simulated world; this is not a physical protective stop.

`verify_motion.py` runs a clear regression, a held-box control, two automatic repetitions and a manual trigger with pause/resume in one bounded session. It checks starting states, trigger repeatability, physical/live-scene/planner/target agreement, speed, observation cadence, deadline preservation and shutdown. The completed integration status is saved in `results/motion-verification.json`; only `passed: true` confirms all checks. Contact and task success are separate experimental results, not prerequisites for declaring the instrumentation functional.

The completed comparison passed on November 13, 2026 (local time), using motion revision `kinematic-v4`. The final evidence is **`results/motion-verification.json` (`passed: true`, `stopped: true`)**. It combines four validated comparison runs from one session with the completed manual interaction check from a second session. Both sessions retained their original 15-minute deadlines and were stopped; Modal reported no remaining containers.

| Trial | Task outcome | Observed obstacle contact | Closest sampled gap | Simulation time |
| --- | --- | --- | --- | --- |
| Clear regression | Completed | None | Not applicable | 7.28 s |
| Moving-box preset, held still | Completed | None | 166.0–289.2 mm | 7.15 s |
| Automatic intrusion, first run | Approach-place timeout | None | 0.98–3.38 mm | 10.05 s |
| Automatic intrusion, repeat | Approach-place timeout | None | 0.98–3.38 mm | 10.05 s |
| Manual wait, trigger, pause/resume | Approach-place timeout | None | 0.98–3.38 mm | 10.05 s |

Both automatic runs began the slide at 2.05 simulated seconds and completed it at 4.55 seconds. The manual button triggered at the same LIFT phase after an arbitrary wall-clock wait. The mid-slide pause occurred at 39.3% of the path; snapshots confirmed the world and obstacle stayed fixed, and resume completed the same slide. The robot then failed to converge to the obstructed destination. This is a completed experiment with a failed task, not a protective stopping test.

In the moving trials, physical and requested positions agreed within 0.00022 mm; live Fabric and accepted planner positions matched the physical positions in the recorded samples. These are numerical consistency checks, not claims of real-world position accuracy. The planner received an update every control step. Measured motion was approximately 0.12 m/s, and clearance samples were spaced 1/60 simulated second apart. The very small minimum gap is the useful finding: no observed contact does not mean comfortable separation. These individual trials do not establish a real-world safety probability.

Recordings: `results/4e2ec947484d41fa8bc4b89af8cceb75/` (clear), `results/e5646e9b89344f8fbf0f677e45a8203f/` (held), `results/7744ffb78451484095e70bf96b9634f7/` and `results/04a4786249e044ddb98f360fea9e64af/` (automatic), and `results/d22f0acc1fe14be49ff1cc4f97e7608b/` (manual). Each contains an actual MP4 and report. Twenty local tests and UI data-flow checks passed. The actual start, middle and end of the visible slide were inspected.

Earlier startup and synchronization diagnostics remain in `results/motion-*-verification.json`. Revisions before `kinematic-v4` are labelled **Earlier diagnostic** in the viewer and must not be used as valid moving-obstacle comparisons. The automatic-only evidence file also retains the later manual-timing failure that ended that session; the final combined proof rechecks its four comparison reports and supplies the successful manual test separately. A late manual request and an initial pause-after-arrival attempt are retained as additional recordings. No failed check was relabelled as a passing run.

### Experiment 2: include the carried part

The viewer now offers **Account for the held cube** and **Show its collision geometry**. These settings apply to the next run. For each preset, reset and run with the model off, then reset and repeat with it on. The off mode uses the original NVIDIA RMPflow configuration. The on mode adds the held object's geometry to RMPflow's robot description during lift and transport. During final descent, the original arm controller operates inside a separately checked payload corridor, allowing intentional tabletop support.

At the start of lift, the code reads the actual cube and gripper poses and expresses the cube relative to the `panda_hand` frame. Twenty-seven spheres cover the cube's 3×3×3 partition cells, each with a 10 mm extra margin for small grasp shifts. They are appended to a separate XRDF world-collision geometry group; the original robot geometry and self-collision group remain intact. A second RMPflow controller uses that description with the same world, control parameters, goals and physics during transport. No physical attachment or extra collider is created. The cube remains held by the simulated gripper's contact forces.

The cyan wire curves display the same sphere centers and radii used in the added model. During placement, green wire lines show the checked descent corridor. They are visual only. Reports save these spheres, a configuration hash, activation phase, active samples, and maximum observed corner exposure outside the captured envelope. This last value helps reveal grasp slip; checking corners at sampled poses is not continuous proof of full coverage after slip.

Before final descent, the code constructs a conservative axis-aligned corridor around the current cube center and destination, expanded by the cube’s half-diagonal plus 60 mm of path allowance for RMPflow’s curved descent. This is distinct from the 10 mm grasp-shift margin on the transport spheres. PhysX overlap queries must find no collider in it except the robot, the part, and the intended tabletop. The query is repeated during descent, and sampled cube corners must stay inside the corridor. A blocker or escape fails the task. The arm retains its original RMPflow world, including the table. The payload collision spheres are inactive during this checked descent, and the corridor check ends when release starts. This explicitly permits intended support contact without disabling arm collision avoidance. It is a simulation task rule, not a certified protective stop.

The six-trial comparison is in `verify_payload.py`, with evidence in `results/payload-verification.json`. It always attempts GPU shutdown, preserves the 15-minute deadline, compares initial states, and keeps both successful and failed task recordings. Only `passed: true` means the behavior checks passed. The older baseline verifiers explicitly disable payload geometry.

The completed comparison passed on November 12, 2026, using one L40S session and revision `support-aware-v3`. Every trial explicitly reset the same scene, used the left destination, and began with matching cube/joint states within 5 mm / 0.005 rad. The GPU was released afterwards; Modal reported no remaining containers.

| Preset | Part model off | Part model on | Closest sampled gap, off → on |
| --- | --- | --- | --- |
| Clear | Completed, 7.32 s | Completed, 7.30 s | Not applicable |
| Near | Completed, 7.18 s; no contact | Completed, 6.87 s; no contact | 69–122 mm → 70–124 mm |
| Blocking | Approach-place timeout; cube touched box | Approach-place timeout; no contact observed | 0 mm → 22–41 mm |

The blocked destination remains infeasible. The improvement is avoiding the observed part/box contact, not completing an impossible placement. No robot-link contacts were reported in either blocked trial. All three enabled trials recorded zero sampled cube-corner exposure beyond the transport envelope. The successful clear and near placements performed 66 and 68 corridor checks. These are six individual trials, not a statistical safety guarantee.

The recordings are `results/a1222813261b446ca69319c20cb9a345/` and `results/52578d79e38a45dc8ba879751112b07c/` (clear off/on), `results/6fa1c549b7694143bbcf716c1e10ec9f/` and `results/abb1c4e616264f908911d00331efb3a5/` (near off/on), and `results/58e94dfb851b4e90847bbc03d91dda2b/` and `results/b60c240e48b9474982099235911c2ce9/` (blocking off/on). Each directory contains `replay.mp4` and `report.json`. Twelve local tests passed, UI data flow was checked, and actual cyan-geometry and green-corridor camera frames were visually inspected. Earlier partial comparisons are retained as `payload-initial-verification.json` and `payload-narrow-corridor-verification.json`; they are not the final verified implementation.

The first experiment adds one stationary orange box. It is represented in both PhysX and the controller's cuMotion world. The clear preset hides and disables the box; the near preset puts it beside the transfer route; the blocking preset overlaps the left destination. Blocking is a deliberately infeasible placement task, not a guarantee of contact.

Reports separate task outcome from unwanted contact and include configuration, initial cube/joint state, trajectory, simulation time, video, and observer calibration. Measurement scope is the full Franka collision geometry (arm and gripper) plus the blue part **against this one box**. Table contacts, grasp contacts, self-collisions and warehouse contacts are not included in the obstacle-contact count.

**Contacts:** PhysX contact reports are enabled on robot and part bodies at zero reporting threshold. Only contact points with separation at or below zero count as touching. Positive-separation anticipatory contacts are excluded. A continuing collider pair counts as one episode until separation/loss; different links can produce separate episodes. This is not a force, injury, or protective-stop measurement.

**Clearance:** independent PhysX overlap queries expand the axis-aligned obstacle box until they reach a monitored collision shape. This measures an L-infinity gap to 1 mm expansion tolerance. The reported range bounds the Euclidean surface gap between the lower expansion bound and √3 times the upper bound. It is conservative, can be loose at corners, and describes sampled poses only. Reports include the maximum time between samples. It is neither exact mesh distance nor continuous collision detection. No obstacle means clearance is not applicable, not zero.

**Calibration:** before enabling tasks, the observer must detect the real part, bound a known 10 cm query-to-part gap, and receive actual PhysX contact data from monitored bodies. Unit tests independently check analytic face/edge/corner distances, missing geometry, contact persistence and separation filtering. `verify_obstacles.py` runs all three presets, checks matching initial cube/joint states, and saves `results/obstacle-verification.json`. Only `passed: true` indicates a completed comparison.

Human-body intrusion scenarios, stop-distance experiments, sensing errors, and calibrated risk estimates are **not implemented yet**.

NVIDIA's warehouse has non-uniformly scaled props that the example cuMotion world binding rejects. The planner is therefore scoped to the workstation and its task objects. The warehouse remains in PhysX with its supplied collision and dynamics properties. Those properties have not been validated for site-wide safety assessment. Converting the warehouse props into a supported planning representation is needed before using this setup for full-site collision-avoidance evaluation.

The warehouse is a NVIDIA sample, not a calibrated twin of a particular user site. A successful trial does not validate real robot safety firmware, injury severity, or deployment risk. Synthetic stress-test frequency must be kept separate from real-world exposure probability.

## Change the setup

`setup.json` keeps site, robot, task, camera, and session settings separate. Stop the session, edit the configuration, and start again to load the changes.

- **Site:** change the NVIDIA asset-root-relative USD path and workstation origin. Confirm scale, collision geometry, clear space, and camera placement.
- **Task:** change the part's initial position and destination positions in metres. The baseline is a physical gripper pick-and-place task.
- **Robot:** change to a supported NVIDIA manipulation configuration, then check tool, gripper, mount, controller, limits, and task compatibility. Only Franka is currently tested; changing a mesh alone does not change the controller.
- **Camera:** change position, look-at point, and focal length.

The physical table geometry is authored in `isaac_worker.py`. The obstacle size and preset positions are in `setup.json` under `stationary_obstacle`; positions are relative to the workstation origin. Applying a preset changes the existing world in the same GPU session. New task types and fault scenarios need their own controllers and instrumentation; the other planned scenario families are not activated by listing them in JSON.

## Implementation and checks

- `isaac_app.py`: explicit source uploads, cached simulator image, private bounded Modal session and command channel.
- `isaac_worker.py`: persistent scene, NVIDIA manipulation controller, camera, recordings, and reports.
- `safety_observer.py`: independent PhysX contacts and conservative clearance intervals.
- `obstacle_motion.py`: deterministic simulation-time intrusion and one-shot trigger.
- `verify_motion.py` / `test_motion.py`: moving-obstacle GPU checks and local timing invariants.
- `verify_manual_motion.py`: verifies manual waiting and mid-slide pause/resume while retaining and rechecking the earlier four comparison reports.
- `payload_control.py`: measured grasp geometry, conditional RMPflow controller, checked placement corridor, and visual overlays.
- `server.py` / `index.html`: local-only viewer and controls.
- `probe_gpu.py`: short GPU/Vulkan diagnostic.
- `probe_kinematic.py`: isolated GPU check of kinematic scene input, physical velocity and render transforms (180-second function timeout). Evidence: `results/kinematic-probe.json`.
- `isaac_check.py`: initial NVIDIA asset/render check.
- `verify_live.py`: paid integration check of two tasks, pause, continuity, explicit reset, and shutdown. It always attempts to release its session.
- `test_lifecycle.py`: local lifecycle tests using mocks.
- `test_observer.py`: numerical clearance/contact tests without Isaac or a GPU.
- `verify_obstacles.py`: paid clear/near/blocking comparison with automatic cleanup.
- `verify_payload.py`: six paid before/after trials with matching initial states and automatic cleanup.
- `test_payload.py`: cube coverage and isolation of self-collision configuration.

The browser UI has not been inspected through browser automation because browser control is disabled in the user's app settings. Backend checks and actual rendered simulator images provide the verification evidence so far.

The local viewer shortens Modal 1.6.3's internal completion long-poll interval from 55 to 10 seconds. Two earlier comparison sessions lost their `AttemptAwait` connection while camera streaming was otherwise working. This workaround changes only `modal._functions.OUTPUTS_TIMEOUT` in the Safety Lab server process; it does not edit the shared SDK installation or change Pi Lab, simulator timing, retries of robot tasks, or the 15-minute deadline. Revisit this SDK-internal workaround when upgrading Modal. Earlier partial comparisons and their recordings are retained separately.

## Sources

- [NVIDIA environment catalog](https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_environments.html)
- [NVIDIA manipulator catalog](https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_robots_manipulator.html)
- [NVIDIA warehouse workstation assembly tutorial](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/best-practices-for-robotics-and-openusd/06-assembling-robot-training-scene.html)
- [NVIDIA pick-and-place example](https://docs.isaacsim.omniverse.nvidia.com/latest/examples/manipulation_franka_pick_place.html)
- [PhysX contact reports](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/runtime/source/omni.physx/docs/dev_guide/contact_reports.html)
- [PhysX kinematic rigid bodies](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/107.0/dev_guide/rigid_bodies_articulations/rigid_bodies.html#kinematic-rigid-body)
- [PhysX scene queries](https://docs.omniverse.nvidia.com/kit/docs/omni_physics/latest/extensions/runtime/source/omni.physx/docs/dev_guide/scene_queries.html)
- [cuMotion robot collision geometry](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/cumotion/tutorial_xrdf_editor.html)
- [cuMotion RMPflow controller](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/cumotion/tutorial_rmpflow.html)

NVIDIA lists Franka Panda under Apache 2.0. The warehouse content and Isaac Sim/Omniverse runtime have their supplied licensing terms; the complete stack is not described here as wholly open source.
