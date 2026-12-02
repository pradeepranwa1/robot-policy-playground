# Humanoid Lab — Unitree G1 + GR00T N1.7

> Public source distribution: follow the [repository setup guide](../README.md) first. Historical `results/` paths below refer to development runs; recordings and local reports are not included. Running an experiment creates new results on your machine.

A separate playground at http://127.0.0.1:8771. The existing π, Isaac/RMPflow and GR00T Panda projects are preserved.

## What controls the robot

- **Isaac Sim 6.0.1.0 / Isaac Lab 3.0.0 / Arena 0.3.0:** factory geometry, physics, cameras and the G1 body.
- **NVIDIA G1-Factory-GR00T-1.7:** a task-finetuned N1.7 policy. It reads the native 640×480 head-camera image, upper-body joint state and your instruction. It predicts 40-action chunks with arm/hand/waist targets, navigation and base-height commands.
- **Homie v2:** Arena’s separate learned lower-body balance controller turns navigation and height commands into leg movement.

The robot has a floating base: walking and balancing are part of this setup. It is not a fixed humanoid torso. The baseline instruction is **“Walk to the table and pick up the box.”** This checkpoint was trained for nine specific factory tasks; arbitrary instructions and modified scenes are experiments, not guaranteed capabilities. The current viewer exposes only the box-lift scene so complexity increases one step at a time.

## Using it

Run `bash humanoid-lab/run.sh serve` from the parent workspace, then open the local page. It uses your signed-in Modal account and the `groot-huggingface` Modal Secret; connect Hugging Face in the viewer if needed. No token is copied into this folder.

1. Prepare environment once (CPU preparation; no GPU rental).
2. Start session (one L40S GPU, maximum 15 minutes from pressing Start).
3. Load scene using a repeatable seed, initially 42.
4. Run the baseline instruction and watch the observer/head-camera views.
5. Pause/resume, change the instruction, or End instruction to save an MP4.
6. Reset scene explicitly when you want a fresh world. Stop session releases the GPU.

The model and simulator stay loaded between instructions. Physics does not advance while paused or between instructions. **Pause freezes simulated time; it does not test a real robot’s emergency-stop dynamics.** Automatic benchmark resets are suppressed while the original success condition remains observable. A large robot-base drop freezes the attempt for inspection; this is a simple fall heuristic, not a validated safety metric.

The live stream follows wall-clock inference/rendering speed. Replays use simulated time. The head-camera input sent to GR00T is not resized or annotated; only the displayed/recorded copy has labels. Model and simulator communicate over loopback inside the same private Modal container. The local web server binds only to 127.0.0.1.

## Files

- `humanoid_app.py`: Modal image, bounded GPU lifecycle, private control/event transport and CPU preparation.
- `launch_worker.py`: model process and simulator process in their own upstream Python environments.
- `humanoid_worker.py`: live world, NVIDIA’s native observation/action adapter, pause, explicit reset, metrics and MP4 capture.
- `model_cache.py`, `config.py`: pinned model/backbone/asset downloads; weights stay unchanged.
- `server.py`, `index.html`: local interface, 15-minute watchdog, replay history.
- `verify_live.py`: real GPU rollout plus persistence/pause/reset/shutdown checks. Always stops its own session in `finally`.
- `test_sessions.py`: no-GPU lifecycle checks.
- `results/`: local recordings and verification reports.

The selected NVIDIA Factory checkout explicitly pins Isaac Sim 6.0.1.0. This differs from the existing safety lab’s 6.2 installation and from the Factory model card’s 6.2 description; this playground follows the runnable source manifest. Isaac Lab’s product VERSION is 3.0.0; its core Python package separately reports 6.1.17.

## Sources and pins

- [NVIDIA G1 Factory](https://github.com/NVlabs/G1-Factory), commit `81cf7909b13fe1a961aae9a4e457a5e786e4df8c`.
- [G1 N1.7 checkpoint](https://huggingface.co/nvidia/G1-Factory-GR00T-1.7), revision `e0f5a056257fc89b386b7584cd5978285c6a02de`.
- [Factory assets](https://huggingface.co/datasets/nvidia/G1-Factory), revision `e005c6be4e8b5522c7efe1040764b97df7fcdc38`.
- IsaacLab-Arena `c5826c87aa181442328c2c74c49f9e551b5c3d8c`; Isaac Lab `af1bab4dc173ba69b08fab779c14ead61d13fd33`; Isaac-GR00T `9c7e746b2cd37a810070a98ef41d290a07e806c2`.
- Cosmos backbone `9ce19a195e423419c349abfc86fd07178b230561`.

The factory is NVIDIA’s benchmark environment, not a measured digital twin of your site. Initial checks establish whether the integration works; one successful rollout is not a reliability or risk estimate. Next experiments can add one obstacle or one object-placement variation while preserving the baseline seed and recording failures.

## Validation status

Verified on 2026-11-13 with a real Modal L40S. `results/live-verification.json` reports all lifecycle checks passed and the GPU stopped. `results/media-verification.json` confirms the MP4 recordings decode with the expected frame counts and dimensions. Six local lifecycle tests and the viewer control tests pass.

- First saved rollout `20261113-111126-66c15c`: 366 actions; box-lift goal observed; 7.36-second replay.
- Final full verification `20261113-111855-3c2fed`: 608 actions; goal observed; pause preserves the state; resume advances it; 12.20-second replay.
- Follow-up `20261113-112046-2d18f7`: 30 actions from the exact previous end state, with no world reset. This verifies accepting another instruction, not successful completion of the experimental “Hold the box steady” command.
- Explicit reset restored the same seeded initial state; Stop released the GPU. The 15-minute watchdog has local lifecycle tests; the live test stopped earlier rather than waiting the full 15 minutes.

Startup took about 4–5 minutes in these trials and counts toward the 15-minute session. Camera transport can lag the running simulation; use the recordings for detailed inspection. Two missing brushed-steel shader warnings did not prevent rendering or the task; the actual views were inspected. The model server uses its locked NumPy 1.26.4 environment, while the simulator uses NumPy 2.3.1. Simulation-side updates use `torch.no_grad()` so the action scheduler can reset safely across instructions.
