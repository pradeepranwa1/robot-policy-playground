# GR00T N1.7 playground

> Public source distribution: follow the [repository setup guide](../README.md) first. Historical `results/` paths below refer to development runs; recordings and local reports are not included. Running an experiment creates new results on your machine.

A separate local viewer at **http://127.0.0.1:8770/** for NVIDIA's **GR00T N1.7 LIBERO Spatial checkpoint**, controlling a simulated Franka Panda. This project does not change `pi-lab` or `safety-lab`.

This first setup uses **LIBERO / MuJoCo**, not the Isaac warehouse. The checkpoint is trained for LIBERO's cameras, states, actions and tasks. Moving it into the warehouse would require a compatible robot/task adapter and evaluation, and potentially fine-tuning; it is not a direct controller switch.

## Current verification status

**Verified with the real model on November 13, 2026.** All 20 local adapter, access, continuous-world and lifecycle checks passed, the viewer’s control/data-flow checks passed, and the cloud installation/render check passed. A real L40S session then loaded the pinned GR00T N1.7 Spatial checkpoint and executed two instructions.

The first instruction reached LIBERO’s bowl-to-plate goal. Its saved recording contains 105 actions (5.30 seconds at simulation speed); the instruction took 24.70 wall-clock seconds including the pause check. The second instruction ran for 20 actions from exactly the preceding physical state; this checks continuity, not completion of that custom instruction.

Pause preserved the state hash and action count, both instructions retained the same world and GPU session, an explicit reset matched the original starting state, and the session deadline stayed unchanged. The session was stopped and Modal reported no remaining containers. Evidence: `results/live-verification.json` has **`passed: true`, `stopped: true`**. This is one successful task trial, not a general reliability estimate.

Recordings:
- `results/20261113-100300-6a0006/replay.mp4` — bowl to plate; goal observed.
- `results/20261113-100326-c11bee/replay.mp4` — short follow-up instruction in the same world.

Both camera streams are genuine simulator images. No recorded or scripted task actions are presented as GR00T predictions.

Evidence is written under `results/`:

- `environment-check.json`: CPU imports and LIBERO render only, explicitly `model_inference_tested: false`.
- `live-verification.json`: real model rollout, pause, world continuity, explicit reset, unchanged deadline and shutdown. Only `passed: true` AND `stopped: true` confirm a completed integration check. Task success is recorded separately.
- `<run_id>/report.json` and `replay.mp4`: configuration, prompts, steps, world state hashes, model revisions and actual camera video.

## First-time connection

1. Open the viewer and check that Modal is connected. If expired, run `bash run.sh login-modal` from this folder and finish the browser login.
2. Sign into [Hugging Face and accept access to Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B).
3. Create a [Hugging Face read token](https://huggingface.co/settings/tokens) allowed to read this gated model. In the local viewer, expand **Connect Hugging Face**, enter the token, and press **Verify & connect**. The backend verifies access and stores the token in the named Modal Secret `groot-huggingface`. It does not write the token into source, recordings, local storage, or logs. Never paste a token in chat.
4. Press **Prepare environment · no GPU**. This installs the pinned environment and downloads the inference checkpoint and backbone on CPU. Training optimizer states are excluded. CPU preparation still uses paid Modal CPU/storage; it does not rent a GPU.
5. Press **Start session**. One L40S loads GR00T once. **Load scene**, then **Run instruction**. The default instruction asks for the black bowl to be placed on the plate.

## Continuous interaction

The robot and objects stay where the last instruction left them. Pause freezes the simulated world. Resume continues it. Updated instructions are applied on the next model inference. End instruction saves video while retaining the scene and model. Only **Load / Reset scene** resets the world.

The original LIBERO goal is informational. It neither ends an instruction nor grades your custom instruction. Arbitrary follow-up instructions are experiments; the checkpoint is trained on the Spatial suite and may not follow them reliably.

Stop releases the session. There is a hard **15-minute wall-clock limit from Start**, including model loading, idle time and pauses. A local watchdog, remote deadline and Modal function timeout enforce it. Cached files persist between sessions, but the GPU and model process do not stay running after Stop.

The model predicts 16 actions for this embodiment; we execute up to eight before observing again. Commands are checked before each action and after inference so a pending pause or changed prompt does not blindly execute an old chunk. Live camera frames arrive as simulation steps complete. Saved video uses 20 simulated frames per second and can look faster than the live feed.

## Implementation

- `policy_worker.py`: GR00T inference, instructions, persistent world and recording.
- `model_adapter.py`: exact named observation streams and GR00T-to-LIBERO gripper conversion.
- `sim_worker.py`: LIBERO physics, cameras, explicit resets and per-action stepping.
- `groot_app.py`: isolated Modal image, CPU preparation, L40S session and control transport.
- `model_cache.py`: downloads pinned inference files and resolves the backbone to a pinned local path without changing weights.
- `server.py` / `index.html`: loopback-only interface on port 8770, account connection, streaming and lifecycle.
- `config.py`: immutable upstream revisions.
- `verify_environment.py`: paid CPU-only cloud import/render check.
- `verify_live.py`: paid real-model integration check; always attempts to stop its session.

Image/state conventions follow NVIDIA's pinned LIBERO adapter: 256×256 RGB scene and wrist images rotated 180 degrees; end-effector xyz plus axis-angle rotation and two finger positions. Despite their names, `roll`, `pitch`, and `yaw` contain axis-angle components. GR00T's gripper convention is converted using `-sign(2*g - 1)`, matching NVIDIA's implementation. Cartesian command values are not rescaled a second time.

The model runs in NVIDIA's Python 3.12 / PyTorch 2.9 environment; LIBERO has a separate Python 3.12 environment with NVIDIA's compatibility pins, including MuJoCo 3.3.1. OSMesa renders the cameras on CPU. Loading the pinned LIBERO NumPy initial states uses a scoped PyTorch safe-globals allowlist; the restricted loader remains enabled. Modal SDK 1.6.3 completion polls are shortened to 10 seconds in this server process, as in the existing safety lab.

## Local commands

From this directory:

```bash
bash ../setup.sh
bash run.sh serve
bash run.sh check
bash run.sh test
../.venv/bin/python verify_live.py
```

The viewer binds only to localhost. It uses your signed-in Modal profile (or your `MODAL_CONFIG_PATH` override); those credentials are never copied into the image. Model access is injected into remote workers via Modal Secrets.

## Official sources

- [GR00T source](https://github.com/NVIDIA/Isaac-GR00T/tree/3b49067943eb1ab2eb2203b93d461c4390c78da3)
- [LIBERO checkpoint](https://huggingface.co/nvidia/GR00T-N1.7-LIBERO/tree/658540327860f93dd2cb9c1ed3e3b10fb792a0eb/libero_spatial)
- [NVIDIA LIBERO adapter](https://github.com/NVIDIA/Isaac-GR00T/blob/3b49067943eb1ab2eb2203b93d461c4390c78da3/gr00t/eval/sim/LIBERO/libero_env.py)
- [Policy API](https://github.com/NVIDIA/Isaac-GR00T/blob/3b49067943eb1ab2eb2203b93d461c4390c78da3/getting_started/policy.md)
