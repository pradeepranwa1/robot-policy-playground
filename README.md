# Robot Policy Playground

Four interactive robotics simulation labs with live camera views, natural-language tasks where supported, saved replays, and explicitly controlled Modal GPU sessions. Explore a robot arm, a warehouse workstation, and a walking humanoid while keeping the controller and simulator roles visible.

| Lab | Robot and scene | Controller | Simulator | Local viewer |
| --- | --- | --- | --- | --- |
| [Pi Lab](pi-lab/README.md) | Panda arm, tabletop manipulation | Physical Intelligence π₀.₅, `pi05_libero` | LIBERO / MuJoCo | http://127.0.0.1:8768 |
| [Safety Lab](safety-lab/README.md) | Panda workstation in NVIDIA's sample warehouse | Pick-and-place state machine + RMPflow; obstacle and carried-part experiments | Isaac Sim 6.2.0.0 | http://127.0.0.1:8769 |
| [GR00T Lab](groot-lab/README.md) | Panda arm, bowl-to-plate task | NVIDIA GR00T N1.7 LIBERO checkpoint | LIBERO / MuJoCo | http://127.0.0.1:8770 |
| [Humanoid Lab](humanoid-lab/README.md) | Unitree G1 in NVIDIA G1 Factory | GR00T N1.7 + Homie v2 balance controller | Isaac Sim 6.0.1.0 / Isaac Lab 3.0.0 / Arena 0.3.0 | http://127.0.0.1:8771 |

The simulator and model run remotely. The browser controls run locally; you do not need a local NVIDIA GPU. This project uses direct simulator/model interfaces and does not currently include ROS 2, manual demonstration recording, or a fine-tuning pipeline.

## Quick start

Requirements: Python 3.12 (3.11 also supported for local tools), Bash, a Modal account, and Node.js for the optional viewer tests. Linux and macOS can run the local launcher; the `.command` shortcuts are macOS-only.

```bash
git clone https://github.com/pradeepranwa1/robot-policy-playground.git
cd robot-policy-playground
bash setup.sh
.venv/bin/python -m modal token new
bash run.sh pi
```

Open http://127.0.0.1:8768. The page alone does not allocate a GPU. **Start session** begins a paid cloud session; loading or building images can also incur provider charges. Model weights and runtime caches persist in your Modal workspace.

Launch another lab with `bash run.sh safety`, `bash run.sh groot`, or `bash run.sh humanoid`. Each server stays in its terminal until you stop it. Use the viewer's **Stop session** button before closing the server if you want to release the GPU immediately.

`setup.sh` accepts a Python executable as its first argument, for example `bash setup.sh python3.11`. The launchers use the root `.venv` by default. `ROBOT_LAB_PYTHON` may point to an absolute Python executable in another environment containing the local requirements.

## Model access

Pi Lab uses the public OpenPI checkpoint. For the two GR00T labs:

1. Sign in to Hugging Face and obtain access to [NVIDIA Cosmos-Reason2-2B](https://huggingface.co/nvidia/Cosmos-Reason2-2B).
2. Create a Hugging Face read token with access to that model.
3. In the local viewer, open **Connect Hugging Face**, then **Verify & connect**. The token is stored in your Modal Secret named `groot-huggingface`, under `HF_TOKEN`.
4. Prepare the environment, then start a GPU session.

The token is not written to the repository. Both GR00T labs use the same named secret in your Modal workspace. The launchers honor Modal's normal profile configuration and any explicit `MODAL_CONFIG_PATH` override. Authentication files, tokens, model weights, downloaded assets, and run recordings are excluded from Git.

## Session behavior

- **Start:** load the model and simulator once per session.
- **Load / Reset scene:** explicitly create or reset the world.
- **Run:** execute the instruction or selected pick-and-place task.
- **Pause / Resume:** freeze or advance simulation time.
- **End instruction:** save a replay and preserve the world for the next instruction.
- **Stop:** release the cloud session. A hard 15-minute deadline starts when Start is pressed, including startup, idle and paused time.

Instructions and scene resets do not extend the deadline. Closing a browser tab does not stop the GPU immediately; use Stop. Forced shutdown can interrupt the final recording. The GPU remains allocated while paused or idle inside a session. Start one lab at a time while learning; each active lab has its own allocation.

Initial downloads, image builds and shader compilation may take substantially longer than a warm launch. The G1 runtime took roughly 4–5 minutes to load in the original trials after image preparation. Live frames may arrive behind the simulation; saved videos play at simulation speed.

## Local checks

These tests use mocks and do not allocate GPUs:

```bash
bash run.sh pi test
bash run.sh safety test
bash run.sh groot test
bash run.sh humanoid test
```

They cover session deadlines, pause and world continuity, explicit resets, model adapters, obstacle/payload calculations, and viewer controls. GPU integration scripts named `verify_*.py` or `probe_*.py` are separate, potentially paid checks; inspect their purpose before running them. The per-lab READMEs document historical integration trials. Their `results/` files are local development artifacts, not bundled evidence in this public source repository.

## Scope

These are learning and experimentation tools. The warehouse and factory are NVIDIA sample environments, not calibrated digital twins of a particular deployment site. Checkpoints are task-specific; arbitrary natural-language instructions are experiments. A simulation pause freezes physics and is not a test of a physical emergency stop. Contact and clearance measurements have the scopes documented in Safety Lab and do not establish real-world safety certification or a risk probability.

Cloud code, model and asset revisions are pinned in each lab's app/config files. Different Isaac versions are intentional: the humanoid follows NVIDIA G1 Factory's runnable dependency manifest. Changing those pins should be followed by fresh integration checks.

## Upstream projects

- [Physical Intelligence OpenPI](https://github.com/Physical-Intelligence/openpi)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)
- [NVIDIA Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/)
- [NVIDIA Isaac GR00T](https://github.com/NVIDIA/Isaac-GR00T)
- [NVIDIA G1 Factory](https://github.com/NVlabs/G1-Factory)
- [Modal](https://modal.com/)

This repository contains integration code. Upstream software, model weights and assets retain their respective licenses and access terms; a public repository does not override them. See [THIRD_PARTY.md](THIRD_PARTY.md).
