# Pi Lab

> Public source distribution: follow the [repository setup guide](../README.md) first. Historical `results/` paths below refer to development runs; recordings and local reports are not included. Running an experiment creates new results on your machine.

A local, visible playground for Physical Intelligence's **π₀.₅ LIBERO checkpoint**, with an explicitly controlled private Modal GPU session. The model loads once per session. The simulated world stays in place across instructions until you explicitly reset it.

## Verified first run — November 12, 2026

The bowl-to-plate task reached LIBERO's original success condition in **122 actions**. The live stream delivered **123 distinct camera frames**, and the saved H.264 recording is **6.15 seconds** at simulation speed. The first session took about **208 seconds**, including the first model download/load, compilation and a pause.

Pause was requested during motion and the simulation stopped advancing at action 25. After a two-second stability check, the instruction was rephrased and resumed. The new text appeared in the model's prompt history and the attempt completed successfully. This is one verified attempt, not a measured general success rate.

- Recording: `results/20261111-214227-8cb542/replay.mp4`
- Model/task report: `results/20261111-214227-8cb542/report.json`
- Stream/control verification: `results/stream-verification.json`

The local API and browser-video range requests were checked. Automated visual inspection of the web page was unavailable because local browser automation is disabled in the app settings; actual simulator frames and the saved video were inspected separately.

Open **http://127.0.0.1:8768** while the local server is running. To restart it, double-click `Start Pi Lab.command`, or run:

```bash
cd robot-policy-playground/pi-lab
bash run.sh serve
```

## Using the playground

1. Press **Start session**. The 15-minute countdown starts immediately, including environment startup, waiting for a GPU, and model loading.
2. When the model is ready, select a **Scene to load** and starting arrangement, then press **Load scene**. This is a virtual workspace with fixed objects, not a command to execute.
3. Enter **What should the robot do now?** and press **Run instruction**. The robot starts from the current world state; nothing is reset.
4. **Pause** holds the simulation exactly in place. Edit the text and **Resume**, or **Send updated instruction** while moving. Name objects and destinations explicitly: there is no separate conversational memory/planning model.
5. **End instruction** stops motion, saves a replay, and preserves the robot and all objects. Run another instruction to continue from that exact state using the same model and GPU.
6. **Reset scene** restores the selected starting arrangement. Selecting another scene and pressing **Load scene** explicitly replaces the world. End the current instruction before resetting; editing the selector alone changes nothing.
7. **Stop session** releases the GPU. During motion it allows a brief grace period to finish the recording before forcing shutdown.

**Instructions do not stop automatically at LIBERO success or the former benchmark action limits.** The original scene goal is displayed only as an informational indicator; it does not score a custom instruction. Motion continues until you Pause, End instruction, Stop session, or reach the session deadline. The virtual world is frozen while paused or waiting for another instruction, so objects do not drift between commands.

The session ends automatically 15 minutes after Start, including idle and paused time. Instructions, scene resets, and edits **do not reset the timer**. A few seconds at the end are reserved for saving the final replay. A stuck model call or forced shutdown can interrupt that final recording. Existing saved replays remain available. Closing the page does not end the session early; use **Stop session**.

The robot is controlled by model inference, not scripted movement. Keeping the simulation continuous does not guarantee that this LIBERO-trained checkpoint can reliably execute every requested sequence or recover from every resulting state. Text does not create new scene objects.

## Compute and access

- Uses your signed-in Modal profile (or your `MODAL_CONFIG_PATH` override); credentials never enter the page or uploaded source.
- The page listens only on `127.0.0.1`. There is no public cloud control endpoint.
- One L40S (A10/L4 fallbacks), 4 CPU cores, 32 GiB RAM; one active session and one instruction at a time.
- A local deadline watchdog, the remote session's absolute deadline, and a 900-second Modal function timeout bound the session. Startup/queue time counts toward the displayed deadline. Worker deadline enforcement remains active if the page or local server closes.
- The GPU remains billable while ready between tasks or paused. At the rates checked November 12, 2026, requested GPU + CPU + RAM are approximately **$2.40/hour** while allocated. Image build, startup, storage and other provider charges can add to this. Runtime limits are not a provider-enforced dollar cap.
- The local server alone does not allocate a GPU. Cached model weights and private recordings persist in the `pi-libero-model-cache` Modal Volume; a new session reloads the model into GPU memory.

## Validation

Run local checks from the workspace root:

```bash
bash run.sh pi test
node pi-lab/test_ui.cjs
```

The shared local environment supplies NumPy, Pillow, and ImageIO for these no-GPU tests. Cloud model and simulator environments are installed separately by the image definitions. Tests cover world continuity across instructions, continued motion when the original goal is already met, pause/update behavior, stale-world rejection, model reuse, unchanged deadlines, timeout/Stop behavior, and session shutdown isolation. Fake clocks test deadline cases without waiting 15 real minutes. The UI state checks use a small DOM stub (no browser automation) to verify that scene selection alone does not alter the loaded world and that benchmark success does not disable instruction controls.

`verify_live_session.py` explicitly allocates one GPU session to check: continued real-model motion after benchmark success, pause preserving the world, a second instruction starting at the exact previous physics state, an explicit reset, unchanged session deadline, and manual shutdown. Evidence is written to `results/continuous-verification.json`.

Verified November 12, 2026: the original goal was observed at action 120; motion continued until paused at action 140. The next instruction began at the exact same physics-state hash and advanced the same world from action 140 to 165. Both recordings saved correctly. Explicit reset restored action zero and the original physics-state hash. The session deadline stayed unchanged, and Stop released the session. All 13 Python tests and the UI state checks passed.

Historical checks: `results/session-verification.json` verified the earlier persistent-model implementation. `results/stream-verification.json` and the original successful video verified live frames and instruction updates. These predate continuous-world controls.

## Files

- `pi_app.py`: pinned image definition, private streaming job, and control polling.
- `policy_worker.py`: OpenPI inference, persistent world coordination, incremental replay encoding, and bounded recording transfers.
- `sim_worker.py`: LIBERO in its own Python 3.8 environment, using CPU OSMesa rendering.
- `server.py`, `index.html`: local controls, live event stream, and replay viewer.
- `results/<run-id>/`: local request, report, and MP4 recording, or error details.

The model runs on the GPU; the virtual cameras use CPU rendering for compatibility. The scene and wrist images use the exact rotations and preprocessing in the official OpenPI LIBERO evaluator. Every five actions, the current images and robot state are sent to the model again. LIBERO runs with its episode horizon disabled; the session deadline supplies the runtime bound. World IDs, cumulative action counts, and physics-state hashes record continuity across instructions. Recordings stream to disk instead of accumulating raw frames in RAM, then transfer to the local page in bounded chunks. Replay video is encoded at 20 simulated frames per second; wall-clock live playback can be slower.

## Reproducible sources

- OpenPI: `215abfb217dbac7d5f1273282331b9b1866c0479`
- LIBERO submodule: `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`
- Checkpoint: `gs://openpi-assets/checkpoints/pi05_libero`
- Upstream pinned dependency files are used in separate Python 3.11 / 3.8 environments.
- Fixed simulator seed: 7. Select a saved initial arrangement 0–49 in the UI.

Official references: [OpenPI](https://github.com/Physical-Intelligence/openpi), [LIBERO evaluation](https://github.com/Physical-Intelligence/openpi/blob/main/examples/libero/README.md), [Modal pricing](https://modal.com/pricing).
