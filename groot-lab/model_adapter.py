"""Match NVIDIA's LIBERO observation and gripper conventions exactly.

Reference: gr00t/eval/sim/LIBERO/libero_env.py at CODE_REVISION in config.py.
Images arrive already rotated 180 degrees by sim_worker, as upstream does.
The fields called roll/pitch/yaw actually contain axis-angle components.
"""
import base64
import numpy as np

AXES = ("x", "y", "z", "roll", "pitch", "yaw")
ACTION_KEYS = (*AXES, "gripper")
LANGUAGE_KEY = "annotation.human.action.task_description"


def validate_modalities(configs):
    expected = {"video": ("image", "wrist_image"), "state": ACTION_KEYS,
                "action": ACTION_KEYS, "language": (LANGUAGE_KEY,)}
    for kind, keys in expected.items():
        cfg = configs[kind]
        actual = cfg.modality_keys if hasattr(cfg, "modality_keys") else cfg["modality_keys"]
        indices = cfg.delta_indices if hasattr(cfg, "delta_indices") else cfg["delta_indices"]
        if list(actual) != list(keys):
            raise ValueError(f"Unexpected {kind} streams: {actual}")
        if kind != "action" and list(indices) != [0]:
            raise ValueError(f"Unsupported {kind} history: {indices}")
        if kind == "action" and len(indices) < 8:
            raise ValueError("Checkpoint must predict at least eight actions")


def make_observation(snapshot, prompt):
    state = np.asarray(snapshot["state"], dtype=np.float32)
    if state.shape != (8,) or not np.isfinite(state).all():
        raise ValueError("Expected finite xyz, axis-angle and two gripper positions")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("Instruction must not be empty")
    video = {}
    shape = tuple(snapshot["shape"])
    if shape != (256, 256, 3):
        raise ValueError("Expected the checkpoint's 256 × 256 RGB cameras")
    for source, key in (("front", "image"), ("wrist", "wrist_image")):
        pixels = np.frombuffer(base64.b64decode(snapshot[source], validate=True), np.uint8).reshape(shape)
        video[key] = np.ascontiguousarray(pixels[None, None])
    proprioception = {key: state[i:i + 1].reshape(1, 1, 1) for i, key in enumerate(AXES)}
    proprioception["gripper"] = state[6:].reshape(1, 1, 2)
    return {"video": video, "state": proprioception,
            "language": {LANGUAGE_KEY: [[prompt.strip()]]}}


def model_actions_to_libero(prediction):
    """Decode the model's named action streams, preserving upstream gripper sign.

    GR00T gripper: 0 = closed, 1 = open. LIBERO: +1 = close, -1 = open.
    NVIDIA maps this with -sign(2*g - 1), including zero at exactly 0.5.
    Cartesian components already use LIBERO's controller command units.
    """
    streams = []
    for name in ACTION_KEYS:
        value = np.asarray(prediction[name], dtype=np.float32)
        if value.ndim != 3 or value.shape[0] != 1 or value.shape[2] != 1 or not value.shape[1]:
            raise ValueError(f"Invalid action shape for {name}: {value.shape}")
        if not np.isfinite(value).all():
            raise ValueError(f"Non-finite action for {name}")
        streams.append(value[0])
    if len({len(x) for x in streams}) != 1:
        raise ValueError("Action stream horizons differ")
    result = np.concatenate(streams, axis=1)
    result[:, -1] = -np.sign(2 * result[:, -1] - 1)
    return result
