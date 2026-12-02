"""Boundary checks for model inputs and LIBERO actuator commands."""
import base64
import json
from pathlib import Path
import unittest
import numpy as np
from model_adapter import make_observation, model_actions_to_libero, validate_modalities, ACTION_KEYS, LANGUAGE_KEY


class AdapterTests(unittest.TestCase):
    def test_camera_state_and_language_match_checkpoint(self):
        pixels = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
        snapshot = {"state": [1, 2, 3, .1, .2, .3, .01, -.01], "shape": [256, 256, 3],
                    "front": base64.b64encode(pixels.tobytes()).decode(),
                    "wrist": base64.b64encode((255 - pixels).tobytes()).decode()}
        obs = make_observation(snapshot, "move the bowl")
        self.assertEqual(obs["video"]["image"].shape, (1, 1, 256, 256, 3))
        np.testing.assert_array_equal(obs["video"]["image"][0, 0], pixels)
        np.testing.assert_allclose(obs["state"]["gripper"], [[[.01, -.01]]])
        self.assertEqual(obs["language"][LANGUAGE_KEY], [["move the bowl"]])
        self.assertEqual(obs["state"]["roll"].dtype, np.float32)
        self.assertAlmostEqual(float(obs["state"]["roll"][0, 0, 0]), .1)

    def test_gripper_open_closed_and_neutral_match_upstream(self):
        action = {key: np.zeros((1, 3, 1), np.float32) for key in ACTION_KEYS}
        action["x"][0, :, 0] = [.2, .3, -.4]
        action["gripper"][0, :, 0] = [0, 1, .5]
        result = model_actions_to_libero(action)
        np.testing.assert_array_equal(result[:, -1], [1, -1, 0])
        np.testing.assert_allclose(result[:, 0], [.2, .3, -.4])
        np.testing.assert_array_equal(action["gripper"][0, :, 0], [0, 1, .5])

    def test_malformed_or_nonfinite_actions_rejected(self):
        action = {key: np.zeros((1, 16, 1), np.float32) for key in ACTION_KEYS}
        action["x"][0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            model_actions_to_libero(action)
        action["x"] = np.zeros((2, 16, 1))
        with self.assertRaisesRegex(ValueError, "shape"):
            model_actions_to_libero(action)

    def test_actual_pinned_checkpoint_contract(self):
        path = Path(__file__).parent / "reference/spatial-processor.json"
        cfg = json.loads(path.read_text())["processor_kwargs"]["modality_configs"]["libero_sim"]
        validate_modalities(cfg)
        cfg["video"]["delta_indices"] = [-1, 0]
        with self.assertRaisesRegex(ValueError, "history"):
            validate_modalities(cfg)
