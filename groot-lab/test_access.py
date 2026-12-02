"""Access gating must fail before allocating a GPU; tokens never enter results."""
import io
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError
import access


class AccessTests(unittest.TestCase):
    def test_gated_model_denial_has_actionable_message(self):
        with patch.object(access.urllib.request, "urlopen", side_effect=HTTPError("url", 403, "Forbidden", {}, None)):
            with self.assertRaisesRegex(ValueError, "Accept NVIDIA"):
                access.validate_huggingface_token("hf_test-token")

    def test_expired_modal_does_not_claim_ready(self):
        with patch("modal.Secret") as secret:
            secret.objects.list.side_effect = RuntimeError("Token has expired")
            result = access.check_accounts()
        self.assertFalse(result["ready"])
        self.assertFalse(result["modal"])
        self.assertIn("expired", result["message"])

    def test_verified_token_sent_only_to_modal_secret(self):
        token = "hf_test-only-not-a-real-token"
        with patch.object(access, "validate_huggingface_token") as validate, \
             patch("modal.Secret") as secret:
            secret.objects.list.return_value = []
            result = access.connect_huggingface(token)
        validate.assert_called_once_with(token)
        secret.objects.create.assert_called_once_with("groot-huggingface", {"HF_TOKEN": token})
        self.assertNotIn(token, str(result))
