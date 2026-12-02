"""Account checks without allocating a GPU or exposing credentials to logs."""
import json
import urllib.error
import urllib.request
from config import BACKBONE_ID, BACKBONE_REVISION, SECRET_NAME


def validate_huggingface_token(token):
    if not isinstance(token, str) or not token.startswith("hf_") or len(token) > 500:
        raise ValueError("Enter a Hugging Face read token beginning with hf_.")
    request = urllib.request.Request(
        f"https://huggingface.co/{BACKBONE_ID}/resolve/{BACKBONE_REVISION}/config.json",
        headers={"Authorization": "Bearer " + token})
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            json.load(response)
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise ValueError("This token cannot access Cosmos-Reason2-2B. Accept NVIDIA’s access terms on Hugging Face and enable read access to this gated model.") from None
        raise ValueError(f"Hugging Face access check returned HTTP {exc.code}.") from None
    except (urllib.error.URLError, TimeoutError):
        raise ValueError("Could not reach Hugging Face. Please retry.") from None


def connect_huggingface(token):
    import modal
    token = token.strip()
    validate_huggingface_token(token)
    try:
        names = {s.name for s in modal.Secret.objects.list()}
        if SECRET_NAME in names:
            modal.Secret.from_name(SECRET_NAME).update({"HF_TOKEN": token})
        else:
            modal.Secret.objects.create(SECRET_NAME, {"HF_TOKEN": token})
    except Exception:
        raise ValueError("Could not save the connection in Modal. Reconnect Modal, then retry.") from None
    return {"connected": True, "message": "Model access verified. The token is stored in Modal Secrets; it is not saved in this project."}


def check_accounts():
    import modal
    try:
        names = {s.name for s in modal.Secret.objects.list()}
    except Exception as exc:
        expired = "expired" in str(exc).lower()
        return {"ready": False, "modal": False, "huggingface": False,
                "message": "Modal login has expired. Reconnect Modal before starting." if expired else
                           "Modal is not connected. Reconnect Modal before starting."}
    connected = SECRET_NAME in names
    return {"ready": connected, "modal": True, "huggingface": connected,
            "message": "Accounts connected. Ready to prepare the environment." if connected else
                       "Modal is connected. Connect Hugging Face to unlock NVIDIA’s required vision model."}
