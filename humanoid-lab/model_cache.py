"""Download only the pinned inference assets; keep credentials out of files."""
import json
from pathlib import Path
from config import (MODEL_ID, MODEL_REVISION, CHECKPOINT_FOLDER, BACKBONE_ID,
                    BACKBONE_REVISION, CODE_REVISION, ASSET_ID, ASSET_REVISION)


def prepare_models():
    from huggingface_hub import snapshot_download
    root = Path("/cache")
    patterns = ["config.json", "embodiment_id.json", "model-*.safetensors",
                "model.safetensors.index.json", "processor_config.json", "statistics.json"]
    checkpoint = Path(snapshot_download(
        MODEL_ID, revision=MODEL_REVISION,
        allow_patterns=patterns,
        local_dir=root / "checkpoints" / MODEL_REVISION))
    backbone = Path(snapshot_download(
        BACKBONE_ID, revision=BACKBONE_REVISION,
        allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "*.safetensors"],
        local_dir=root / "backbones" / BACKBONE_ID / BACKBONE_REVISION))
    # Keep downloaded checkpoint files pristine. Point a runtime copy at the
    # pinned local backbone so nested transformers loads cannot float to main.
    runtime = root / "runtime" / MODEL_REVISION / CHECKPOINT_FOLDER
    runtime.mkdir(parents=True, exist_ok=True)
    for file in checkpoint.iterdir():
        if not file.is_file() or file.name in ("config.json", "processor_config.json"):
            continue
        target = runtime / file.name
        if not target.exists():
            target.symlink_to(file)
    config = json.loads((checkpoint / "config.json").read_text())
    config["model_name"] = str(backbone)
    (runtime / "config.json").write_text(json.dumps(config, indent=2))
    processor = json.loads((checkpoint / "processor_config.json").read_text())
    processor["processor_kwargs"]["model_name"] = str(backbone)
    (runtime / "processor_config.json").write_text(json.dumps(processor, indent=2))
    (runtime / "provenance.json").write_text(json.dumps({
        "model": MODEL_ID, "model_revision": MODEL_REVISION, "folder": CHECKPOINT_FOLDER,
        "backbone": BACKBONE_ID, "backbone_revision": BACKBONE_REVISION,
        "code_revision": CODE_REVISION, "weights_modified": False,
        "configuration_change": "model_name resolves to the pinned local backbone"}, indent=2))
    snapshot_download(ASSET_ID, repo_type="dataset", revision=ASSET_REVISION,
                      local_dir=root / "factory" / "datasets" / "assets")
    return runtime
