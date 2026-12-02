"""Build the simulator island using NVIDIA's Python 3.12 compatibility pins.

The upstream setup script also starts an EGL environment during installation;
we defer that runtime check until a GPU session. We don't install its rollout
wrapper dependencies, since our small HTTP worker uses LIBERO directly.
"""
from pathlib import Path
import subprocess

root = Path("/opt/groot/external_dependencies/LIBERO")
replacements = {
    "hydra-core": "hydra-core==1.3.2", "numpy": "numpy==1.26.4",
    "transformers": "transformers==4.57.3", "opencv-python": "opencv-python==4.10.0.84",
    "matplotlib": "matplotlib==3.9.4", "wandb": "wandb==0.18.7",
}
lines = []
for line in (root / "requirements.txt").read_text().splitlines():
    name = line.strip().split("==", 1)[0].lower()
    lines.append(replacements.get(name, line.strip()))
lines += ["mujoco==3.3.1", "numba==0.65.1", "llvmlite==0.47.0", "pillow", "torch==2.9.0", "torchvision==0.24.0"]
Path("/tmp/libero-requirements.txt").write_text("\n".join(lines))
subprocess.run(["uv", "venv", "--python", "3.12", "/opt/libero-env"], check=True)
subprocess.run(["uv", "pip", "install", "--python", "/opt/libero-env/bin/python",
                "-r", "/tmp/libero-requirements.txt"], check=True)
subprocess.run(["uv", "pip", "install", "--python", "/opt/libero-env/bin/python",
                "--no-deps", "-e", str(root), "--config-settings", "editable_mode=compat"], check=True)
