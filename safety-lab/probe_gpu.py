"""Short-lived check of the graphics features needed by Isaac Sim on Modal."""
import json
from pathlib import Path

import modal

app = modal.App("safety-lab-graphics-check", include_source=False)
image = (
    modal.Image.from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("vulkan-tools", "libvulkan1", "libegl1", "libgl1", "libglx0")
    .env({"NVIDIA_DRIVER_CAPABILITIES": "all", "XDG_RUNTIME_DIR": "/tmp"})
    .add_local_file(Path(__file__), "/root/probe_gpu.py")
)


@app.function(image=image, gpu="L40S", cpu=2, memory=8192, timeout=120,
              max_containers=1, min_containers=0, single_use_containers=True)
def probe():
    import glob
    import subprocess

    result = {}
    for name, args in {
        "gpu": ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv"],
        "vulkan": ["vulkaninfo", "--summary"],
        "libraries": ["sh", "-c", "ldconfig -p | grep -E 'nvidia|vulkan|EGL|GLX'"],
    }.items():
        try:
            proc = subprocess.run(args, capture_output=True, text=True, timeout=45)
            result[name] = {"code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr}
        except Exception as exc:
            result[name] = {"error": str(exc)}
    result["icds"] = {p: Path(p).read_text() for p in glob.glob("/usr/share/vulkan/icd.d/*.json")}
    return result


@app.local_entrypoint()
def main():
    result = probe.remote()
    path = Path(__file__).parent / "results" / "graphics-check.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
