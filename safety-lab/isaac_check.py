"""Load NVIDIA's assets and render a frame; no simulated safety claims."""
import json
from isaacsim import SimulationApp

sim = SimulationApp({"headless": True, "width": 1280, "height": 720,
                     "renderer": "RaytracedLighting", "active_gpu": 0,
                     "multi_gpu": False})
try:
    import omni.usd
    import omni.replicator.core as rep
    from pxr import UsdGeom, Gf, UsdLux
    from isaacsim.storage.native import get_assets_root_path
    from PIL import Image
    import numpy as np

    root = get_assets_root_path()
    if not root:
        raise RuntimeError("NVIDIA asset root is unavailable")
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    warehouse = root + "/Isaac/Environments/Digital_Twin_Warehouse/small_warehouse_digital_twin.usd"
    robot = root + "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd"
    print("SAFETY_ASSETS:", json.dumps({"root": root, "site": warehouse, "robot": robot}), flush=True)
    stage.DefinePrim("/World", "Xform")
    stage.DefinePrim("/World/Warehouse", "Xform").GetReferences().AddReference(warehouse)
    stage.DefinePrim("/World/Robot", "Xform").GetReferences().AddReference(robot)
    for _ in range(120):
        sim.update()
    for path in ("/World/Warehouse", "/World/Robot"):
        if len(list(stage.GetPrimAtPath(path).GetChildren())) == 0:
            raise RuntimeError("Asset reference did not load: " + path)
    light = UsdLux.DomeLight.Define(stage, "/World/FillLight")
    light.CreateIntensityAttr(600)
    camera = rep.create.camera(position=(3.0, 3.0, 2.2), look_at=(0, 0, 0.4))
    product = rep.create.render_product(camera, (1280, 720))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)
    for _ in range(20):
        rep.orchestrator.step(rt_subframes=4)
    frame = np.asarray(rgb.get_data())
    if frame.size == 0 or frame.std() < 2:
        raise RuntimeError("Renderer returned an empty or flat image")
    Image.fromarray(frame).save("/tmp/isaac-check.png")
    print("SAFETY_RENDER_OK:", frame.shape, flush=True)
finally:
    sim.close()
