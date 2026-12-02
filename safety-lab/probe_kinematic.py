"""Short isolated check of Isaac 6.2 kinematic transform inputs."""
from pathlib import Path
import json
import modal
from isaac_app import build_image

app = modal.App('isaac-kinematic-probe', include_source=False)

image = build_image().add_local_file(Path(__file__), '/root/probe_kinematic.py') if modal.is_local() else None

@app.function(image=image, gpu='L40S', cpu=4, memory=32768, timeout=180, startup_timeout=180,
              max_containers=1, min_containers=0, single_use_containers=True)
def probe():
    import subprocess
    script = '''
from isaacsim import SimulationApp
sim=SimulationApp({"headless":True,"width":320,"height":240})
import json, numpy as np, warp as wp, omni.usd
from pxr import UsdGeom, UsdPhysics, Gf
from isaacsim.core.simulation_manager import SimulationManager
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.backend as backend_utils
from isaacsim.core.experimental.prims import XformPrim
SimulationManager.setup_simulation(dt=1/60,device="cpu")
stage=omni.usd.get_context().get_stage()
cube=UsdGeom.Cube.Define(stage,"/World/Box")
cube.CreateSizeAttr(.1)
op=cube.AddTranslateOp();op.Set(Gf.Vec3d(0,0,1))
UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim()).CreateKinematicEnabledAttr().Set(True)
xf=XformPrim("/World/Box")
app_utils.play()
for _ in range(5):sim.update()
view=SimulationManager.get_physics_simulation_view().create_rigid_body_view("/World/Box")
indices=wp.array([0],dtype=wp.int32,device="cpu")
results=[]
for mode in ("usd", "fabric"):
    op.Set(Gf.Vec3d(0,0,1))
    with backend_utils.use_backend("usdrt"):xf.set_world_poses(positions=[[0,0,1]])
    view.set_transforms(wp.array([[0,0,1,0,0,0,1]],dtype=wp.float32,device="cpu"),indices)
    for _ in range(4):sim.update()
    samples=[]
    for i in range(1,61):
        target=[i*.002,0,1]
        if mode=="usd":op.Set(Gf.Vec3d(*target))
        else:
            with backend_utils.use_backend("usdrt"):xf.set_world_poses(positions=[target])
        sim.update()
        with backend_utils.use_backend("fabric"):scene=xf.get_world_poses()[0].numpy()[0].tolist()
        samples.append({"target":target,"physical":view.get_transforms().numpy()[0,:3].tolist(),"scene":scene,"velocity":view.get_velocities().numpy()[0,:3].tolist()})
    results.append({"mode":mode,"samples":samples})
print("PROBE_EVENT:"+json.dumps(results),flush=True)
sim.close()
'''
    result = subprocess.run(['python','-u','-c',script], capture_output=True, text=True, timeout=150)
    events = [json.loads(line[len('PROBE_EVENT:'):]) for line in result.stdout.splitlines() if line.startswith('PROBE_EVENT:')]
    return {'code':result.returncode, 'results':events, 'log':result.stdout[-7000:], 'stderr':result.stderr[-4000:]}

@app.local_entrypoint()
def main():
    result=probe.remote()
    Path(__file__).with_name('results').joinpath('kinematic-probe.json').write_text(json.dumps(result,indent=2))
    print('Exit:',result['code'])
    for group in result['results']:
        for run in group:
            import math
            print(run['mode'], 'final',run['samples'][-1], 'target error',max(math.dist(s['target'],s['physical']) for s in run['samples']), 'scene error',max(math.dist(s['scene'],s['physical']) for s in run['samples']))
    if not result['results']:print(result['log'], result['stderr'])
