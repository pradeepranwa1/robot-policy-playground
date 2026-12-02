"""Interactive G1 Factory: native GR00T adapter, Homie v2 balance, explicit resets."""
import base64
import hashlib
import io
import json
from pathlib import Path
import sys
import time

from config import MODEL_ID, MODEL_REVISION, CODE_REVISION, FACTORY_REVISION, ARENA_REVISION, TASK

EVENT_STDOUT = sys.stdout

def emit(event):
    EVENT_STDOUT.write('HUMANOID_EVENT:' + json.dumps(event) + '\n')
    EVENT_STDOUT.flush()

def control(path):
    return json.loads(Path(path).read_text())

def preserve_world(manager):
    """Keep upstream termination diagnostics but suppress their automatic scene reset."""
    original_compute = manager.compute
    def compute():
        result = original_compute()
        return result & False
    manager.compute = compute

class Playground:
    def __init__(self, env, policy, request, control_path):
        self.env, self.policy = env, policy
        self.request, self.control_path = request, control_path
        self.world_id, self.world_step, self.obs = None, 0, None
        self.initial = 42
        self.base = env.unwrapped
        preserve_world(self.base.termination_manager)
        self.start_height = None
        self.inference_ms = None

    def state(self):
        robot = self.base.scene['robot'].data
        h = hashlib.sha256()
        for tensor in (robot.root_state_w, robot.joint_pos, robot.joint_vel):
            h.update(tensor.detach().cpu().numpy().tobytes())
        for obj in self.base.scene.rigid_objects.values():
            h.update(obj.data.root_state_w.detach().cpu().numpy().tobytes())
        tm = self.base.termination_manager
        success = bool(tm.get_term('success')[0].item()) if 'success' in tm.active_terms else False
        height = float(robot.root_pos_w[0,2].item())
        return {'world_id': self.world_id, 'world_step': self.world_step,
                'world_state_hash': h.hexdigest(), 'benchmark_success': success,
                'base_world_z_m': round(height, 4), 'simulation_seconds': round(self.world_step*self.base.step_dt, 3)}

    def frame(self):
        import numpy as np
        from PIL import Image, ImageDraw
        head = self.obs['camera_obs']['robot_head_cam_rgb'][0].detach().cpu().numpy()
        if head.shape != (480, 640, 3):
            raise ValueError(f'Expected native 640×480 head camera, received {head.shape}')
        # The model sees the untouched native head camera. Resize only the observer view.
        view = self.env.render()
        if view is None:
            raise RuntimeError('Observer camera did not produce an image')
        a = Image.fromarray(np.asarray(view)[..., :3].astype(np.uint8)).resize((640,480))
        b = Image.fromarray(head.astype(np.uint8))
        image = Image.new('RGB', (1280,480)); image.paste(a,(0,0)); image.paste(b,(640,0))
        draw = ImageDraw.Draw(image)
        draw.rectangle((0,0,1280,24), fill='#101915')
        draw.text((12,6), 'OBSERVER - Unitree G1', fill='white')
        draw.text((652,6), 'ROBOT HEAD CAMERA - input to GR00T', fill='white')
        stream = io.BytesIO(); image.save(stream,format='JPEG',quality=82)
        return np.asarray(image), base64.b64encode(stream.getvalue()).decode()

    def reset(self, req):
        self.initial = int(req['initial_state'])
        self.obs, _ = self.env.reset(seed=self.initial)
        self.policy.reset()
        self.world_id = req['reset_id']; self.world_step = 0
        self.start_height = float(self.base.scene['robot'].data.root_pos_w[0,2].item())
        # Warm the observer render product without stepping simulation physics.
        for _ in range(3):
            _, frame = self.frame()
        emit({'type':'scene_loaded', 'phase':'ready', 'world_loaded':True,
              'scene':'box', 'initial_state':self.initial, 'task':TASK, 'frame':frame, 'step':0,
              **self.state(), 'message':'G1 factory loaded. The world stays in place between instructions.'})

    def run(self, req):
        import numpy as np
        import torch
        import imageio.v2 as imageio
        if req['world_id'] != self.world_id:
            raise ValueError('The world changed; send the instruction again')
        start = self.state(); wall_start = time.monotonic()
        output = Path('/cache/runs')/req['run_id']; output.mkdir(parents=True,exist_ok=True)
        fps = 1/self.base.step_dt/2
        writer = imageio.get_writer(output/'replay.mp4',fps=fps,codec='libx264',quality=8)
        image, frame = self.frame(); writer.append_data(image)
        emit({'type':'frame', 'frame':frame, 'step':0, **start})
        prompt = req['prompt']; prompt_history = [{'step':0,'prompt':prompt}]
        self.policy.reset(); self.policy.set_task_description(prompt)
        benchmark_ever = start['benchmark_success']; paused = False
        reason = 'time_limit'; frames = 1
        try:
            while time.time() < self.request['expires_at'] - 8:
                cmd = control(self.control_path)
                if cmd.get('mode') in ('end_attempt','stop_session'):
                    reason = 'stopped'; break
                if cmd.get('mode') == 'pause':
                    if not paused:
                        emit({'type':'status','phase':'paused','message':'Paused. Simulation time and the robot are frozen.', **self.state()})
                    paused = True; time.sleep(.15); continue
                new_prompt = cmd.get('prompt',prompt).strip() or prompt
                if paused or new_prompt != prompt:
                    self.policy.reset(); self.policy.set_task_description(new_prompt)
                    if new_prompt != prompt:
                        prompt_history.append({'step':self.world_step-start['world_step'],'prompt':new_prompt})
                    prompt = new_prompt; paused = False
                    emit({'type':'status','phase':'running','prompt':prompt,'message':'Following the instruction from the current position.'})
                t0 = time.monotonic()
                with torch.no_grad():
                    action = self.policy.get_action(self.env, self.obs)
                infer_ms = round(1000*(time.monotonic()-t0))
                if infer_ms > 50: self.inference_ms = infer_ms
                if not torch.isfinite(action).all():
                    raise ValueError('Model returned non-finite actions')
                latest = control(self.control_path)
                if latest.get('mode') != 'run' or latest.get('prompt',prompt).strip() != prompt:
                    self.policy.reset(); continue
                if time.time() >= self.request['expires_at'] - 8:
                    break
                with torch.no_grad():
                    self.obs, _, _, _, _ = self.env.step(action)
                self.world_step += 1
                snapshot = self.state(); benchmark_ever |= snapshot['benchmark_success']
                step = self.world_step-start['world_step']
                if step % 2 == 0:
                    image, frame = self.frame(); writer.append_data(image); frames += 1
                    emit({'type':'frame','frame':frame,'phase':'running','step':step,
                          'prompt':prompt,'elapsed':round(time.monotonic()-wall_start,1),
                          'inference_ms':self.inference_ms, **snapshot})
                # Freeze after a large base-height drop so the failed state can be inspected.
                if snapshot['base_world_z_m'] < self.start_height - .35:
                    reason = 'fall_detected'; break
        finally:
            writer.close()
        final = self.state()
        report = {'run_id':req['run_id'],'session_id':self.request['session_id'],'reason':reason,
                  'interaction_mode':'continuous','steps':self.world_step-start['world_step'],
                  'world_start_step':start['world_step'],'world_end_step':self.world_step,
                  'start_state_hash':start['world_state_hash'],'end_state_hash':final['world_state_hash'],
                  'world_id':self.world_id,'benchmark_success':final['benchmark_success'],
                  'benchmark_ever_met':benchmark_ever,'base_world_z_m':final['base_world_z_m'],
                  'task':TASK,'scene':'box','initial_state':self.initial,'prompt_history':prompt_history,
                  'model':MODEL_ID,'model_revision':MODEL_REVISION,'code_revision':CODE_REVISION,
                  'factory_revision':FACTORY_REVISION,'arena_revision':ARENA_REVISION,
                  'embodiment':'Unitree G1 / NEW_EMBODIMENT','balance_controller':'Homie v2',
                  'execution_horizon':40,'wall_seconds':round(time.monotonic()-wall_start,2),
                  'video_fps':fps,'video_frames':frames,'simulation_seconds':final['simulation_seconds']-start['simulation_seconds'],
                  'note':'Original box-lift success is informational. No automatic world resets. Pause freezes simulated time; it is not a physical emergency-stop test.'}
        (output/'report.json').write_text(json.dumps(report,indent=2))
        with (output/'replay.mp4').open('rb') as f:
            index=0
            while chunk:=f.read(512*1024):
                emit({'type':'video_chunk','run_id':req['run_id'],'index':index,'data':base64.b64encode(chunk).decode()}); index+=1
        emit({'type':'complete',**report,'video_chunks':index,'video_bytes':(output/'replay.mp4').stat().st_size})
        return reason

    def serve(self):
        processed=set()
        emit({'type':'session_ready','phase':'ready','session_ready':True,'world_loaded':False,'message':'G1 and GR00T ready. Load the factory scene to begin.'})
        while time.time() < self.request['expires_at'] - 8:
            cmd=control(self.control_path)
            if cmd.get('mode') == 'stop_session':
                emit({'type':'session_ended','reason':'stopped'}); return
            if cmd.get('mode') == 'reset_scene' and cmd['reset']['reset_id'] not in processed:
                processed.add(cmd['reset']['reset_id']); self.reset(cmd['reset'])
                emit({'type':'session_ready','phase':'ready','session_ready':True,'world_loaded':True,'attempt_active':False})
            elif cmd.get('mode') == 'run' and cmd.get('attempt',{}).get('run_id') not in processed:
                req=cmd['attempt']; processed.add(req['run_id']); reason=self.run(req)
                emit({'type':'session_ready','phase':'ready','session_ready':True,'world_loaded':True,'attempt_active':False,
                      'message':('Robot base dropped sharply. Inspect the replay or reset the scene.' if reason == 'fall_detected' else 'Instruction recorded. The world is preserved for the next instruction.'), **self.state()})
            time.sleep(.1)
        emit({'type':'session_ended','reason':'time_limit'})


def main(request_path, control_path):
    request=json.loads(Path(request_path).read_text())
    sys.stdout=sys.stderr  # Kit and upstream log output must not corrupt the event transport.
    from isaaclab_arena.cli.isaaclab_arena_cli import get_isaaclab_arena_cli_parser
    from isaaclab_arena.utils.isaaclab_utils.simulation_app import SimulationAppContext
    sys.argv=[sys.argv[0],'--viz','none','--device','cpu','--enable_cameras','--seed','42',
              '--external_environment_class_path',f'g1_factory.environments.{TASK}:{TASK}',TASK,
              '--embodiment','g1_factory_wbc_joint']
    parser=get_isaaclab_arena_cli_parser(); args,_=parser.parse_known_args()
    with SimulationAppContext(args):
        from isaaclab_arena_environments.cli import get_isaaclab_arena_environments_cli_parser, get_arena_builder_from_cli
        from isaaclab_arena_gr00t.policy.gr00t_remote_closedloop_policy import Gr00tRemoteClosedloopPolicy, Gr00tRemoteClosedloopPolicyCfg
        parser=get_isaaclab_arena_environments_cli_parser(parser); args=parser.parse_args()
        builder=get_arena_builder_from_cli(args)
        cfg,kwargs=builder.compose_manager_cfg()
        cfg.viewer.eye=(-1.2,3.0,1.8);cfg.viewer.lookat=(1.0,0.0,-.1);cfg.viewer.resolution=(640,480)
        cfg.video_recorder.window_width=640;cfg.video_recorder.window_height=480
        cfg.video_recorder.backend_source='renderer'
        env=builder.make_registered(env_cfg=cfg,env_kwargs=kwargs,render_mode='rgb_array')
        policy=Gr00tRemoteClosedloopPolicy(Gr00tRemoteClosedloopPolicyCfg(
            policy_config_yaml_path=f'g1_factory/configs/gr00t/policy/{TASK}_closedloop_config.yaml',
            policy_device='cpu',num_envs=1,remote_host='127.0.0.1',remote_port=5555))
        try:
            Playground(env,policy,request,control_path).serve()
        finally:
            policy.close();env.close()

if __name__=='__main__':
    import traceback
    try:
        main(*sys.argv[1:])
    except Exception:
        emit({'type':'error','message':traceback.format_exc()})
        raise
