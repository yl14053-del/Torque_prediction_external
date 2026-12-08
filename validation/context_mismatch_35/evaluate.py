#!/usr/bin/env python3
"""Frozen-model context interventions on all trajectories of a legacy collector run.

Only this validation directory and the requested result directory are written.
The expensive history branch is computed once, then reused across context codes.
Preflight checks compare this factorization with model.predict and the force map
with flange_wrench. Every trajectory's own-context result is checked against the
existing inference output. No labels are used to select donors.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from torque_estimation.data import arm_reach, model_features, read_scenes, scene_torque_stats
from torque_estimation.model import flange_wrench
from torque_estimation.model_loading import model_from_checkpoint
from plot_torque_prediction import flange_jacobians
from predict_torque import prefix_end

SUBSETS = ("all", "contact", "free")
SIGNALS = ("motor", "tool", "force")
AXES = (slice(0, 6), slice(6, 12), slice(12, 15))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def setup(threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def force_map(jac, reach):
    scale = np.array([1., 1., 1., reach, reach, reach])
    jt = (jac * scale[None, :, None]).transpose(0, 2, 1)
    u, s, vh = np.linalg.svd(jt, full_matrices=False)
    inverse = (vh.transpose(0, 2, 1) * (s / (s * s + .02 ** 2))[:, None, :]) @ u.transpose(0, 2, 1)
    return inverse[:, :3], s[:, -1]


def independent_branches(model, history, gravity):
    x = model._prepare_input(history)
    b, _, j, _ = x.shape
    recent = model.history(model._channels_first(x))
    t = recent.shape[-1]
    h = recent.reshape(b, j, model.config.width, t).permute(0, 3, 1, 2)
    return h, model.current(x[:, -t:]), model.gravity(gravity)[:, None, None].expand(b, t, j, -1)


def fuse(model, parts, codes):
    h, current, gravity = parts
    n, j, width = codes.shape
    t = h.shape[1]
    hidden = torch.cat((h.expand(n, -1, -1, -1), current.expand(n, -1, -1, -1),
                        gravity.expand(n, -1, -1, -1), codes[:, None].expand(n, t, j, width)), -1)
    hidden = hidden.reshape(n * t, j, model.config.d_model)
    for block in model.blocks:
        hidden = block(hidden)
    return model.output(hidden).reshape(n, t, j, model.config.output_channels)


def load_trajectory(path, scene, model, checkpoint):
    with np.load(path, allow_pickle=False) as z:
        first = prefix_end(z)
        if first is None or first < model.config.history_frames - 1:
            raise ValueError(f"{path}: bad calibration prefix")
        for flag in ("limit_active", "self_collision", "ext_tool_active", "ext_link_active", "cube_in_hand"):
            if z[flag][:first].any():
                raise ValueError(f"{path}: unclean prefix ({flag})")
        if not np.allclose(np.diff(z['time_s']), 1 / checkpoint['sample_hz'], rtol=.002, atol=1e-6):
            raise ValueError(f"{path}: sampling rate mismatch")
        features = model_features(z, scene.reach_m, model.config,
                                  scene_torque_stats(scene, model.config, checkpoint.get('input_torque_stats')))
        names = ('time_s', 'task_phase', 'limit_active', 'self_collision', 'ext_tool_active',
                 'ext_link_active', 'tau_motor', 'tau_ext_tool', 'wrench_tool_flange',
                 'tau_rigid_nominal', 'tau_max', 'gravity_dir_base', 'q')
        data = {k: z[k] for k in names}
    phase = data['task_phase']
    valid = (phase > 0) & (phase != 99) & ~data['limit_active'].astype(bool) & ~data['self_collision'].astype(bool)
    contact = data['ext_tool_active'].astype(bool) | data['ext_link_active'].astype(bool)
    data.update(first=first, features=features, valid=valid, contact=contact)
    return data


@torch.inference_mode()
def prepare(args):
    setup(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    model = model_from_checkpoint(checkpoint, require_shared=True).eval()
    if not hasattr(model.config, 'd_model') or model.config.output_channels != 2:
        raise ValueError('This evaluator requires a two-output concat model')
    scenes = read_scenes(args.dataset, None, normalize_inputs=model.config.normalize_inputs)
    reference = json.loads((args.reference / 'manifest.json').read_text())
    assert reference['checkpoint_sha256'] == sha(args.checkpoint)
    assert Path(reference['dataset']).resolve() == args.dataset.resolve()
    records, bank, cache, signatures = [], [], {}, []
    for scene in scenes:
        meta = json.loads((scene.directory / 'scene.json').read_text())
        keys = {json.dumps(r['params'], sort_keys=True) for r in meta['robots']}
        assert len(keys) == 1
        signatures.append(next(iter(keys)))
        assert 'robot_00.npz' in scene.files and 'robot_01.npz' in scene.files
        for filename in sorted(scene.files):
            path = scene.directory / filename
            d = load_trajectory(path, scene, model, checkpoint)
            prefix = d['features'][:d['first']]
            key = hashlib.sha256(prefix.tobytes()).hexdigest()
            if key not in cache:
                cache[key] = model.encode_context([torch.from_numpy(prefix)])[0].numpy()
            code = cache[key]
            bank.append(code)
            records.append(dict(config=scene.directory.name, trajectory=filename, frames=d['first'],
                                feature_sha256=key, source_sha256=sha(path), source=str(path)))
        print(f"Prepared contexts: {scene.directory.name}", flush=True)
    assert len(set(signatures)) == len(scenes), 'duplicate physical configurations'
    bank = np.stack(bank)
    configs = [s.directory.name for s in scenes]
    ref_indices = [next(i for i, r in enumerate(records) if r['config'] == c and r['trajectory'] == 'robot_00.npz') for c in configs]
    code_checks = []
    for config, ref in zip(configs, ref_indices):
        ix = [i for i, r in enumerate(records) if r['config'] == config]
        code_checks.append(dict(config=config, unique_prefix_feature_hashes=len({records[i]['feature_sha256'] for i in ix}),
                                max_code_abs_difference_from_robot00=float(np.abs(bank[ix]-bank[ref]).max()),
                                prefix_frames=sorted({records[i]['frames'] for i in ix})))
    main_paths = sorted((ROOT/'src/torque_estimation').glob('*.py')) + [ROOT/'scripts/predict_torque_dataset.py', ROOT/'scripts/plot_torque_prediction.py']
    protocol = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=sha(args.checkpoint), checkpoint_epoch=checkpoint['epoch'],
                    architecture=checkpoint['architecture'], dataset=str(args.dataset), reference=str(args.reference),
                    configs=configs, trajectories=len(records), cross_config_predictions=len(records)*len(configs),
                    reference_donor='robot_00.npz of each config; fixed before evaluating labels',
                    same_config_alternate='robot_01.npz except robot_01 targets use robot_00.npz',
                    conditions=configs+['zero_code','same_config_other_record','own_prefix'],
                    subsets=SUBSETS, signals=SIGNALS, force='target-trajectory flange Jacobian; damping .02; fixed reach',
                    metric_mask=reference['metric_mask'], primary_aggregation='pool frames within each target config, then equal target-config weights',
                    mismatch_aggregation='equal mean over all 34 other-config donors per target',
                    paired_bootstrap='10000 resamples of the 35 target-config paired differences; donor bank treated as fixed',
                    precision='CPU float32, TF32 and fused MHA eval fastpath disabled; force and sums float64',
                    chunk=args.chunk, donor_batch=args.donor_batch, threads=args.threads, workers=args.workers,
                    no_refitting=True, code_optimization='cache context-independent branches; verify against unmodified model.predict',
                    source_hashes={str(p.relative_to(ROOT)):sha(p) for p in main_paths}, evaluator_sha256=sha(__file__),
                    parameters_sha256=sha(args.dataset/'parameters.json'), context_checks=code_checks)
    np.savez_compressed(args.output/'contexts.npz', codes=bank, reference_indices=np.array(ref_indices))
    write_json(args.output/'context_records.json', records)
    write_json(args.output/'protocol.json', protocol)
    # Nontrivial checks include a rare impact and off-diagonal/zero context codes.
    checks = []
    robot = json.loads((args.dataset/'parameters.json').read_text())['config']['robot']
    for name, offset in [('scene_0000',0), ('scene_0030',2000), ('scene_0034',2040)]:
        scene = next(s for s in scenes if s.directory.name == name)
        d = load_trajectory(scene.directory/'robot_00.npz', scene, model, checkpoint)
        start = d['first'] + offset; stop = min(start + 128, len(d['features']))
        history = torch.from_numpy(d['features'][None,start-model.config.history_frames+1:stop])
        gravity = torch.from_numpy(d['gravity_dir_base'])[None]
        selected = np.array(ref_indices)[[0, 1, 34]]
        codes = torch.from_numpy(np.concatenate((bank[selected], np.zeros_like(bank[:1])), axis=0))
        cached = fuse(model, independent_branches(model,history,gravity),codes)
        direct = model.predict(history.expand(len(codes),-1,-1,-1),codes,gravity.expand(len(codes),-1))
        nominal = torch.from_numpy(d['tau_rigid_nominal'][None,start:stop]); rated=torch.from_numpy(d['tau_max'])
        aa = torch.stack(model.torques_nm(cached,nominal,rated),-1).numpy()
        bb = torch.stack(model.torques_nm(direct,nominal,rated),-1).numpy()
        maxdiff=float(np.abs(aa-bb).max()); assert maxdiff < .001, maxdiff
        jac=flange_jacobians(robot,d['q'][start:stop]); mapping,_=force_map(jac,scene.reach_m)
        torque=d['tau_ext_tool'][start:stop].astype(float)
        calc=np.einsum('tij,tj->ti',mapping,torque)
        original,_=flange_wrench(torch.from_numpy(torque),torch.from_numpy(jac),scene.reach_m)
        fdiff=float(np.abs(calc-original.numpy()[:,:3]).max());assert fdiff < 1e-8,fdiff
        checks.append(dict(config=name,offset=offset,cached_vs_direct_max_nm=maxdiff,force_map_max_n=fdiff))
    write_json(args.output/'preflight.json',checks)
    print('Preflight passed:',checks,flush=True)
    return protocol


def initialize(protocol, output):
    global STATE
    setup(protocol['threads'])
    checkpoint=torch.load(protocol['checkpoint'],map_location='cpu',weights_only=True)
    model=model_from_checkpoint(checkpoint,require_shared=True).eval()
    scenes=read_scenes(Path(protocol['dataset']),None,normalize_inputs=model.config.normalize_inputs)
    records=json.loads((Path(output)/'context_records.json').read_text())
    with np.load(Path(output)/'contexts.npz') as z:
        codes=z['codes']; references=codes[z['reference_indices']]
    index={(r['config'],r['trajectory']):i for i,r in enumerate(records)}
    robot=json.loads((Path(protocol['dataset'])/'parameters.json').read_text())['config']['robot']
    STATE=protocol,Path(output),checkpoint,model,{s.directory.name:s for s in scenes},records,codes,references,index,robot


def finish(acc, counts):
    result={}
    for si,subset in enumerate(SUBSETS):
        n=int(counts[si]); assert n>0
        result[subset]=dict(frames=n)
        for metric in ('abs','sq','bias','delta'):
            value=acc[metric][si]/n
            key={'abs':'mae','sq':'rmse','bias':'bias_per_axis','delta':'prediction_change_mae'}[metric]
            if metric in ('abs','sq','delta'):
                v=np.stack([value[:,a].mean(-1) for a in AXES],-1)
                if metric=='sq':v=np.sqrt(v)
                result[subset][key]=v.tolist()
            else:result[subset][key]=value.tolist()
        result[subset]['mae_per_axis']=(acc['abs'][si]/n).tolist()
    return result


@torch.inference_mode()
def evaluate_scene(name):
    protocol,out,checkpoint,model,scenes,records,codes,references,index,robot=STATE
    scene=scenes[name]; nc=len(protocol['conditions']);own=nc-1
    accumulated={k:np.zeros((3,nc,15)) for k in ('abs','sq','bias','delta')};counts=np.zeros(3,dtype=np.int64)
    cases=[];t0=time.monotonic();reference_max=np.zeros(3);max_metric_diff=0.
    for file in sorted(scene.files):
        src=scene.directory/file; d=load_trajectory(src,scene,model,checkpoint)
        ri=index[name,file];assert sha(src)==records[ri]['source_sha256']
        alt='robot_00.npz' if file=='robot_01.npz' else 'robot_01.npz'
        bank=torch.from_numpy(np.concatenate((references,np.zeros_like(codes[:1]),codes[index[name,alt]][None],codes[ri][None]),0))
        truth=np.concatenate((d['tau_motor'],d['tau_ext_tool'],d['wrench_tool_flange'][:,:3]),-1).astype(float)
        saved_path=Path(protocol['reference'])/name/file
        with np.load(saved_path) as z:
            saved_frames=z['frame_index'];assert np.array_equal(z['time_s'],d['time_s'][saved_frames])
            assert np.array_equal(z['valid_mask'],d['valid'][saved_frames])
            saved=np.concatenate((z['tau_motor'],z['tau_ext_tool'],z['wrench_tool_flange'][:,:3]),-1)
        first=d['first'];assert saved_frames[0]==first
        last=int(np.flatnonzero(d['valid'])[-1])+1
        gravity=torch.from_numpy(d['gravity_dir_base'])[None];rated=torch.from_numpy(d['tau_max'])
        local={k:np.zeros_like(v) for k,v in accumulated.items()};nn=np.zeros(3,dtype=np.int64)
        for start in range(first,last,protocol['chunk']):
            stop=min(start+protocol['chunk'],last)
            valid=d['valid'][start:stop];contact=d['contact'][start:stop]
            if not valid.any():continue
            history=torch.from_numpy(d['features'][None,start-model.config.history_frames+1:stop])
            parts=independent_branches(model,history,gravity)
            nominal=torch.from_numpy(d['tau_rigid_nominal'][None,start:stop])
            torque=[]
            for pos in range(0,nc,protocol['donor_batch']):
                z=fuse(model,parts,bank[pos:pos+protocol['donor_batch']])
                motor,tool=model.torques_nm(z,nominal,rated)
                torque.append(torch.cat((motor,tool),-1).numpy())
            torque=np.concatenate(torque,0).astype(float)
            jac=flange_jacobians(robot,d['q'][start:stop]);mapping,_=force_map(jac,scene.reach_m)
            force=np.einsum('tij,ctj->cti',mapping,torque[:,:,6:])
            pred=np.concatenate((torque,force),-1);assert np.isfinite(pred).all()
            refdiff=np.abs(pred[own,valid]-saved[start-first:stop-first][valid])
            reference_max=np.maximum(reference_max,[refdiff[:,a].max() for a in AXES])
            if reference_max.max()>.005:raise ValueError(f'Own-context reproduction failed {name}/{file}: {reference_max}')
            error=pred-truth[None,start:stop];delta=np.abs(pred-pred[own:own+1])
            for si,mask in enumerate((valid,valid&contact,valid&~contact)):
                e=error[:,mask];nn[si]+=int(mask.sum())
                local['abs'][si]+=np.abs(e).sum(1);local['sq'][si]+=(e*e).sum(1)
                local['bias'][si]+=e.sum(1);local['delta'][si]+=delta[:,mask].sum(1)
        metrics=finish(local,nn)
        previous=json.loads(saved_path.with_suffix('.json').read_text())['metrics']
        for subset in SUBSETS:
            assert metrics[subset]['frames']==previous[subset]['tau_motor']['frames']
            for ki,key in enumerate(('tau_motor','tau_ext_tool','force')):
                diff=abs(metrics[subset]['mae'][own][ki]-previous[subset][key]['mae'])
                max_metric_diff=max(max_metric_diff,diff)
                assert diff<.0001,(name,file,subset,key,diff)
        cases.append(dict(trajectory=file,metrics={s:{k:v for k,v in m.items() if k not in ('bias_per_axis','mae_per_axis')} for s,m in metrics.items()}))
        for k in accumulated:accumulated[k]+=local[k]
        counts+=nn
    row=dict(config=name,trajectories=len(cases),elapsed_seconds=time.monotonic()-t0,
             metrics=finish(accumulated,counts),reference_prediction_max_difference=reference_max.tolist(),
             reference_mae_max_difference=max_metric_diff,cases=cases)
    write_json(out/(name+'.json'),row)
    return name,row['elapsed_seconds'],reference_max.tolist()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('checkpoint',type=Path);p.add_argument('dataset',type=Path)
    p.add_argument('reference',type=Path);p.add_argument('output',type=Path)
    p.add_argument('--workers',type=int,default=8);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--chunk',type=int,default=256);p.add_argument('--donor-batch',type=int,default=4)
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--resume',action='store_true')
    a=p.parse_args()
    for key in ('checkpoint','dataset','reference','output'):setattr(a,key,getattr(a,key).resolve())
    if a.resume:
        protocol=json.loads((a.output/'protocol.json').read_text())
        assert sha(a.checkpoint)==protocol['checkpoint_sha256']
        assert sha(__file__)==protocol['evaluator_sha256']
        assert str(a.dataset)==protocol['dataset'] and str(a.reference)==protocol['reference']
    else:
        a.output.mkdir(parents=True,exist_ok=False)
        protocol=prepare(a)
    if a.prepare_only:return
    pending=[name for name in protocol['configs'] if not (a.output/(name+'.json')).exists()]
    started=time.monotonic();completed=len(protocol['configs'])-len(pending)
    with ProcessPoolExecutor(max_workers=protocol['workers'],mp_context=mp.get_context('spawn'),
                             initializer=initialize,initargs=(protocol,str(a.output))) as pool:
        jobs=[pool.submit(evaluate_scene,name) for name in pending]
        for job in as_completed(jobs):
            name,elapsed,diff=job.result();completed+=1
            progress=dict(completed_configs=completed,total_configs=len(protocol['configs']),last=name,
                          wall_seconds=time.monotonic()-started,last_config_seconds=elapsed,
                          last_reference_prediction_max_difference=diff)
            write_json(a.output/'progress.json',progress);print(json.dumps(progress),flush=True)
    assert sha(a.checkpoint)==protocol['checkpoint_sha256']
    assert all(sha(ROOT/k)==v for k,v in protocol['source_hashes'].items())
    write_json(a.output/'completion.json',dict(configs=len(protocol['configs']),trajectories=protocol['trajectories'],
                                              cross_config_predictions=protocol['cross_config_predictions'],
                                              checkpoint_and_main_sources_unchanged=True,wall_seconds=time.monotonic()-started))


if __name__=='__main__':main()
