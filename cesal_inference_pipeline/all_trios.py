"""Q-BAT and hybrid over every edge trio — the OpenStack rows the paper reports (mean over all trios).

The deployed edge runs one trio (configs/inference/<dataset>.yaml, `run.py infer`). The reported
OpenStack Q-BAT and hybrid are the mean over every trio of the BAT learners, so the result does
not rest on one trio:

1. score : each learner scores the test blocks twice, in full precision and quantized. The
           quantized model is the A8W4 arithmetic exported to the .pte (torchao's
           int8_dynamic_activation_int4_weight) in plain PyTorch: every Linear uses its int4
           symmetric group-32 weight, dequantized (int4_weight), and its input is fake-quantized to
           int8 per token, asymmetric (_int8_per_token), as torchao computes them. On the GPU when
           there is one, else on the CPU. Block score = highest Eq. 2 energy over the block's real
           events (padding excluded), then over its inputs when a long block was cut into several.
           Each learner keeps its BAT threshold unchanged (the paper's edge protocol). Scores are
           cached per learner.
2. trios : Q-BAT = 2 of 3 quantized learners; hybrid = run.py's routing (Mahalanobis distance of
           the trio's 3 scores from its thresholds, covariance of the trio's test scores; the
           routing_tolerance share closest to the thresholds goes to the cloud BAT = majority of all
           full-precision learners; singular covariance -> the edge's predicted anomalies, as
           run.py). Trios never include a learner whose F1 is 0 in full precision or quantized.

run.py runs it in the cloud environment (GPU); any environment with torch works:
  python -m cesal_inference_pipeline.all_trios --training-config T.yaml --inference-config I.yaml
Writes trios/{scores/<learner>.npz, trios.csv, trios.json} beside the cloud thresholds (outputs/<dataset>/s<seed>/).
"""
import argparse
import copy
import csv
import itertools
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import yaml

from cesal_core.data.loaders import get_loader_segment
from cesal_core.utils import steps
from cesal_core.utils.config import load_config, setup_logging
from cesal_core.utils.energy import energy_temperature, group_max, split_blocks
from cesal_core.utils.reproducibility import sha256
from cesal_core.utils.steps import StepReporter

_ABOUT = """
Score every BAT learner on the test blocks in full precision and quantized, then evaluate
Q-BAT (2 of 3 at the edge) and the hybrid (routed share re-checked by the cloud BAT) for
every trio of learners. The reported rows are the means over all trios.
"""

_BATCH = 16   # inputs per batch (activation quantization is per token, so batching changes nothing)
_SCORER = 'a8w4-replica'   # cache tag of the scores this module computes
_INT4 = (-8, 7)            # int4 weight range (torchao: int8 storage, quant_min -8, quant_max 7)
_GROUP = 32                # weights per quantization group along the input dimension


def test_blocks(cfg: dict):
    """The test inputs exactly as the edge stage builds them: (inputs [n, win, c] float32,
    real-event mask [n, win], each input's block index or None, block labels [n_blocks])."""
    loader = get_loader_segment(cfg, 'test')
    xs, ts = zip(*[(x.numpy(), t.numpy()) for x, t in loader])
    X, T = np.concatenate(xs).astype(np.float32), np.concatenate(ts).reshape(-1, cfg['win_size'])
    groups = getattr(getattr(loader, 'dataset', None), 'input_groups', None)
    groups = np.asarray(groups) if split_blocks(groups) else None
    real = T >= 0
    y = group_max(np.where(real, T, 0).max(axis=1).astype(int), groups)
    return X, real, groups, (y > 0).astype(int)


def int4_weight(w):
    """A Linear weight [out, in] (float32) after torchao's int4 symmetric per-group quantization and
    dequantization (choose_qparams_affine SYMMETRIC, block (1, 32), quant range -8..7, eps = float32
    eps; quantize_affine; dequantize_affine)."""
    import torch
    lo, hi = _INT4
    g = w.reshape(w.shape[0], -1, _GROUP)
    amax = torch.max(-torch.clamp(g.amin(-1, keepdim=True), max=0), torch.clamp(g.amax(-1, keepdim=True), min=0))
    scale = torch.clamp(amax / (float(hi - lo) / 2), min=torch.finfo(torch.float32).eps)
    q = torch.clamp(torch.round(g * (1.0 / scale)), lo, hi).to(torch.int8)
    return (q.to(torch.int32).to(torch.float32) * scale).reshape(w.shape)


def _int8_per_token(module, args):
    """Forward pre-hook: a Linear's input after torchao's int8 asymmetric per-token quantization and
    dequantization (_int8_asymm_per_token_quant: min/max over the last dim with 0 kept, scale = range /
    255 in float32 clamped at float32 eps and held as float64, integer zero point)."""
    import torch
    x = args[0]
    lo = torch.clamp(x.amin(-1, keepdim=True), max=0)
    hi = torch.clamp(x.amax(-1, keepdim=True), min=0)
    scale32 = torch.clamp((hi - lo) / 255.0, min=torch.finfo(torch.float32).eps)
    zero = torch.clamp(-128 - torch.round(lo / scale32), -128, 127).to(torch.int64)
    scale = scale32.to(torch.float64)
    q = torch.clamp(torch.round(x * (1.0 / scale)) + zero, -128, 127)
    return ((q.to(torch.int32) - zero.to(torch.int32)).to(torch.float32) * scale).to(torch.float32),


def quantized_replica(fp):
    """A copy of the full-precision wrapper with the A8W4 arithmetic of the exported .pte."""
    import torch
    q = copy.deepcopy(fp)
    for module in q.modules():
        if isinstance(module, torch.nn.Linear):
            if module.weight.shape[1] % _GROUP:
                raise ValueError(f'Linear input size {module.weight.shape[1]} is not a multiple of {_GROUP}')
            with torch.no_grad():
                module.weight.copy_(int4_weight(module.weight))
            module.register_forward_pre_hook(_int8_per_token)
    return q.eval()


def learner_scores(ckpt: str, layers: int, cfg: dict, X, real, groups, device='cpu'):
    """(full-precision, quantized) block scores of one learner."""
    import torch
    from cesal_core.models.EMAT import EMAT
    from quantization.qbat_export import _ExportableEMAT

    emat = EMAT(win_size=cfg['win_size'], enc_in=cfg['input_c'],
                c_out=cfg.get('output_c', cfg['input_c']), e_layers=layers)
    emat.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    fp = _ExportableEMAT(emat, win_size=cfg['win_size'],
                         temperature=energy_temperature(layers)).eval()
    q = quantized_replica(fp)
    fp, q = fp.to(device), q.to(device)
    Xt = torch.from_numpy(X)

    def block(model):
        with torch.no_grad():
            e = torch.cat([model(Xt[i:i + _BATCH].to(device)).reshape(-1, cfg['win_size']).cpu()
                           for i in range(0, len(Xt), _BATCH)]).numpy()
        return group_max(np.where(real, e, -np.inf).max(axis=1), groups)
    return block(fp), block(q)


def _prf(y, p):
    """Per row of predictions p [..., n]: (F1, P, R, accuracy, FP, FN) in percent / counts."""
    tp = ((p == 1) & (y == 1)).sum(-1); fp = ((p == 1) & (y == 0)).sum(-1)
    fn = ((p == 0) & (y == 1)).sum(-1); tn = ((p == 0) & (y == 0)).sum(-1)
    f1 = np.where(tp > 0, 200 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)
    pr = np.where(tp + fp > 0, 100 * tp / np.maximum(tp + fp, 1), 0.0)
    rc = np.where(tp + fn > 0, 100 * tp / np.maximum(tp + fn, 1), 0.0)
    acc = 100 * (tp + tn) / max(p.shape[-1], 1)
    return f1, pr, rc, acc, fp, fn


def trio_table(y, names, thr, s_fp, s_q, ratio=0.1, distance='ma'):
    """Every eligible trio's edge and hybrid result. s_fp, s_q: [n_learners, n_blocks]."""
    d_fp = (s_fp > thr[:, None]).astype(int)
    d_q = (s_q > thr[:, None]).astype(int)
    f_fp, f_q = _prf(y, d_fp)[0], _prf(y, d_q)[0]
    keep = np.where((f_fp > 0) & (f_q > 0))[0]
    bat = (d_fp.sum(0) >= len(d_fp) // 2 + 1).astype(int)       # cloud: majority of all learners
    N = len(y)
    n_route = int(N * ratio)
    trios = np.array(list(itertools.combinations(keep, 3)))
    edge_all, hyb_all = [], []
    chunk = max(1, int(2e8 // max(N * 9 * 8, 1)))
    for c in range(0, len(trios), chunk):
        tr = trios[c:c + chunk]
        X = s_q[tr]                                              # [t, 3, N]
        D = X - thr[tr][:, :, None]
        edge = (d_q[tr].sum(1) >= 2).astype(int)
        hyb = edge.copy()
        if distance == 'eu':
            d2 = (D ** 2).sum(1)
            singular = np.zeros(len(tr), bool)
        else:
            Xc = X - X.mean(2, keepdims=True)
            cov = Xc @ Xc.transpose(0, 2, 1) / (N - 1)
            inv = np.zeros_like(cov)
            singular = np.zeros(len(tr), bool)
            try:
                inv = np.linalg.inv(cov)
            except np.linalg.LinAlgError:
                for j in range(len(tr)):                         # only the singular trios fall back
                    try:
                        inv[j] = np.linalg.inv(cov[j])
                    except np.linalg.LinAlgError:
                        singular[j] = True
            d2 = np.einsum('niw,nij,njw->nw', D, inv, D)
        routed = np.argsort(d2, axis=1, kind='stable')[:, :n_route]
        for j in range(len(tr)):
            r = np.where(edge[j] == 1)[0] if singular[j] else routed[j]
            hyb[j, r] = bat[r]
        edge_all.append(edge)
        hyb_all.append(hyb)
    edge = np.concatenate(edge_all) if edge_all else np.zeros((0, N), int)
    hyb = np.concatenate(hyb_all) if hyb_all else np.zeros((0, N), int)
    excluded = [names[i] for i in range(len(names)) if i not in set(keep.tolist())]
    return trios, _prf(y, edge), _prf(y, hyb), _prf(y, bat), excluded


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--training-config', required=True)
    parser.add_argument('--inference-config', required=True)
    parser.add_argument('--threads', type=int, default=os.cpu_count() or 1)
    args = parser.parse_args()

    import torch
    torch.set_num_threads(args.threads)
    torch.backends.cuda.matmul.allow_tf32 = False   # full float32 arithmetic on the GPU
    torch.backends.cudnn.allow_tf32 = False
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    train = load_config(args.training_config)
    infer = load_config(args.inference_config)
    dataset = train['dataset']
    thr_path = Path(train['threshold_output'])
    out = thr_path.parent / 'trios'          # outputs/<dataset>/s<seed>/trios
    (out / 'scores').mkdir(parents=True, exist_ok=True)
    thresholds = {m['name']: float(m['threshold']) for m in yaml.safe_load(thr_path.read_text())['models']}
    names = [f'e{e}_k{k}_l{l}_b{b}' for e, k, l, b in itertools.product(
        train['num_epochs'], train['k'], train['e_layer_num'], train['batch_size'])]

    rep = StepReporter('trios', dataset=dataset, steps=steps.TRIOS_STEPS, about=_ABOUT)

    with rep.step('score') as st:
        st.detail('config', f'{args.training_config} + {args.inference_config}')
        st.detail('learners', len(names))
        st.detail('thresholds', str(thr_path))
        st.detail('device', device if device == 'cuda' else f'cpu ({args.threads} threads)')
        st.phase('building the test blocks as the edge stage does')
        X, real, groups, y = test_blocks(infer)
        st.detail('test blocks', f'{len(y):,} ({int(y.sum()):,} abnormal; {len(X):,} inputs)')
        st.expect('learners', len(names))
        s_fp, s_q, thr = [], [], []
        for name in names:
            st.progress_note(name)
            ckpt = Path(train['model_save_path']) / f'{dataset}_{name}_checkpoint.pth'
            key = f'{dataset}_{name}'
            if key not in thresholds:
                raise KeyError(f'No threshold for {key} in {thr_path}')
            digest = sha256(ckpt)
            cache = out / 'scores' / f'{name}.npz'
            hit = None
            if cache.exists():
                z = np.load(cache)
                if (str(z['checkpoint_sha256']) == digest and len(z['fp']) == len(y)
                        and 'scorer' in z.files and str(z['scorer']) == _SCORER):
                    hit = (z['fp'], z['q'])
            if hit is None:
                t0 = time.monotonic()
                layers = int(name.split('_l')[1].split('_')[0])
                hit = learner_scores(str(ckpt), layers, train, X, real, groups, device)
                tmp = cache.with_suffix('.tmp.npz')
                np.savez(tmp, fp=hit[0], q=hit[1], threshold=thresholds[key], checkpoint_sha256=digest,
                         scorer=_SCORER, device=device)
                os.replace(tmp, cache)
                logging.debug('%s scored in %.0f s', name, time.monotonic() - t0)
            s_fp.append(hit[0]); s_q.append(hit[1]); thr.append(thresholds[key])
            st.tick('learners')
        s_fp, s_q, thr = np.array(s_fp), np.array(s_q), np.array(thr)
        st.outcome(**{'learners scored': len(names), 'score cache': str(out / 'scores')})

    with rep.step('trios') as st:
        ratio = float(infer.get('routing_tolerance', 0.1))
        distance = infer.get('routing_distance', 'ma')
        st.detail('routed to the cloud', f'{ratio * 100:.0f}% of blocks ({distance})')
        trios, edge, hyb, bat, excluded = trio_table(y, names, thr, s_fp, s_q, ratio, distance)
        deployed = tuple(m['name'][len('qbat_'):] if m['name'].startswith('qbat_') else m['name']
                         for m in infer.get('edge_models', []))
        rows = [(names[a], names[b], names[c]) for a, b, c in trios]
        dep = next((i for i, r in enumerate(rows) if sorted(r) == sorted(deployed)), None)
        tmp = out / 'trios.csv.tmp'
        with open(tmp, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['model_1', 'model_2', 'model_3', 'qbat_f1', 'qbat_fp', 'qbat_fn',
                        'hybrid_f1', 'hybrid_fp', 'hybrid_fn'])
            for i, r in enumerate(rows):
                w.writerow([*r, round(float(edge[0][i]), 4), int(edge[4][i]), int(edge[5][i]),
                            round(float(hyb[0][i]), 4), int(hyb[4][i]), int(hyb[5][i])])
        os.replace(tmp, out / 'trios.csv')
        mean = lambda m: dict(f1=float(m[0].mean()), precision=float(m[1].mean()),
                              recall=float(m[2].mean()), accuracy=float(m[3].mean()))
        result = dict(
            seed=train.get('seed'), dataset=dataset, n_blocks=int(len(y)), n_abnormal=int(y.sum()),
            n_trios=int(len(rows)), excluded_f1_zero=excluded,
            bat=dict(f1=float(bat[0]), fp=int(bat[4]), fn=int(bat[5])), device=device,
            qbat_all_trios=mean(edge), hybrid_all_trios=mean(hyb),
            qbat_at_100=float((edge[0] >= 99.995).mean() * 100) if len(rows) else 0.0,
            hybrid_at_100=float((hyb[0] >= 99.995).mean() * 100) if len(rows) else 0.0,
            deployed_trio=(dict(learners=list(rows[dep]),
                                qbat=dict(f1=float(edge[0][dep]), fp=int(edge[4][dep]), fn=int(edge[5][dep])),
                                hybrid=dict(f1=float(hyb[0][dep]), fp=int(hyb[4][dep]), fn=int(hyb[5][dep])))
                           if dep is not None else None),
            routing=dict(ratio=ratio, distance=distance), thresholds=str(thr_path),
            note='Q-BAT and hybrid are the mean over every trio of learners (no learner with F1 0).')
        tmp = out / 'trios.json.tmp'
        tmp.write_text(json.dumps(result, indent=2))
        os.replace(tmp, out / 'trios.json')
        for label, m in (('Q-BAT (mean, all trios)', edge), ('Hybrid (mean, all trios)', hyb)):
            rep.metric(label, float(m[3].mean()), float(m[1].mean()), float(m[2].mean()), float(m[0].mean()))
        st.outcome(**{
            'trios': f'{len(rows):,}' + (f" (excluded, F1 0: {', '.join(excluded)})" if excluded else ''),
            'Q-BAT mean F1': f"{result['qbat_all_trios']['f1']:.2f} ({result['qbat_at_100']:.1f}% of trios at 100)",
            'hybrid mean F1': f"{result['hybrid_all_trios']['f1']:.2f} ({result['hybrid_at_100']:.1f}% at 100)",
            'cloud BAT (these scores)': f"{bat[0]:.2f} ({bat[4]}/{bat[5]})",
        })
    rep.finish(outputs=str(out))
    return 0


if __name__ == '__main__':
    setup_logging('trios')
    sys.exit(main())
