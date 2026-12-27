"""A small real OpenStack detection experiment (the configured settings, first master seed) on the local checkpoints."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def run_pipeline(config, output):
    """Run the detection pipeline on the small experiment; its full output goes to
    pipeline.log and only the step banners are shown."""
    command = [sys.executable, '-m', 'cesal_inference_pipeline.run', '--config', str(config)]
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    with (output / 'pipeline.log').open('w', encoding='utf-8') as log:
        log.write('SMOKE READINESS DIAGNOSTICS — subset metrics below are not paper-result estimates.\n'
                  'Use python run.py all os for the full detection evaluation.\n\n')
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8',
                              errors='replace', bufsize=1) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                text = line.strip()
                if text.startswith('STEP ') or text.startswith('✓ step') or text.startswith('✗'):
                    print(f'  {text}', flush=True)
            returncode = process.wait()
        if returncode:
            raise subprocess.CalledProcessError(returncode, command)


def sample_indices(block_labels, n_normal=6):
    """Every abnormal block and n_normal evenly spaced normal blocks, in time order."""
    labels = np.asarray(block_labels)
    abnormal = np.where(labels == 1)[0]
    normal = np.where(labels == 0)[0]
    if len(abnormal) < 1 or len(normal) < n_normal:
        raise ValueError('The small experiment needs abnormal and normal test blocks.')
    picked = normal[np.linspace(0, len(normal) - 1, n_normal, dtype=int)]
    return sorted(int(i) for i in np.r_[abnormal, picked])


def prepare(output):
    """Create isolated inputs/config; the data, thresholds and models stay read-only."""
    from cesal_core.utils.config import load_config
    # The OpenStack inference config; the template resolves to its first master seed.
    cfg = load_config(str(ROOT / 'configs/inference/os.yaml'))
    seed = cfg['seed']
    cloud = cfg['cloud']
    # A small BAT ensemble keeps this a practical installation check on CPU.
    cloud.update(num_epochs=[3], k=[3], e_layer_num=[3], batch_size=[32, 64, 96])
    cloud_names = [f'Openstack_e3_k3_l3_b{batch}' for batch in cloud['batch_size']]
    required = [ROOT / model['checkpoint'] for model in cfg['edge_models']]
    required += [ROOT / cloud['model_save_path'] / f'{name}_checkpoint.pth' for name in cloud_names]
    for path in required:
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path.relative_to(ROOT)}. Run python run.py all os '
                                    f'(or train / eval / convert os --seed {seed}) first.')

    data = output / 'data'
    data.mkdir()
    for path in sorted((ROOT / cfg['data_path']).glob('*.txt')):   # the loader's inputs (not the raw logs)
        shutil.copy2(path, data / path.name)
    with (data / 'test_labels.txt').open() as source:
        block_labels = [int(max(int(v) for v in line.split()) > 0) for line in source]
    cfg['test_blocks'] = sample_indices(block_labels)

    references = {}
    for owner, key, filename, names in (
        (cfg, 'threshold_output', 'thresholds_edge.yaml', [m['name'] for m in cfg['edge_models']]),
        (cloud, 'thresholds_yaml', 'thresholds_cloud.yaml', cloud_names),
    ):
        source = ROOT / owner[key]
        if not source.is_file():
            raise FileNotFoundError(f'Missing {owner[key]}. Run python run.py eval os --seed {seed} first.')
        content = source.read_bytes()
        stored = {row['name'] for row in yaml.safe_load(content)['models']}
        if not set(names).issubset(stored):
            raise ValueError(f'Missing model thresholds in {source}. Run python run.py eval os --seed {seed}.')
        (output / filename).write_bytes(content)
        references[str(source.relative_to(ROOT))] = hashlib.sha256(content).hexdigest()
        owner[key] = str(output / filename)

    for model in cfg['edge_models']:
        model['checkpoint'] = str(ROOT / model['checkpoint'])
    cloud['model_save_path'] = str(ROOT / cloud['model_save_path'])
    cfg.update(data_path=str(data), output_dir=str(output), routing_tolerance=0.1)
    config = output / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg, sort_keys=False))
    picked = cfg['test_blocks']
    manifest = {
        'purpose': 'Small real detection experiment; not a reproduction of the reported scores.',
        'dataset': 'OpenStack', 'master_seed': seed,
        'selection': 'Every abnormal test block and six evenly spaced normal ones, selected after full preprocessing.',
        'source_block_indices': picked,
        'training': 'Complete training split; existing preprocessing and normalization.',
        'blocks': len(picked), 'abnormal_blocks': int(sum(block_labels[i] for i in picked)),
        'routing_ratio': 0.1,
        'edge_models': [m['name'] for m in cfg['edge_models']],
        'cloud_models': cloud_names,
        'source_threshold_sha256': references,
        'input_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in data.glob('*.txt')},
    }
    (output / 'experiment.json').write_text(json.dumps(manifest, indent=2) + '\n')
    return config, manifest


def verify(output, manifest):
    """Require real edge, routing, cloud and hybrid outputs with aligned shapes (one row per block)."""
    n = manifest['blocks']
    n_routed = int(n * manifest['routing_ratio'])
    gt = np.load(output / 'ground_truth.npy')
    if gt.shape != (n,) or int(gt.sum()) != manifest['abnormal_blocks']:
        raise ValueError(f'ground_truth.npy: expected {n} blocks with {manifest["abnormal_blocks"]} abnormal.')
    for name, shape in (('energy_matrix.npy', (n, 3)), ('edge_preds_raw.npy', (n,)),
                        ('routed_indices.npy', (n_routed,)),
                        ('cloud_preds.npy', (n_routed,)), ('hybrid_preds.npy', (n,))):
        values = np.load(output / name)
        if values.shape != shape or not np.isfinite(values).all():
            raise ValueError(f'{name}: expected finite values with shape {shape}, got {values.shape}.')
        if 'preds' in name and not np.isin(values, [0, 1]).all():
            raise ValueError(f'{name} contains non-binary predictions.')
    routed = np.load(output / 'routed_indices.npy')
    if len(np.unique(routed)) != n_routed or not ((routed >= 0) & (routed < n)).all():
        raise ValueError(f'Routing indices are not {n_routed} distinct blocks.')
    windows = np.load(output / 'routed_windows.npy')
    if windows.shape[0] != n_routed or np.load(output / 'routed_masks.npy').shape != windows.shape[:2]:
        raise ValueError('Routed blocks and their masks do not line up.')
    edge = np.load(output / 'edge_preds_raw.npy')
    merged = edge.copy()
    merged[routed] = np.load(output / 'cloud_preds.npy')
    np.testing.assert_array_equal(np.load(output / 'hybrid_preds.npy'), merged)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=['os'], default='os')
    parser.parse_args()
    base = ROOT / 'outputs' / 'smoke' / 'os'
    base.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='run_', dir=base))
    try:
        config, manifest = prepare(output)
        print('Small real OpenStack detection experiment', flush=True)
        print(f"{manifest['blocks']} test blocks ({manifest['abnormal_blocks']} abnormal) → 3 Q-BAT models → 10% routing "
              f"→ 3 BAT models → merge (master seed {manifest['master_seed']})", flush=True)
        print('Readiness check only — detection scores are not displayed. Use run.py all os for the reported results.', flush=True)
        print(f'Detailed diagnostics: {(output / "pipeline.log").relative_to(ROOT)}\n', flush=True)
        run_pipeline(config, output)
        verify(output, manifest)
        for name, digest in manifest['source_threshold_sha256'].items():
            if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f'{name} changed during the experiment; check for another running evaluation.')
        (output / 'READY.txt').write_text(
            'Real OpenStack preprocessing, Q-BAT inference, routing, BAT verification and hybrid scoring completed.\n'
            'This validates the small detection configuration. Full-ensemble and LLM evaluation are separate.\n'
        )
        print('\nVERIFIED — real data preprocessing and edge model execution')
        print('VERIFIED — routing and cloud model execution')
        print('VERIFIED — prediction alignment, merge and scoring')
        print('Small detection experiment complete. Ready to proceed to the full detection evaluation.')
        print(f'Diagnostics and experiment record: {output.relative_to(ROOT)}')
        return 0
    except (OSError, ValueError, AssertionError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'Experiment did not complete: {exc}', file=sys.stderr)
        print(f'Diagnostics and any completed outputs: {output}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
