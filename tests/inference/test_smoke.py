"""The small real experiment (run.py smoke) stays isolated from the full evaluation."""
import json
import subprocess
import sys

import numpy as np
import pytest
import yaml

from tools import smoke


@pytest.mark.parametrize('exit_code', [0, 7])
def test_pipeline_log_keeps_everything_and_the_terminal_only_the_steps(tmp_path, monkeypatch, capsys, exit_code):
    child = '\n'.join([
        'import sys',
        "print('STEP 1/4  Edge Q-BAT scoring', flush=True)",
        "print('[Hybrid] F-score: 50.00%', flush=True)",
        "print('✓ step 1 done', flush=True)",
        f'sys.exit({exit_code})',
    ])
    original_popen = subprocess.Popen

    def spawn(command, **kwargs):
        assert command[1:4] == ['-m', 'cesal_inference_pipeline.run', '--config']
        return original_popen([sys.executable, '-c', child], **kwargs)

    monkeypatch.setattr(smoke.subprocess, 'Popen', spawn)
    if exit_code:
        with pytest.raises(subprocess.CalledProcessError):
            smoke.run_pipeline(tmp_path / 'config.yaml', tmp_path)
    else:
        smoke.run_pipeline(tmp_path / 'config.yaml', tmp_path)
    terminal = capsys.readouterr().out
    assert 'STEP 1/4  Edge Q-BAT scoring' in terminal and '✓ step 1 done' in terminal
    assert 'F-score' not in terminal
    assert '[Hybrid] F-score: 50.00%' in (tmp_path / 'pipeline.log').read_text()


def test_sample_keeps_every_abnormal_block_and_six_normal_ones_in_time_order():
    labels = np.zeros(100, dtype=int)
    labels[[10, 11, 70]] = 1
    picked = smoke.sample_indices(labels)
    assert picked == sorted(picked) and {10, 11, 70} <= set(picked)
    assert len(picked) == 9 and sum(labels[picked]) == 3
    with pytest.raises(ValueError):
        smoke.sample_indices(np.zeros(20, dtype=int))


@pytest.mark.parametrize('dataset', ['os', 'hdfs'])
def test_repository_configs_keep_the_full_evaluation(dataset):
    config = yaml.safe_load((smoke.ROOT / f'configs/inference/{dataset}.yaml').read_text())
    assert config.get('test_blocks') is None
    assert len(config['edge_models']) == 3
    cloud = config['cloud']
    assert np.prod([len(cloud[key]) for key in ('num_epochs', 'k', 'e_layer_num', 'batch_size')]) == 81
    assert config['routing_tolerance'] == 0.1


def test_prepare_leaves_the_pipeline_artifacts_untouched(tmp_path, monkeypatch):
    template = (smoke.ROOT / 'configs/inference/os.yaml').read_text()
    monkeypatch.setattr(smoke, 'ROOT', tmp_path)
    from cesal_core.utils.config import load_config

    def write(path, content):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    write(tmp_path / 'configs/inference/os.yaml', template.encode())
    cfg = load_config(str(tmp_path / 'configs/inference/os.yaml'))
    data = tmp_path / cfg['data_path']
    labels = [0] * 10 + [1] + [0] * 5
    write(data / 'train.txt', b'1 2 3\n' * 20)
    write(data / 'test.txt', b'1 2 3\n' * len(labels))
    write(data / 'test_labels.txt', ''.join(f'{v} {v} {v}\n' for v in labels).encode())
    write(data / 'raw' / 'openstack_normal1.log', b'raw log line\n')
    cloud_names = [f'Openstack_e3_k3_l3_b{b}' for b in (32, 64, 96)]
    for model in cfg['edge_models']:
        write(tmp_path / model['checkpoint'], b'fixture checkpoint')
    for name in cloud_names:
        write(tmp_path / cfg['cloud']['model_save_path'] / f'{name}_checkpoint.pth', b'fixture checkpoint')
    for path, names in [(cfg['threshold_output'], [m['name'] for m in cfg['edge_models']]),
                        (cfg['cloud']['thresholds_yaml'], cloud_names)]:
        write(tmp_path / path, yaml.safe_dump({'models': [{'name': n, 'threshold': 1.2} for n in names]}).encode())
    original = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    output = tmp_path / 'experiment'
    output.mkdir()
    config, manifest = smoke.prepare(output)
    for path, content in original.items():
        assert path.read_bytes() == content
    assert sorted(p.name for p in (output / 'data').iterdir()) == ['test.txt', 'test_labels.txt', 'train.txt']
    assert json.loads((output / 'experiment.json').read_text()) == manifest
    prepared = yaml.safe_load(config.read_text())
    assert prepared['test_blocks'] == manifest['source_block_indices'] and manifest['abnormal_blocks'] == 1
    assert prepared['cloud']['batch_size'] == [32, 64, 96] and prepared['output_dir'] == str(output)
    assert prepared['seed'] == manifest['master_seed'] == 59


def test_verification_rejects_incomplete_cloud_output(tmp_path):
    n = 20
    np.save(tmp_path / 'ground_truth.npy', np.r_[np.zeros(n - 2), np.ones(2)])
    for name, values in {'energy_matrix.npy': np.ones((n, 3)), 'edge_preds_raw.npy': np.zeros(n),
                         'routed_indices.npy': np.arange(2), 'cloud_preds.npy': np.zeros(1),
                         'hybrid_preds.npy': np.zeros(n)}.items():
        np.save(tmp_path / name, values)
    with pytest.raises(ValueError, match='cloud_preds'):
        smoke.verify(tmp_path, {'blocks': n, 'abnormal_blocks': 2, 'routing_ratio': 0.1})
