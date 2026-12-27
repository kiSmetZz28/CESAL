"""Seeded optimization, threshold destinations and the BAT evaluation record."""
import json
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from cesal_core.utils.config import for_seed
from cesal_core.utils.reproducibility import model_seed, seed_training
from training_pipeline import train
from training_pipeline.solver import Solver

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def restore_rng():
    py_state, np_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    flags = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
             torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.are_deterministic_algorithms_enabled())
    yield
    random.setstate(py_state)
    np.random.set_state(np_state)
    torch.set_rng_state(torch_state)
    (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
     torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) = flags[:4]
    torch.use_deterministic_algorithms(flags[4])


def resolved_configs(dataset, tmp_path, seed):
    """The repository templates for one seed, with every output under tmp_path; returns the
    written training and inference config paths."""
    out = {}
    for kind in ('training', 'inference'):
        text = (ROOT / f'configs/{kind}/{dataset}.yaml').read_text()
        cfg = for_seed(yaml.safe_load(text.replace('outputs/', f'{tmp_path}/outputs/')), seed)
        path = tmp_path / f'{kind}.yaml'
        path.write_text(yaml.safe_dump(cfg))
        out[kind] = path
    return out['training'], out['inference']


def test_optimizer_and_shuffle_repeat_after_unrelated_learner(restore_rng):
    def run(parameters):
        seed_training(model_seed(42, 'Openstack', parameters))
        model = torch.nn.Linear(3, 1)
        optimizer = torch.optim.Adam(model.parameters())
        data = torch.randn(12, 3)
        order = torch.randperm(len(data))
        for x in data[order]:
            optimizer.zero_grad()
            model(x).square().sum().backward()
            optimizer.step()
        return {k: v.clone() for k, v in model.state_dict().items()}, order
    a, order_a = run((3, 3, 3, 32))
    other, _ = run((3, 3, 3, 64))
    b, order_b = run((3, 3, 3, 32))
    assert torch.equal(order_a, order_b)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert any(not torch.equal(a[k], other[k]) for k in a)
    assert torch.are_deterministic_algorithms_enabled()
    assert not torch.backends.cudnn.benchmark


def test_thresholds_and_scores_go_to_the_seed_output_directory(tmp_path):
    solver = Solver.__new__(Solver)
    solver.dataset = 'Openstack'
    solver.num_epochs, solver.k, solver.e_layer_num, solver.batch_size = 3, 3, 3, 32
    target = tmp_path / 's59' / 'thresholds_cloud.yaml'
    solver.threshold_output = str(target)
    solver._update_threshold_config(0.25)
    solver._update_threshold_config(0.5)
    solver._cache_scores('test', np.array([0.1, 0.2]))
    solver._cache_scores('labels', np.array([0, 1]))
    saved = yaml.safe_load(target.read_text())
    assert saved['models'] == [{'name': 'Openstack_e3_k3_l3_b32', 'threshold': 0.5}]
    assert np.load(target.parent / 'scores' / 'Openstack_e3_k3_l3_b32_test.npy').dtype == np.float32
    np.testing.assert_array_equal(np.load(target.parent / 'scores' / 'test_labels.npy'), [0, 1])


@pytest.mark.parametrize('dataset, seed, prefix', [('os', 59, 'Openstack_'), ('hdfs', 44, 'HDFS_')])
def test_edge_thresholds_are_the_corresponding_bat_thresholds(tmp_path, monkeypatch, dataset, seed, prefix):
    """A .pte reuses its .pth threshold, so recalibration must refresh both."""
    from tools import calibrate_edge
    training_path, inference_path = resolved_configs(dataset, tmp_path, seed)
    cfg, inference = yaml.safe_load(training_path.read_text()), yaml.safe_load(inference_path.read_text())
    cloud = Path(cfg['threshold_output'])
    assert cloud.parent.name == f's{seed}'
    cloud.parent.mkdir(parents=True)
    names = [m['name'] for m in inference['edge_models']]

    def write_cloud(values):
        cloud.write_text(yaml.safe_dump(dict(models=[
            dict(name=n.replace('qbat_', prefix), threshold=v) for n, v in zip(names, values)])))

    def derive(force):
        argv = ['calibrate', '--training-config', str(training_path),
                '--inference-config', str(inference_path)] + (['--force'] if force else [])
        monkeypatch.setattr('sys.argv', argv)
        calibrate_edge.main()
        return [m['threshold'] for m in yaml.safe_load(Path(inference['threshold_output']).read_text())['models']]

    write_cloud([1.0, 2.0, 3.0])
    assert derive(force=False) == [1.0, 2.0, 3.0]
    write_cloud([4.5, 5.5, 6.5])
    with pytest.raises(FileExistsError, match='--force'):
        derive(force=False)
    assert derive(force=True) == [4.5, 5.5, 6.5]


def test_training_refuses_existing_checkpoints(tmp_path, monkeypatch):
    checkpoint = tmp_path / 'original.pth'
    checkpoint.write_bytes(b'preserved checkpoint')
    cfg = dict(dataset='Openstack', seed=59, model_save_path=str(tmp_path),
               num_epochs=[3], k=[3], e_layer_num=[3], batch_size=[32])
    path = tmp_path / 'training.yaml'
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr('sys.argv', ['train', '--config', str(path)])
    with pytest.raises(FileExistsError, match='existing models are preserved'):
        train.main()
    assert checkpoint.read_bytes() == b'preserved checkpoint'
    assert not (tmp_path / 'training_manifest.json').exists()


def test_bat_report_records_scores_errors_hashes_and_per_learner_f1(tmp_path, monkeypatch):
    from cesal_core.utils.metrics import Scores
    from training_pipeline import evaluate as bat
    config = tmp_path / 'training.yaml'
    config.write_text(yaml.safe_dump(dict(dataset='Openstack', seed=59,
                                          threshold_output=str(tmp_path / 'thresholds_cloud.yaml'))))

    def ensemble(path, voting_method, model_f1):
        model_f1.update({'Openstack_e3_k3_l3_b32': 0.0, 'Openstack_e3_k3_l6_b32': 98.5})
        return np.array([0, 1, 1, 0]), np.array([0, 1, 0, 1])
    monkeypatch.setattr(bat, 'run_bat_ensemble', ensemble)
    monkeypatch.setattr(bat, 'evaluate', lambda *a, **k: Scores(50.0, 50.0, 50.0, 50.0))
    monkeypatch.setattr(bat, 'signature', lambda path: {'checkpoint': 'sha'})
    monkeypatch.setattr('sys.argv', ['evaluate', '--config', str(config), '--report'])
    assert bat.main() == 0
    report = json.loads((tmp_path / 'bat_evaluation.json').read_text())
    assert report['scores']['f1'] == 50.0 and report['seed'] == 59
    assert (report['scores']['fp'], report['scores']['fn'], report['scores']['scored'],
            report['scores']['abnormal']) == (1, 1, 4, 2)
    assert report['model_f1']['Openstack_e3_k3_l3_b32'] == 0.0
    assert report['artifact_sha256'] == {'checkpoint': 'sha'}


def test_evaluation_without_report_writes_no_file(tmp_path, monkeypatch):
    from training_pipeline import evaluate as bat
    config = tmp_path / 'training.yaml'
    config.write_text(yaml.safe_dump(dict(dataset='Openstack', seed=59,
                                          threshold_output=str(tmp_path / 'thresholds_cloud.yaml'))))
    monkeypatch.setattr(bat, 'run_bat_ensemble',
                        lambda path, voting_method, model_f1: (None, None))
    monkeypatch.setattr('sys.argv', ['evaluate', '--config', str(config)])
    assert bat.main() == 0
    assert not (tmp_path / 'bat_evaluation.json').exists()


def test_repository_configs_keep_thresholds_per_seed():
    from cesal_core.utils.config import load_config
    for dataset, seed in (('os', 59), ('hdfs', 44)):
        training = load_config(f'{ROOT}/configs/training/{dataset}.yaml')
        inference = load_config(f'{ROOT}/configs/inference/{dataset}.yaml')
        assert training['threshold_output'] == f'outputs/{dataset}/s{seed}/thresholds_cloud.yaml'
        assert inference['cloud']['thresholds_yaml'] == training['threshold_output']
        assert inference['threshold_output'] == f'outputs/{dataset}/s{seed}/thresholds_edge.yaml'
        assert training['model_save_path'] == inference['cloud']['model_save_path'] == f'checkpoints/bat/{dataset}/s{seed}'
