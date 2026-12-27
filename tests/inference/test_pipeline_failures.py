"""Exercise the edge → routing → cloud → hybrid orchestration with fixed block decisions,
without model checkpoints."""
import subprocess

import numpy as np
import pytest
import yaml

from cesal_core.utils import steps
from cesal_inference_pipeline import cloud_runner, lad_bat_cloud, run

ROUTED = [0, 3, 5, 6]


def edge_result(groups=None):
    n_inputs = 8 if groups is None else len(groups)
    windows = np.arange(n_inputs * 2 * 10, dtype=np.float32).reshape(n_inputs, 2, 10)
    return run.lad_qbat_edge.EdgeResult(
        predictions=np.array([0, 0, 0, 1, 0, 0, 0, 0]),
        ground_truth=np.array([0, 0, 1, 1, 0, 1, 1, 0]),
        energy_matrix=np.arange(24, dtype=float).reshape(8, 3),
        train_energy_matrix=np.arange(24, dtype=float).reshape(8, 3),
        thresholds=np.ones(3), test_windows=windows,
        real_mask=np.ones((n_inputs, 2), dtype=bool), input_groups=groups,
    )


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    cfg = {'dataset': 'Openstack', 'output_dir': str(tmp_path), 'win_size': 2,
           'cloud': {'dataset': 'Openstack'}}
    config = tmp_path / 'config.yaml'
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.delenv('CESAL_STEP_HANDOFF', raising=False)
    monkeypatch.setattr(run, 'compute_inv_cov', lambda _: (None, np.eye(3)))
    monkeypatch.setattr(run, 'select_indices_by_distance', lambda **kwargs: list(ROUTED))
    monkeypatch.setattr(run, '_detect_cloud_python', lambda: 'cloud-python')
    yield config
    steps._active_run = None
    steps._active_step = None


def run_cloud_in_process(monkeypatch):
    def cloud_process(command, **kwargs):
        assert kwargs['check'] is True
        with monkeypatch.context() as child:
            child.setenv('CESAL_STEP_HANDOFF', kwargs['env']['CESAL_STEP_HANDOFF'])
            child.setattr('sys.argv', command[1:])
            cloud_runner.main()
        return subprocess.CompletedProcess(command, 0)
    monkeypatch.setattr(run.subprocess, 'run', cloud_process)


@pytest.mark.parametrize('failure', ['exit_code', 'missing_interpreter'])
def test_cloud_failure_propagates_and_writes_no_hybrid(pipeline, monkeypatch, failure):
    monkeypatch.setattr(run.lad_qbat_edge, 'run', lambda _: edge_result())
    error_type = subprocess.CalledProcessError if failure == 'exit_code' else FileNotFoundError

    def fail(command, **kwargs):
        assert kwargs['check'] is True
        if failure == 'exit_code':
            raise subprocess.CalledProcessError(17, command)
        raise FileNotFoundError('cloud interpreter not found')

    monkeypatch.setattr(run.subprocess, 'run', fail)
    with pytest.raises(error_type):
        run.run_inference(str(pipeline))
    assert not (pipeline.parent / 'hybrid_preds.npy').exists()
    np.testing.assert_array_equal(np.load(pipeline.parent / 'edge_preds_raw.npy'), [0, 0, 0, 1, 0, 0, 0, 0])


def test_routed_blocks_are_decided_by_the_cloud(pipeline, monkeypatch):
    result = edge_result()
    monkeypatch.setattr(run.lad_qbat_edge, 'run', lambda _: result)
    monkeypatch.setattr('cesal_core.utils.config.setup_logging', lambda _: None)

    def cloud_predict(windows, config, real_mask, groups=None):
        np.testing.assert_array_equal(windows, result.test_windows[ROUTED])
        assert real_mask.shape == (4, 2) and groups is None
        return np.array([1, 0, 1, 0])

    monkeypatch.setattr(lad_bat_cloud, 'run', cloud_predict)
    run_cloud_in_process(monkeypatch)
    run.run_inference(str(pipeline))
    out = pipeline.parent
    np.testing.assert_array_equal(np.load(out / 'routed_indices.npy'), ROUTED)
    np.testing.assert_array_equal(np.load(out / 'ground_truth.npy'), result.ground_truth)
    np.testing.assert_array_equal(np.load(out / 'energy_matrix.npy'), result.energy_matrix)
    np.testing.assert_array_equal(np.load(out / 'edge_preds_raw.npy'), result.predictions)
    np.testing.assert_array_equal(np.load(out / 'cloud_preds.npy'), [1, 0, 1, 0])
    # One decision per block: the routed blocks' edge decisions are replaced, nothing else changes.
    np.testing.assert_array_equal(np.load(out / 'hybrid_preds.npy'), [1, 0, 0, 0, 0, 1, 0, 0])
    assert not (out / 'routed_groups.npy').exists()


def test_a_routed_block_cut_into_several_inputs_is_sent_whole(pipeline, monkeypatch):
    groups = np.array([0, 1, 2, 3, 3, 4, 5, 5, 5, 6, 7])   # blocks 3 and 5 span several inputs
    result = edge_result(groups)
    monkeypatch.setattr(run.lad_qbat_edge, 'run', lambda _: result)
    monkeypatch.setattr('cesal_core.utils.config.setup_logging', lambda _: None)
    sent = {}

    def cloud_predict(windows, config, real_mask, groups=None):
        sent.update(windows=windows, groups=groups)
        return np.array([1, 1, 0, 0])

    monkeypatch.setattr(lad_bat_cloud, 'run', cloud_predict)
    run_cloud_in_process(monkeypatch)
    run.run_inference(str(pipeline))
    inputs = np.flatnonzero(np.isin(groups, ROUTED))
    np.testing.assert_array_equal(sent['windows'], result.test_windows[inputs])
    np.testing.assert_array_equal(sent['groups'], [0, 1, 1, 2, 2, 2, 3])
    np.testing.assert_array_equal(np.load(pipeline.parent / 'hybrid_preds.npy'), [1, 0, 0, 1, 0, 0, 0, 0])
