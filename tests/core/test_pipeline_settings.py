"""Repository settings, seed templates, data builders, block queues and the all-trio Q-BAT / hybrid."""
import importlib.util
import itertools
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cesal_core.utils.config import config_seeds, for_seed, inputs_mismatch, load_config

ROOT = Path(__file__).resolve().parents[2]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_template_resolves_every_seed_placeholder():
    cfg = {'seeds': [59, 82], 'model_save_path': 'checkpoints/bat/os/s{seed}',
           'edge_models': [{'checkpoint': 'checkpoints/qbat/os/s{seed}/a.pte'}], 'cloud': {'x': 's{seed}'}}
    assert config_seeds(cfg) == [59, 82]
    out = for_seed(cfg, 82)
    assert out['model_save_path'] == 'checkpoints/bat/os/s82' and out['seed'] == 82
    assert out['edge_models'][0]['checkpoint'] == 'checkpoints/qbat/os/s82/a.pte'
    assert out['cloud'] == {'x': 's82', 'seed': 82} and 'seeds' not in out
    assert config_seeds({'seed': 44}) == [44]


def test_load_config_uses_the_first_seed_unless_one_is_set(tmp_path):
    path = tmp_path / 'c.yaml'
    path.write_text(yaml.safe_dump({'seeds': [59, 82], 'p': 'x/s{seed}'}))
    assert load_config(str(path))['p'] == 'x/s59'
    path.write_text(yaml.safe_dump({'seeds': [59, 82], 'seed': 7, 'p': 'x/s{seed}'}))
    cfg = load_config(str(path))
    assert cfg['p'] == 'x/s7' and cfg['seed'] == 7


def test_repository_configs_hold_the_reported_settings():
    for kind in ('training', 'inference'):
        assert config_seeds(yaml.safe_load((ROOT / f'configs/{kind}/os.yaml').read_text())) == [59, 82, 11, 67, 80]
        assert config_seeds(yaml.safe_load((ROOT / f'configs/{kind}/hdfs.yaml').read_text())) == [44]
    for ds in ('os', 'hdfs'):
        t = yaml.safe_load((ROOT / f'configs/training/{ds}.yaml').read_text())
        i = yaml.safe_load((ROOT / f'configs/inference/{ds}.yaml').read_text())
        # The grid sets every learner's bagging seed, so it must be the full 81-learner grid.
        assert (t['num_epochs'], t['k'], t['e_layer_num'], t['batch_size']) == \
               ([3, 6, 10], [3, 4, 5], [3, 6, 8], [32, 64, 96])
        assert inputs_mismatch(t, i) == []
    os_t = yaml.safe_load((ROOT / 'configs/training/os.yaml').read_text())
    hdfs_t = yaml.safe_load((ROOT / 'configs/training/hdfs.yaml').read_text())
    assert (os_t['gmm_covariance_type'], os_t['gmm_majority'], os_t['bootstrap']) == ('tied', 0.95, 'blocks')
    assert (hdfs_t['gmm_covariance_type'], hdfs_t['gmm_majority'], hdfs_t['bootstrap']) == ('full', 0.5, 'blocks_sqrt')
    assert hdfs_t['threshold_data'] == 'out_of_bag' and hdfs_t['block_chunk'] == 20


def test_inputs_mismatch_names_the_keys_that_differ():
    a = {'dataset': 'HDFS', 'win_size': 50, 'block_chunk': 20}
    assert inputs_mismatch(a, dict(a)) == []
    assert inputs_mismatch(a, dict(a, block_chunk=None, win_size=40)) == ['win_size', 'block_chunk']


def _brute(y, thr, s_fp, s_q, trio, ratio):
    d_fp, d_q = s_fp > thr[:, None], s_q > thr[:, None]
    bat = d_fp.sum(0) >= len(d_fp) // 2 + 1
    t = list(trio)
    edge = d_q[t].sum(0) >= 2
    X = s_q[t].T
    inv = np.linalg.inv(np.cov(X, rowvar=False))
    D = X - thr[t]
    d2 = np.einsum('ij,jk,ik->i', D, inv, D)
    hyb = edge.copy()
    r = np.argsort(d2, kind='stable')[:int(len(y) * ratio)]
    hyb[r] = bat[r]

    def f1(p):
        tp = (p & (y == 1)).sum()
        return 200 * tp / max(2 * tp + (p & (y == 0)).sum() + (~p & (y == 1)).sum(), 1)
    return f1(edge), f1(hyb)


def test_all_trios_matches_a_brute_force_reference():
    mod = load('cesal_inference_pipeline/all_trios.py', 'all_trios')
    rng = np.random.default_rng(0)
    n, L = 60, 5
    y = (rng.random(n) < 0.2).astype(int)
    s_fp = rng.normal(size=(L, n)) + 2.5 * y
    s_q = s_fp + rng.normal(scale=0.4, size=(L, n))
    thr = np.full(L, 1.2)
    names = [f'l{i}' for i in range(L)]
    trios, edge, hyb, bat, excluded = mod.trio_table(y, names, thr, s_fp, s_q, 0.1, 'ma')
    assert excluded == [] and len(trios) == len(list(itertools.combinations(range(L), 3)))
    for i, t in enumerate(trios):
        e, h = _brute(y, thr, s_fp, s_q, t, 0.1)
        assert edge[0][i] == pytest.approx(e) and hyb[0][i] == pytest.approx(h)


def test_all_trios_quantized_replica_matches_torchao_a8w4():
    torch = pytest.importorskip('torch')
    pytest.importorskip('torchao')
    import copy
    from torchao.quantization import quantize_, int8_dynamic_activation_int4_weight
    from torchao.quantization.quant_api import _int8_asymm_per_token_quant
    from cesal_core.models.EMAT import EMAT
    from quantization.qbat_export import _ExportableEMAT

    mod = load('cesal_inference_pipeline/all_trios.py', 'all_trios')
    torch.manual_seed(0)
    fp = _ExportableEMAT(EMAT(win_size=20, enc_in=10, c_out=10, e_layers=3), win_size=20,
                         temperature=1 / 3).eval()
    ref = copy.deepcopy(fp)
    quantize_(ref, int8_dynamic_activation_int4_weight())
    mine = mod.quantized_replica(fp)
    w_ref = {n: m.weight.original_weight_tensor.dequantize()
             for n, m in ref.named_modules() if isinstance(m, torch.nn.Linear)}
    w_mine = {n: m.weight.detach() for n, m in mine.named_modules() if isinstance(m, torch.nn.Linear)}
    assert w_ref.keys() == w_mine.keys() and all(torch.equal(w_ref[n], w_mine[n]) for n in w_ref)
    x = torch.randn(3, 20, 512) * 3
    assert torch.equal(_int8_asymm_per_token_quant(x).dequantize().float(), mod._int8_per_token(None, (x,))[0])
    inp = torch.randn(4, 20, 10)
    with torch.no_grad():
        e_mine, e_ref, e_fp = mine(inp), ref(inp), fp(inp)
    rel = lambda a: float(((a - e_ref).abs() / e_ref.abs()).max())
    # Weights and activations are bit-identical; only float rounding in between differs, far
    # below what quantization itself changes.
    assert rel(e_mine) < 0.01 and rel(e_mine) < 0.1 * rel(e_fp)


def test_run_py_seed_flags_and_datasets():
    mod = load('run.py', 'run_entry')
    assert mod._split_flags(['all', 'os', '--seed', '59,82', '--redo']) == (['all', 'os'], [59, 82], True)
    assert mod._split_flags(['infer', 'os', '0.2']) == (['infer', 'os', '0.2'], None, False)
    assert mod._split_flags(['eval', 'os', '--seed=11']) == (['eval', 'os'], [11], False)
    assert mod._split_flags(['data', 'hdfs', '--raw_dir', 'x']) == (['data', 'hdfs', '--raw_dir', 'x'], None, False)
    assert mod._dataset(['train']) == 'os' and mod._dataset(['train', 'hdfs']) == 'hdfs'
    with pytest.raises(SystemExit):
        mod._dataset(['train', 'bgl'])


# One HDFS.log line per template used below ({b} = the block ID), in the format of the real log.
_HDFS_LINES = {
    3: '081109 204005 35 INFO dfs.DataNode$DataXceiver: 10.251.70.211:50010 Served block {b} to /10.251.70.211',
    5: '081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block {b} src: /10.250.19.102:54106 '
       'dest: /10.250.19.102:50010',
    7: '081109 213152 1990 INFO dfs.DataNode$DataXceiver: writeBlock {b} received exception '
       'java.io.IOException: Could not read from stream',
    21: '081109 214043 2561 INFO dfs.FSDataset: Deleting block {b} file /mnt/hadoop/dfs/data/current/subdir51/{b}',
    22: '081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/hadoop/job.jar. {b}',
    23: '081109 214043 19 INFO dfs.FSNamesystem: BLOCK* NameSystem.delete: {b} is added to invalidSet of '
        '10.250.15.198:50010',
}


def _write_hdfs_v1(raw, blocks):
    raw.mkdir(parents=True)
    with open(raw / 'HDFS.log', 'w') as f:
        for block, events, _ in blocks:
            for e in events:
                f.write(_HDFS_LINES[e].format(b=block) + '\n')
    pd.DataFrame({'BlockId': [b for b, _, _ in blocks], 'Label': [l for _, _, l in blocks]}).to_csv(
        raw / 'anomaly_label.csv', index=False)


def test_hdfs_log_lines_match_one_template_each():
    mod = load('tools/build_hdfs.py', 'build_hdfs')
    for e, line in _HDFS_LINES.items():
        content = line.format(b='blk_-42').split(': ', 1)[1]
        hits = [i for i, t in mod.TEMPLATES.items()
                if re.fullmatch('.*'.join(map(re.escape, t.split('[*]'))), content, re.S)]
        assert hits == [e] and mod.TEMPLATE_RE.fullmatch(content).lastgroup == f'E{e}'


def test_hdfs_builder_splits_in_time_and_applies_the_vocabulary_order_and_deletion_steps(tmp_path, monkeypatch):
    raw = tmp_path / 'HDFS_v1'
    blocks = [('blk_0', [5, 22, 21, 23], 'Normal'), ('blk_1', [5, 3], 'Anomaly'), ('blk_2', [21, 23], 'Normal'),
              ('blk_3', [22, 5], 'Normal'), ('blk_-4', [5, 7, 3], 'Anomaly')]   # first 80%: blk_0..blk_3
    _write_hdfs_v1(raw, blocks)
    mod = load('tools/build_hdfs.py', 'build_hdfs')
    monkeypatch.setattr(mod, 'N_LINES', 13)
    out = tmp_path / 'out'
    monkeypatch.setattr(sys, 'argv', ['build_hdfs', '--raw_dir', str(raw), '--out_dir', str(out)])
    mod.main()
    # Training: the normal blocks of the first 80%, sorted; a block with E21/E23 is followed by
    # its copy without them (none for a block of deletion events only).
    assert (out / 'train.txt').read_text().splitlines() == ['5 21 22 23', '5 22', '21 23', '5 22']
    # Test: the later blocks; templates unseen in training (3, 7) become 99.
    assert (out / 'test.txt').read_text().splitlines() == ['5 99 99']
    assert (out / 'test_labels.txt').read_text().splitlines() == ['1 1 1']
    test_blocks = pd.read_csv(out / 'test_blocks.csv')
    assert test_blocks[['BlockId', 'events', 'n_events', 'label']].values.tolist() == [['blk_-4', 'E5 E7 E3', 3, 1]]


def test_hdfs_builder_stops_on_a_line_without_template(tmp_path, monkeypatch):
    raw = tmp_path / 'HDFS_v1'
    _write_hdfs_v1(raw, [('blk_0', [5], 'Normal')])
    with open(raw / 'HDFS.log', 'a') as f:
        f.write('081109 203518 143 INFO dfs.DataNode: something else for blk_0\n')
    mod = load('tools/build_hdfs.py', 'build_hdfs')
    monkeypatch.setattr(sys, 'argv', ['build_hdfs', '--raw_dir', str(raw), '--out_dir', str(tmp_path / 'o')])
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert 'line 2' in str(exc.value) and not (tmp_path / 'o').exists()


def test_hdfs_builder_explains_where_the_raw_logs_go(tmp_path, monkeypatch, capsys):
    mod = load('tools/build_hdfs.py', 'build_hdfs')
    monkeypatch.setattr(sys, 'argv', ['build_hdfs', '--raw_dir', str(tmp_path / 'raw'), '--out_dir', str(tmp_path / 'o')])
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert 'zenodo.org/records/8196385' in str(exc.value) and 'HDFS_v1.zip' in str(exc.value)
    assert (tmp_path / 'raw').is_dir() and not (tmp_path / 'o').exists()


def test_queues_hold_one_record_per_flagged_block():
    from incident_response.queues import build_queues
    blocks = pd.DataFrame({'BlockId': ['a', 'b', 'c', 'd'], 'events': ['E5 E22', 'E5', 'E3 E5', 'E5 E7'],
                           'n_events': [2, 1, 2, 2], 'label': [0, 0, 1, 1]})
    edge, hybrid = np.array([1, 0, 1, 0]), np.array([0, 0, 1, 1])
    routed = np.array([True, False, False, True])
    records = build_queues(blocks, blocks['label'].to_numpy(), edge, hybrid, routed, np.ones((4, 3)))
    assert records[['block_id', 'queue', 'template_sequence', 'ground_truth']].values.tolist() == \
           [['c', 'edge', 'E3 E5', 1], ['d', 'cloud', 'E5 E7', 1]]
    with pytest.raises(ValueError):
        build_queues(blocks.iloc[:3], blocks['label'].to_numpy(), edge, hybrid, routed, np.ones((4, 3)))
