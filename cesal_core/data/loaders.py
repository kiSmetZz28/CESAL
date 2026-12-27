"""Block inputs for the EM-AT learners: one model input per block, blocks in time order.

A data folder (tools/build_openstack.py, tools/build_hdfs.py) holds

  train.txt             one line per training block (the normal blocks of the training period)
  test.txt              one line per test block, in time order, normal and abnormal mixed
  test_labels.txt       per test event: the label of its block (1 = abnormal)
  <split>_params.txt    OpenStack only, per event: the duration its log line reports, else 0

A line holds the block's event (template) ids. OpenStack's blocks are 180 s clock-aligned windows
of all log lines; HDFS's blocks are the lines of one HDFS block id.

Each event's features: the previous data_seq_len - 1 events of its block and the event itself, as
indices of one vocabulary shared by train and test ('no event' = len(vocab), the padding event).
event_mapping 'shared' numbers the templates in sorted order; 'shared_unseen_first' puts the
templates absent from train.txt first, so after scaling they fall outside the range the model was
trained on (no labels are used). Optional extra features:

  duration_feature   (OpenStack) the duration the line reports minus the median training value for
                     the same template: 1 column.
  count_features     (HDFS) the block's template counts, log(1 + count) per template of the
                     vocabulary, and their kNN consistency with the training blocks (_conditional_brier):
                     2 x len(vocab) columns, each scaled by its own training deviation, at least
                     COUNT_STD_FLOOR.

Features are standardized with a scaler fit on the training events. A block is one input of
win_size positions padded with the padding event's row; its targets are the events' labels (test)
or 0 (train), and PADDING at padded positions, so scoring leaves padding out. A block longer than
win_size is cut into consecutive inputs of at most block_chunk events (block_chunk unset: win_size);
input_groups gives each input its block index, and the block's score is the highest of its inputs'.

Bagging: each learner trains on a bootstrap draw of whole training blocks (with replacement, kept
in time order), drawn with the learner's bagging seed (cesal_core/utils/random_state.py). bootstrap
'blocks' draws uniformly; 'blocks_sqrt' draws block i with probability proportional to n(c_i)^(-1/2),
n(c_i) the number of training blocks with the same template-count composition, so rare normal
compositions are seen more often. The 'val' split is the learner's out-of-bag training blocks
(early stopping, checkpoint choice and, with threshold_data out_of_bag, the EM-GMM pool).
"""
import collections
import logging
import os

import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.utils import resample
from torch.utils.data import DataLoader

from cesal_core.data.preprocessor import Preprocessor, text_vocabulary
from cesal_core.utils import steps
from cesal_core.utils.random_state import get_random_state

PADDING = -1   # target of a padded position

# Bagging seeds come from each dataset's training grid.
CONFIG_PATHS = {'Openstack': 'configs/training/os.yaml', 'HDFS': 'configs/training/hdfs.yaml'}
EVENT_MAPPINGS = ('shared', 'shared_unseen_first')
BOOTSTRAP_POWER = {'blocks': 0.0, 'blocks_sqrt': 0.5}   # composition-balancing power of the draw
COUNT_STD_FLOOR = 0.05   # smallest scale of a count / consistency column
COND_KNN = dict(k=20, alpha=0.5, power=0.5, h=0.25, cap=8)   # the consistency columns' kNN

_MEMO = {}   # parsed files, reused by the later loaders of this process (see _memo)


def _memo(build, kind, *paths, setting=None):
    """build(), computed once per process for the same files (path, size, mtime) and setting. Every
    learner's four loaders (train, val, test, thre) parse the same files. Callers never modify the
    returned objects."""
    key = (kind, setting) + tuple((os.path.abspath(q), os.stat(q).st_size, os.stat(q).st_mtime_ns) for q in paths)
    if key not in _MEMO:
        if len(_MEMO) >= 16:
            _MEMO.clear()
        _MEMO[key] = build()
    return _MEMO[key]


def release_memo() -> None:
    """Drop the parsed files kept for the later loaders of this process (see _memo)."""
    _MEMO.clear()


def _vocabulary(event_mapping, path_train, path_test):
    if event_mapping == 'shared':
        return text_vocabulary((path_train, path_test))
    if event_mapping == 'shared_unseen_first':
        train = text_vocabulary((path_train,))
        return np.concatenate([np.setdiff1d(text_vocabulary((path_train, path_test)), train), train])
    raise ValueError(f"event_mapping must be one of {EVENT_MAPPINGS}, not {event_mapping!r}")


def _window_lengths(path, n_rows):
    with open(path) as f:
        lengths = [len(line.split()) for line in f]
    if sum(lengths) != n_rows:
        raise ValueError(f'{path}: {sum(lengths)} events in its blocks, {n_rows} rows')
    return lengths


def _block_counts(path, events, n_templates):
    """Per event (row): its block's (line's) template counts, one column per template of the shared
    vocabulary; every event of a block gets the same counts."""
    ev = events.reshape(-1).numpy().astype(np.int64)
    bounds = np.cumsum([0] + _window_lengths(path, len(ev)))
    out = np.zeros((len(ev), n_templates))
    for start, end in zip(bounds[:-1], bounds[1:]):
        out[start:end] = np.bincount(ev[start:end], minlength=n_templates)
    return torch.from_numpy(out)


def _conditional_brier(train_counts, query_counts, k=20, alpha=0.5, power=0.5, h=0.25, cap=8):
    """Per query composition and template t: the Brier error of the query's count bin of t (0 .. cap-1, cap+) under
    the bin distribution of t among the k nearest distinct training compositions in the OTHER templates'
    log(1 + count) space (weights frequency^power x exp(-squared distance / h), alpha added to every bin).
    train_counts: (n_blocks, V) training block counts; query_counts: (m, V). Returns (m, V), values in [0, 2]."""
    keys, freq = np.unique(train_counts, axis=0, return_counts=True)
    X, Q, w = np.log1p(keys.astype(float)), np.log1p(query_counts.astype(float)), freq.astype(float) ** power
    binned = lambda c: np.minimum(c, cap).astype(np.int64)
    out = np.zeros(query_counts.shape)
    rows = np.repeat(np.arange(len(Q)), min(k, len(X)))
    for i in range(X.shape[1]):
        o = np.delete(np.arange(X.shape[1]), i)
        d = ((Q[:, None, o] - X[None, :, o]) ** 2).sum(-1)
        nn = np.argsort(d, axis=1, kind='stable')[:, :k]
        wn = w[nn]
        p = np.full((len(Q), cap + 1), float(alpha))
        np.add.at(p, (rows, binned(keys[nn, i]).ravel()), (wn * np.exp(-np.take_along_axis(d, nn, 1) / h)).ravel())
        p /= p.sum(1, keepdims=True)
        out[:, i] = ((p - np.eye(cap + 1)[binned(query_counts[:, i])]) ** 2).sum(1)
    return out


def _block_consistency(path_train, path_test, events_train, events_test, n_templates):
    """Per event (row), its block's count-consistency error per template (_conditional_brier with COND_KNN, fit on
    the training blocks' template counts only, no labels); a training block's own composition is among its
    neighbours, as a seen test composition's is. Distinct compositions are computed once. (train rows, test rows)."""
    def per_block(path, events):
        ev = events.reshape(-1).numpy().astype(np.int64)
        lengths = _window_lengths(path, len(ev)); bounds = np.cumsum([0] + lengths)
        return np.stack([np.bincount(ev[a:b], minlength=n_templates)[:n_templates] for a, b in zip(bounds[:-1], bounds[1:])]), lengths
    Ctr, ltr = per_block(path_train, events_train); Cte, lte = per_block(path_test, events_test)
    q, inv = np.unique(np.concatenate([Ctr, Cte]), axis=0, return_inverse=True)
    b = _conditional_brier(Ctr, q, **COND_KNN)[np.asarray(inv).reshape(-1)]
    return (torch.from_numpy(np.repeat(b[:len(Ctr)], ltr, axis=0)), torch.from_numpy(np.repeat(b[len(Ctr):], lte, axis=0)))


def _composition_weights(path, power):
    """Per training block (line), n(c)^(-power) for its composition c, normalized."""
    with open(path) as f:
        keys = [tuple(sorted(collections.Counter(line.split()).items())) for line in f]
    freq = collections.Counter(keys)
    w = np.array([freq[k] ** -power for k in keys])
    return w / w.sum()


def _draw_blocks(n_blocks, random_number, bootstrap, path_train):
    """The learner's bootstrap draw of training blocks (with replacement)."""
    if bootstrap == 'blocks':
        return resample(np.arange(n_blocks), replace=True, random_state=random_number)
    power = BOOTSTRAP_POWER[bootstrap]
    w = _memo(lambda: _composition_weights(path_train, power), 'composition weights', path_train, setting=power)
    if len(w) != n_blocks:
        raise ValueError(f'{path_train}: {len(w)} blocks, expected {n_blocks}')
    return np.random.RandomState(random_number).choice(n_blocks, size=n_blocks, replace=True, p=w)


def _params(path, n_rows):
    """Per event: the duration its line reports (else 0), from <split>_params.txt."""
    param_path = path[:-len('.txt')] + '_params.txt'
    with open(param_path) as f:
        values = np.array([float(x) for line in f for x in line.split()])
    if len(values) != n_rows:
        raise ValueError(f'{param_path}: {len(values)} values for {n_rows} events')
    return torch.tensor(values, dtype=torch.float64).reshape(-1, 1)


def _excess(v_train, v_test, e_train, e_test):
    """Each value minus the median training value of the same template (templates absent from
    training: the median of all training values), for train and test."""
    usual = {e: float(np.median(v_train[e_train == e].numpy())) for e in np.unique(e_train)}
    default = float(np.median(v_train.numpy()))
    ref = lambda ev, v: torch.tensor([usual.get(e, default) for e in ev], dtype=v.dtype).reshape(-1, 1)
    return v_train - ref(e_train, v_train), v_test - ref(e_test, v_test)


class BlockLoader(object):
    """One data set's blocks as model inputs (module docstring) for one mode: 'train' (the learner's
    bootstrap draw), 'val' (its out-of-bag training blocks), 'test' / 'thre' (every test block)."""

    def __init__(self, config, mode, ensemble_param=None):
        dataset, data_path = config['dataset'], config['data_path']
        if dataset not in CONFIG_PATHS:
            raise ValueError(f"Unknown dataset '{dataset}'. Expected one of {list(CONFIG_PATHS)}.")
        bootstrap = config.get('bootstrap', 'blocks')
        if bootstrap not in BOOTSTRAP_POWER:
            raise ValueError(f"bootstrap must be one of {tuple(BOOTSTRAP_POWER)}, not {bootstrap!r}")
        block_chunk = config.get('block_chunk')
        self.mode = mode
        self.win_size = win_size = int(config['win_size'])
        if block_chunk is not None and not 1 <= int(block_chunk) <= win_size:
            raise ValueError(f"block_chunk must be in 1 .. win_size, not {block_chunk!r}")
        self.block_chunk = int(block_chunk) if block_chunk is not None else None
        data_seq_len = int(config['data_seq_len'])

        preprocessor = Preprocessor(length=data_seq_len, timeout=float('inf'))
        path_train = os.path.join(data_path, 'train.txt')
        path_test = os.path.join(data_path, 'test.txt')
        path_labels = os.path.join(data_path, 'test_labels.txt')
        for path in (path_train, path_test, path_labels):
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{path} not found: build the {dataset} data folder first "
                                        f"(python run.py data {'os' if dataset == 'Openstack' else 'hdfs'}).")

        bars = not steps.bars_suppressed()
        event_mapping = config.get('event_mapping', 'shared')
        vocab = _memo(lambda: _vocabulary(event_mapping, path_train, path_test), 'vocabulary',
                      path_train, path_test, setting=event_mapping)
        sequence_setting = (preprocessor.context_length, preprocessor.timeout, tuple(vocab.tolist()))
        X_train, events_train, _, _ = _memo(
            lambda: preprocessor.text(path_train, verbose=bars, desc='Building train contexts', vocabulary=vocab),
            'contexts', path_train, setting=sequence_setting)
        X_test, events_test, _, _ = _memo(
            lambda: preprocessor.text(path_test, verbose=bars, desc='Building test contexts', vocabulary=vocab),
            'contexts', path_test, setting=sequence_setting)
        # Each event's features: [previous data_seq_len - 1 events, the event itself]
        X_train = torch.cat([X_train[:, 1:], events_train.reshape(-1, 1).to(X_train.dtype)], dim=1)
        X_test = torch.cat([X_test[:, 1:], events_test.reshape(-1, 1).to(X_test.dtype)], dim=1)
        n_ids = X_train.shape[1]   # event-ID features; the extra features follow them

        if config.get('duration_feature'):
            e_train, e_test = events_train.reshape(-1).numpy(), events_test.reshape(-1).numpy()
            p_train, p_test = _excess(_params(path_train, len(X_train)), _params(path_test, len(X_test)), e_train, e_test)
            X_train = torch.cat([X_train.double(), p_train], dim=1)
            X_test = torch.cat([X_test.double(), p_test], dim=1)
        count_features = bool(config.get('count_features'))
        if count_features:
            X_train = torch.cat([X_train.double(), torch.log1p(_block_counts(path_train, events_train, len(vocab)))], dim=1)
            X_test = torch.cat([X_test.double(), torch.log1p(_block_counts(path_test, events_test, len(vocab)))], dim=1)
            c_train, c_test = _memo(lambda: _block_consistency(path_train, path_test, events_train, events_test, len(vocab)),
                                    'count consistency', path_train, path_test,
                                    setting=(len(vocab), tuple(COND_KNN.items())))
            X_train = torch.cat([X_train.double(), c_train], dim=1); X_test = torch.cat([X_test.double(), c_test], dim=1)
        if config.get('input_c') is not None and X_train.shape[1] != int(config['input_c']):
            raise ValueError(f"{data_path}: {X_train.shape[1]} features per event, but input_c is {config['input_c']}")
        first_ids = X_train[0, :n_ids].clone()

        data = X_train.numpy()
        self.scaler = StandardScaler()
        with np.errstate(invalid='ignore'):   # constant columns (variance rounding below 0) get scale 1
            self.scaler.fit(data)
        if count_features:   # counts and consistency: per template, scale at least COUNT_STD_FLOOR
            w = 2 * len(vocab)
            std = np.sqrt(data[:, -w:].var(axis=0))
            self.scaler.scale_[-w:] = np.maximum(std, COUNT_STD_FLOOR)
            self.scaler.var_[-w:] = self.scaler.scale_[-w:] ** 2
        data = self.scaler.transform(data)

        if mode in ('train', 'val'):
            if ensemble_param is None:
                raise ValueError(f"mode {mode!r} needs the learner's [epochs, k, layers, batch] (its bagging seed)")
            random_number = get_random_state(CONFIG_PATHS[dataset], *ensemble_param)
            train_lengths = _window_lengths(path_train, len(data))
            bounds = np.cumsum([0] + train_lengths)
            drawn = _draw_blocks(len(train_lengths), random_number, bootstrap, path_train)
        out_of_bag = None
        if mode == 'val':   # the complement of this learner's draw (same seed)
            out_of_bag = np.setdiff1d(np.arange(len(train_lengths)), drawn)
        if mode == 'train':   # the drawn blocks in time order, each with its events in order
            picks = np.sort(drawn)
            data = np.concatenate([data[bounds[i]:bounds[i + 1]] for i in picks])
            self.bootstrap_windows = picks

        self.test = self.scaler.transform(X_test.numpy())
        self.train = data

        def read_labels():
            with open(path_labels) as f:
                return np.array([int(x) for line in f for x in line.split()], dtype=int)
        self.test_labels = _memo(read_labels, 'labels', path_labels)
        if len(self.test_labels) != len(self.test):
            raise ValueError(f"{path_labels}: {len(self.test_labels)} labels for {len(self.test)} test events")

        # Padding row: every context slot and the event itself are the padding event; extra features 0.
        pad_id = len(vocab)
        if not (first_ids.numpy()[:n_ids - 1] == pad_id).all():
            raise ValueError(f'expected the first training context to be all padding ({pad_id})')
        pad = np.zeros((1, X_train.shape[1]))
        pad[0, :n_ids] = pad_id
        self.pad_row = self.scaler.transform(pad)[0]
        self.test_window_lengths = _memo(lambda: _window_lengths(path_test, len(self.test)), 'lengths', path_test)
        if mode == 'train':
            self.windows, self.window_targets, self.input_groups = self._pad_windows(
                self.train, [train_lengths[i] for i in picks], None)
        elif mode == 'val':   # the learner's out-of-bag training blocks, in time order
            rows = np.concatenate([data[bounds[i]:bounds[i + 1]] for i in out_of_bag])
            self.windows, self.window_targets, self.input_groups = self._pad_windows(
                rows, [train_lengths[i] for i in out_of_bag], None)
            self.out_of_bag_windows = out_of_bag
        else:   # test, thre: every test block, in time order
            self.windows, self.window_targets, self.input_groups = self._pad_windows(
                self.test, self.test_window_lengths, self.test_labels)
            if config.get('test_blocks') is not None:   # a subset of the blocks, after full preprocessing
                self._select_blocks(config['test_blocks'])

        logging.info(
            f"{dataset} ({data_path}): {len(X_train):,} train events, {len(X_test):,} test events "
            f"({int(self.test_labels.sum()):,} in abnormal blocks), context length {data_seq_len}, mode {mode}, "
            f"{len(self.windows):,} inputs for {int(self.input_groups[-1]) + 1:,} blocks, padded to {win_size}"
        )

    def _pad_windows(self, rows, lengths, labels):
        """(inputs [n, win_size, features], targets [n, win_size], groups [n]): targets are the event
        labels (0 without labels) and PADDING at padded positions; a block longer than win_size becomes
        consecutive inputs of at most block_chunk events, and groups gives each input its block's index."""
        chunk = self.block_chunk
        size = lambda n: chunk if chunk is not None and n > self.win_size else self.win_size
        pieces = [(w, start, min(size(n), n - start))
                  for w, n in enumerate(lengths) for start in range(0, n, size(n))]
        windows = np.tile(self.pad_row.astype(np.float32), (len(pieces), self.win_size, 1))
        targets = np.full((len(pieces), self.win_size), PADDING, dtype=np.float32)
        offsets = np.cumsum([0] + list(lengths))
        for i, (w, start, n) in enumerate(pieces):
            first = offsets[w] + start
            windows[i, :n] = rows[first:first + n]
            targets[i, :n] = 0 if labels is None else labels[first:first + n]
        return windows, targets, np.array([w for w, _, _ in pieces], dtype=np.int64)

    def _select_blocks(self, blocks):
        """Keep only the inputs of the listed test blocks (increasing block indices), renumbered
        0 .. len(blocks) - 1; inputs, scaling and vocabulary stay those of the full data set."""
        blocks = np.asarray(blocks)
        n_blocks = int(self.input_groups[-1]) + 1
        if (blocks.ndim != 1 or blocks.size == 0 or blocks.dtype.kind not in 'iu' or (blocks < 0).any()
                or (blocks >= n_blocks).any() or (np.diff(blocks.astype(np.int64)) <= 0).any()):
            raise ValueError('test_blocks must be a nonempty, increasing list of valid block indices.')
        keep = np.isin(self.input_groups, blocks)
        self.windows, self.window_targets = self.windows[keep], self.window_targets[keep]
        self.input_groups = np.searchsorted(blocks, self.input_groups[keep]).astype(np.int64)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        return self.windows[index], self.window_targets[index]


def get_loader_segment(config: dict, mode: str = 'train', ensemble_param=None, batch_size=None) -> DataLoader:
    """A DataLoader over one mode's block inputs; training batches are shuffled."""
    ds = BlockLoader(config, mode, ensemble_param)
    return DataLoader(dataset=ds, batch_size=int(batch_size or config['batch_size']),
                      shuffle=mode == 'train', num_workers=0)
