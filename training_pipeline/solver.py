import logging
import os
import time
import warnings

import numpy as np
import torch
import torch.nn as nn
import yaml

from cesal_core.data.loaders import get_loader_segment
from cesal_core.models.EMAT import EMAT
from cesal_core.utils.energy import energy_temperature, my_kl_loss
from cesal_core.utils.metrics import evaluate as _evaluate
from cesal_core.utils import steps as _steps
from cesal_core.utils.steps import fmt_secs as _fmt_secs


def adjust_learning_rate(optimizer: torch.optim.Optimizer, epoch: int, lr: float) -> None:
    new_lr = lr * (0.5 ** ((epoch - 1) // 1))
    for param_group in optimizer.param_groups:
        param_group['lr'] = new_lr
    logging.debug("Learning rate updated to %g", new_lr)


def _window_max(energies, targets):
    """One score per input from per-batch [B, win] energies and targets (padding < 0): its
    highest event energy, padding excluded."""
    return np.concatenate([np.where(t.numpy() >= 0, e, -np.inf).max(axis=1)
                           for e, t in zip(energies, targets)]).astype(np.float32)


def _block_max(scores, loader):
    """Per block: the highest of its inputs' scores (the loader splits a block longer than win_size
    into several inputs, dataset.input_groups); unchanged when every block is one input."""
    groups = getattr(loader.dataset, 'input_groups', None)
    if groups is None or len(groups) == 0 or groups[-1] + 1 == len(groups):
        return scores
    out = np.full(int(groups[-1]) + 1, -np.inf)
    np.maximum.at(out, groups, scores.astype(np.float64))
    return out.astype(scores.dtype)


def _same_inputs(a, b):
    """True when two scoring loaders yield the same inputs in the same batches (the thre and test
    sets are both every test block)."""
    da, db = a.dataset, b.dataset
    return (a.batch_size == b.batch_size and np.array_equal(da.windows, db.windows)
            and np.array_equal(da.window_targets, db.window_targets))


class EarlyStopping:
    def __init__(self, patience: int = 7, verbose: bool = False,
                 dataset_name: str = '', delta: float = 0):
        self.patience = patience
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.best_score2 = None
        self.early_stop = False
        self.val_loss_min = np.inf
        self.val_loss2_min = np.inf
        self.delta = delta
        self.dataset = dataset_name

    def __call__(self, val_loss, val_loss2, model, path, hyperparameter):
        score = -val_loss
        score2 = -val_loss2
        if self.best_score is None:
            self.best_score = score
            self.best_score2 = score2
            self._save(val_loss, val_loss2, model, path, hyperparameter)
        elif score < self.best_score + self.delta or score2 < self.best_score2 + self.delta:
            self.counter += 1
            logging.debug("EarlyStopping counter: %d / %d", self.counter, self.patience)
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.best_score2 = score2
            self._save(val_loss, val_loss2, model, path, hyperparameter)
            self.counter = 0

    def _save(self, val_loss, val_loss2, model, path, hyperparameter):
        if self.verbose:
            logging.debug(
                "Validation loss decreased (%.6f -> %.6f). Saving model...",
                self.val_loss_min, val_loss,
            )
        e, k, l, b = hyperparameter
        filename = f"{self.dataset}_e{e}_k{k}_l{l}_b{b}_checkpoint.pth"
        torch.save(model.state_dict(), os.path.join(path, filename))
        self.val_loss_min = val_loss
        self.val_loss2_min = val_loss2


class Solver:
    """One EM-AT learner of the BAT grid: training (AT's minimax objective; early stopping and the
    saved checkpoint use the learner's out-of-bag training blocks) and scoring (Eq. 2 energies, block
    score = highest event energy, EM-GMM threshold)."""

    def __init__(self, config: dict):
        self.__dict__.update(config)
        # Split each batch into pieces of this many inputs (training: gradients added, weighted by each
        # piece's share; scoring: inputs scored in pieces). Same computation, less GPU memory. None = whole batches.
        self.micro_batch = config.get('micro_batch')
        # AssDis = the mean of the KL terms over the layers (Anomaly Transformer, Eq. 2).
        self.energy_temperature = energy_temperature(self.e_layer_num)
        # Block scores the EM-GMM threshold is fit on, with the test block scores: 'train' (the learner's
        # own bootstrap sample) or 'out_of_bag' (its out-of-bag training blocks, held-out normal data).
        self.threshold_data = config.get('threshold_data', 'train')
        if self.threshold_data not in ('train', 'out_of_bag'):
            raise ValueError(f"threshold_data must be 'train' or 'out_of_bag', not {self.threshold_data!r}")
        # EM-GMM pool: those scores + the test block scores (True), or those scores only (False). No labels.
        self.gmm_fit_on_thre = bool(config.get('gmm_fit_on_thre', True))

        ensemble_param = [self.num_epochs, self.k, self.e_layer_num, self.batch_size]
        self.train_loader = get_loader_segment(config, 'train', ensemble_param, self.batch_size)
        self.vali_loader = get_loader_segment(config, 'val', ensemble_param, self.batch_size)
        self.test_loader = get_loader_segment(config, 'test', ensemble_param, self.batch_size)
        self.thre_loader = get_loader_segment(config, 'thre', ensemble_param, self.batch_size)

        self.build_model()
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.criterion = nn.MSELoss()

    def build_model(self) -> None:
        self.model = EMAT(
            win_size=self.win_size,
            enc_in=self.input_c,
            c_out=self.output_c,
            e_layers=self.e_layer_num,
        )
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        if torch.cuda.is_available():
            self.model.cuda()

    def _minimax_losses(self, input):
        """AT's two training objectives for one (micro-)batch: (rec - k * series, rec + k * prior)."""
        output, series, prior, _ = self.model(input)

        series_loss = prior_loss = 0.0
        for u in range(len(prior)):
            series_loss += (
                torch.mean(my_kl_loss(series[u], (
                    prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1)
                    .repeat(1, 1, 1, self.win_size)).detach()))
                + torch.mean(my_kl_loss((
                    prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1)
                    .repeat(1, 1, 1, self.win_size)).detach(), series[u]))
            )
            prior_loss += (
                torch.mean(my_kl_loss((
                    prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1)
                    .repeat(1, 1, 1, self.win_size)), series[u].detach()))
                + torch.mean(my_kl_loss(series[u].detach(), (
                    prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1)
                    .repeat(1, 1, 1, self.win_size))))
            )
        series_loss /= len(prior)
        prior_loss /= len(prior)

        rec_loss = self.criterion(output, input)
        return rec_loss - self.k * series_loss, rec_loss + self.k * prior_loss

    def _pieces(self, input):
        """The batch as (piece, share of the batch): the whole batch with share None unless micro_batch
        is set; every loss is a batch mean, so weighting each piece's loss by its share and adding the
        gradients gives the whole batch's update."""
        if not self.micro_batch or len(input) <= self.micro_batch:
            return [(input, None)]
        mb = self.micro_batch
        return [(input[j:j + mb], len(input[j:j + mb]) / len(input)) for j in range(0, len(input), mb)]

    def _batch_backward(self, input):
        """One training batch's gradients (added to the parameters' .grad); returns its loss1 value."""
        loss1_value = 0.0
        for piece, share in self._pieces(input):
            loss1, loss2 = self._minimax_losses(piece)
            if share is not None:   # micro-batches: each piece weighted by its share of the batch
                loss1, loss2 = loss1 * share, loss2 * share
            loss1_value += loss1.item()

            # Minimax: two backward passes to optimize series vs prior divergence
            loss1.backward(retain_graph=True)
            loss2.backward()
        return loss1_value

    def _scoring_batches(self, loader):
        """The loader's batches, split into micro_batch pieces when set (each input is scored on its
        own, so the split changes no value)."""
        for input_data, labels in loader:
            if not self.micro_batch:
                yield input_data, labels
                continue
            for j in range(0, len(input_data), self.micro_batch):
                yield input_data[j:j + self.micro_batch], labels[j:j + self.micro_batch]

    def vali(self, vali_loader) -> tuple:
        self.model.eval()
        loss_1, loss_2 = [], []

        for input_data, _ in vali_loader:
            input = input_data.float().to(self.device)
            batch_1 = batch_2 = 0.0
            for piece, share in self._pieces(input):
                l1, l2 = self._minimax_losses(piece)
                if share is None:
                    batch_1, batch_2 = l1.item(), l2.item()
                else:
                    batch_1 += share * l1.item()
                    batch_2 += share * l2.item()
            loss_1.append(batch_1)
            loss_2.append(batch_2)

        return np.average(loss_1), np.average(loss_2)

    def train(self) -> None:
        logging.debug("======================TRAIN MODE======================")

        time_now = time.time()
        path = self.model_save_path
        if not os.path.exists(path):
            os.makedirs(path)
        early_stopping = EarlyStopping(patience=3, verbose=True, dataset_name=self.dataset)
        train_steps = len(self.train_loader)
        logging.info(
            '   Training blocks: %s inputs; %s batches per epoch',
            f'{len(self.train_loader.dataset):,}', f'{train_steps:,}',
        )

        for epoch in range(self.num_epochs):
            iter_count = 0
            loss1_list = []
            epoch_time = time.time()
            self.model.train()

            for i, (input_data, labels) in enumerate(self.train_loader):
                self.optimizer.zero_grad()
                iter_count += 1
                input = input_data.float().to(self.device)
                loss1_list.append(self._batch_backward(input))

                if (i + 1) % 100 == 0:
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.num_epochs - epoch) * train_steps - i)
                    logging.debug('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                self.optimizer.step()

            epoch_secs = time.time() - epoch_time
            train_loss = np.average(loss1_list)
            vali_loss1, vali_loss2 = self.vali(self.vali_loader)

            logging.info(
                "      epoch %d/%d · train loss %.6f · check loss %.6f · %s",
                epoch + 1, self.num_epochs, train_loss, vali_loss1,
                _fmt_secs(epoch_secs),
            )
            logging.debug("Epoch %d, Steps %d", epoch + 1, train_steps)

            param = [self.num_epochs, self.k, self.e_layer_num, self.batch_size]
            early_stopping(vali_loss1, vali_loss2, self.model, path, param)
            if early_stopping.early_stop:
                logging.info("      stopped early — validation loss stopped improving")
                break

            adjust_learning_rate(self.optimizer, epoch + 1, self.lr)

    def _energies(self, net, loader):
        """Per scoring batch: (Eq. 2 energies [B, win_size], targets) — softmax(-AssDis) over the input's
        positions x the per-position reconstruction error."""
        criterion = nn.MSELoss(reduction='none')
        temperature = self.energy_temperature
        energies, targets = [], []
        for input_data, labels in self._scoring_batches(loader):
            input = input_data.float().to(self.device)
            output, series, prior, _ = net(input)
            loss = torch.mean(criterion(input, output), dim=-1)
            series_loss = 0.0
            prior_loss = 0.0
            for u in range(len(prior)):
                if u == 0:
                    series_loss = my_kl_loss(series[u], (
                            prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1,
                                                                                                   self.win_size)).detach()) * temperature
                    prior_loss = my_kl_loss(
                        (prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1,
                                                                                                self.win_size)),
                        series[u].detach()) * temperature
                else:
                    series_loss += my_kl_loss(series[u], (
                            prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1,
                                                                                                   self.win_size)).detach()) * temperature
                    prior_loss += my_kl_loss(
                        (prior[u] / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1).repeat(1, 1, 1,
                                                                                                self.win_size)),
                        series[u].detach()) * temperature
            metric = torch.softmax(-series_loss - prior_loss, dim=-1)
            cri = metric * loss
            energies.append(cri.detach().cpu().numpy())
            targets.append(labels)
        return energies, targets

    @torch.no_grad()   # scoring only: no autograd graph per batch (same values, far less GPU memory)
    def singlemodelpred(self) -> tuple:
        """Score this learner: fit its EM-GMM threshold (written to threshold_output) and return its
        (block predictions, block labels) on the test set."""
        fileparam = f"e{self.num_epochs}_k{self.k}_l{self.e_layer_num}_b{self.batch_size}"
        # Silence torch.load's weights_only FutureWarning, otherwise printed once per learner.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=FutureWarning,
                                    message=".*weights_only.*")
            state = torch.load(
                os.path.join(str(self.model_save_path),
                             str(self.dataset) + '_' + fileparam + '_checkpoint.pth'),
                map_location=self.device,
            )
        self.model.load_state_dict(state)
        self.model.eval()
        net = self.model

        logging.debug("---------------------Predicting model %s---------------------", fileparam)

        # (1) Block scores of the learner's training sample, or of its out-of-bag training blocks
        pool_loader = self.vali_loader if self.threshold_data == 'out_of_bag' else self.train_loader
        energies, targets = self._energies(net, pool_loader)
        train_scores = _window_max(energies, targets)
        if self.threshold_data == 'out_of_bag':   # in block order (the shuffled train loader is not)
            train_scores = _block_max(train_scores, self.vali_loader)

        # (2) Block scores of the test blocks (the 'thre' pass; no labels are used for the threshold)
        thre_batches = self._energies(net, self.thre_loader) if self.gmm_fit_on_thre else ([], [])
        pool = train_scores
        if self.gmm_fit_on_thre:
            thre_scores = _block_max(_window_max(*thre_batches), self.thre_loader)
            pool = np.concatenate([train_scores, thre_scores])
        self._cache_scores('gmm_pool', pool)

        # EM-AT's EM-GMM automated thresholding
        thresh, normal_ratio, _ = EMAT.fit_threshold(
            pool,
            covariance_type=self.gmm_covariance_type,
            max_iter=self.gmm_max_iter,
            init_params=self.gmm_init_params,
            n_init=self.gmm_n_init,
            majority=self.gmm_majority,
        )
        logging.debug("Normal data ratio: %s", normal_ratio)
        logging.debug("Threshold: %g", thresh)
        self._update_threshold_config(thresh)

        # (3) Test block scores: the thre pass scored these very inputs in the same batches (scoring is
        # deterministic), so its energies are reused.
        if self.gmm_fit_on_thre and _same_inputs(self.thre_loader, self.test_loader):
            energies, labels = list(thre_batches[0]), list(thre_batches[1])
            logging.debug("Test inputs = thre inputs: reusing the thre pass's energies")
        else:
            energies, labels = self._energies(net, self.test_loader)
        test_scores = _block_max(_window_max(energies, labels), self.test_loader)
        block_labels = _block_max(np.concatenate([t.numpy().max(axis=1) for t in labels]).astype(int),
                                  self.test_loader)
        self._cache_scores('test', test_scores)
        self._cache_scores('labels', block_labels)
        # One decision per test block: its highest event score against the threshold.
        pred = (test_scores > thresh).astype(int)
        return pred, block_labels

    def test(self) -> None:
        logging.debug("======================TEST MODE======================")
        pred, gt = self.singlemodelpred()
        _evaluate(gt, pred)

    def _model_name(self) -> str:
        return f"{self.dataset}_e{self.num_epochs}_k{self.k}_l{self.e_layer_num}_b{self.batch_size}"

    def _cache_scores(self, kind: str, values: np.ndarray) -> None:
        """Save a learner's block scores (or the block labels) beside the thresholds, in scores/."""
        out_dir = os.path.join(os.path.dirname(self.threshold_output), 'scores')
        os.makedirs(out_dir, exist_ok=True)
        name = 'test_labels' if kind == 'labels' else f"{self._model_name()}_{kind}"
        dtype = np.int8 if kind == 'labels' else np.float32
        try:
            np.save(os.path.join(out_dir, f"{name}.npy"), np.asarray(values).reshape(-1).astype(dtype))
        except Exception as exc:
            logging.warning("Could not cache %s scores for '%s': %s", kind, self._model_name(), exc)

    def _update_threshold_config(self, thresh: float) -> None:
        """Write or update the learner's EM-GMM threshold in threshold_output."""
        cfg_path = self.threshold_output
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        model_name = self._model_name()

        cfg_data: dict = {}
        if os.path.exists(cfg_path):
            try:
                with open(cfg_path, 'r') as f:
                    loaded = yaml.safe_load(f)
                    if isinstance(loaded, dict):
                        cfg_data = loaded
            except Exception as exc:
                logging.warning("Failed to load '%s': %s. Overwriting.", cfg_path, exc)

        models = cfg_data.get('models', [])
        if not isinstance(models, list):
            models = []

        for m in models:
            if m.get('name') == model_name:
                m['threshold'] = float(thresh)
                break
        else:
            models.append({'name': model_name, 'threshold': float(thresh)})

        cfg_data['models'] = models

        try:
            with open(cfg_path, 'w') as f:
                yaml.safe_dump(cfg_data, f, sort_keys=False)
            logging.debug("Saved threshold %g for model '%s' into '%s'.", thresh, model_name, cfg_path)
            _steps.current().tick("thresholds written")
            _steps.current().detail("rewriting thresholds in", cfg_path)
        except Exception as exc:
            logging.warning("Failed to write threshold config '%s': %s", cfg_path, exc)
