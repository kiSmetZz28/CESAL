import numpy as np
import torch
import torch.nn as nn


def energy_temperature(e_layer_num: int) -> float:
    """KL temperature of the anomaly score: AssDis is the mean of the KL terms over the
    encoder's layers (Anomaly Transformer, Eq. 2), i.e. 1 / e_layer_num per layer term."""
    return 1.0 / e_layer_num


def block_scores(energy: np.ndarray, real: np.ndarray) -> np.ndarray:
    """One score per input: its highest energy over the real events, padding excluded.
    energy, real: [n_inputs, win_size]."""
    return np.where(real, energy, -np.inf).max(axis=1)


def split_blocks(groups) -> bool:
    """True when some block spans several inputs: the loader cuts a block longer than win_size
    into consecutive inputs (block_chunk), and ``groups`` gives each input its block's index."""
    return groups is not None and len(groups) > 0 and int(groups[-1]) + 1 != len(groups)


def group_max(scores: np.ndarray, groups) -> np.ndarray:
    """Per block, the highest score of its inputs: scores [n_inputs] or [n_inputs, n_learners]
    -> [n_blocks] or [n_blocks, n_learners]. Unchanged when no block is split."""
    if not split_blocks(groups):
        return scores
    groups = np.asarray(groups)
    out = np.full((int(groups[-1]) + 1,) + scores.shape[1:], -np.inf)
    np.maximum.at(out, groups, scores.astype(np.float64))
    return out.astype(scores.dtype)


def my_kl_loss(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Symmetric KL divergence term used in the Anomaly Transformer loss."""
    res = p * (torch.log(p + 0.0001) - torch.log(q + 0.0001))
    return torch.mean(torch.sum(res, dim=-1), dim=1)


def compute_energy_batch(
    model: nn.Module,
    x: torch.Tensor,
    win_size: int,
    temperature: float,
) -> np.ndarray:
    """Anomaly energy (Eq. 2: softmax(-AssDis) over the input's positions x reconstruction
    error) for a batch [B, win_size, n_features], as Solver.singlemodelpred scores it (model
    already in eval mode; ``temperature`` = energy_temperature(e_layers)).

    Returns [B, win_size]: one energy per position; block_scores turns it into one score per
    input.
    """
    criterion = nn.MSELoss(reduction='none')
    device = next(model.parameters()).device
    x = x.to(device)

    with torch.no_grad():
        output, series, prior, _ = model(x)
        loss = torch.mean(criterion(x, output), dim=-1)

        series_loss = prior_loss = 0.0
        for u in range(len(prior)):
            norm = (
                prior[u]
                / torch.unsqueeze(torch.sum(prior[u], dim=-1), dim=-1)
                .repeat(1, 1, 1, win_size)
            )
            kl_s = my_kl_loss(series[u], norm.detach()) * temperature
            kl_p = my_kl_loss(norm, series[u].detach()) * temperature
            if u == 0:
                series_loss, prior_loss = kl_s, kl_p
            else:
                series_loss += kl_s
                prior_loss += kl_p

        metric = torch.softmax((-series_loss - prior_loss), dim=-1)
        energy = (metric * loss).detach().cpu().numpy()

    return energy
