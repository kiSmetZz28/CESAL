"""EM-AT base learner (paper Sec. 3.5.1): the Anomaly Transformer encoder plus
EM-GMM automated thresholding.
"""
import logging
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attn import AnomalyAttention, AttentionLayer
from .embed import DataEmbedding, TokenEmbedding


# EM-GMM automated thresholding
GMM_RANDOM_STATE = 42
# The fitted mixture can depend on the BLAS/OpenMP thread count, so it is fitted on one
# thread: the result is then the same on any machine.
GMM_THREADS = 1
# The number of components is chosen by BIC over these counts.
GMM_BIC_COMPONENTS = tuple(range(2, 9))


def fit_mixture(
    energy: np.ndarray,
    covariance_type: str = 'full',
    max_iter: int = 100,
    init_params: str = 'k-means++',
    n_init: int = 10,
    components=GMM_BIC_COMPONENTS,
):
    """Fit Gaussian mixtures with EM to scores of shape [N, 1], one per component count in
    ``components``, and return the one with the lowest BIC (sklearn's GaussianMixture.bic;
    ties: fewer components)."""
    from sklearn.mixture import GaussianMixture
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=GMM_THREADS):
        best = None
        for n in components:
            gm = GaussianMixture(
                n_components=n,
                covariance_type=covariance_type,
                max_iter=max_iter,
                init_params=init_params,
                n_init=n_init,
                random_state=GMM_RANDOM_STATE,
            ).fit(energy)
            bic = gm.bic(energy)
            if best is None or bic < best[0]:
                best = (bic, gm)
        logging.debug("BIC chose %d components", best[1].n_components)
        return best[1]


class EncoderLayer(nn.Module):
    def __init__(self, attention, d_model, d_ff=None, dropout=0.1, activation="relu"):
        super(EncoderLayer, self).__init__()
        d_ff = d_ff or 4 * d_model
        self.attention = attention
        self.conv1 = nn.Conv1d(in_channels=d_model, out_channels=d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(in_channels=d_ff, out_channels=d_model, kernel_size=1)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.activation = F.relu if activation == "relu" else F.gelu

    def forward(self, x, attn_mask=None):
        new_x, attn, mask, sigma = self.attention(
            x, x, x,
            attn_mask=attn_mask
        )
        x = x + self.dropout(new_x)
        y = x = self.norm1(x)
        y = self.dropout(self.activation(self.conv1(y.transpose(-1, 1))))
        y = self.dropout(self.conv2(y).transpose(-1, 1))

        return self.norm2(x + y), attn, mask, sigma


class Encoder(nn.Module):
    def __init__(self, attn_layers, norm_layer=None):
        super(Encoder, self).__init__()
        self.attn_layers = nn.ModuleList(attn_layers)
        self.norm = norm_layer

    def forward(self, x, attn_mask=None):
        series_list = []
        prior_list = []
        sigma_list = []
        for attn_layer in self.attn_layers:
            x, series, prior, sigma = attn_layer(x, attn_mask=attn_mask)
            series_list.append(series)
            prior_list.append(prior)
            sigma_list.append(sigma)

        if self.norm is not None:
            x = self.norm(x)

        return x, series_list, prior_list, sigma_list


class EMAT(nn.Module):
    def __init__(self, win_size, enc_in, c_out, d_model=512, n_heads=8, e_layers=3, d_ff=512,
                 dropout=0.0, activation='gelu', output_attention=True):
        super(EMAT, self).__init__()
        self.output_attention = output_attention

        self.embedding = DataEmbedding(enc_in, d_model, dropout)

        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        AnomalyAttention(win_size, False, attention_dropout=dropout, output_attention=output_attention),
                        d_model, n_heads),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation
                ) for l in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model)
        )

        self.projection = nn.Linear(d_model, c_out, bias=True)

    def forward(self, x):
        enc_out = self.embedding(x)
        enc_out, series, prior, sigmas = self.encoder(enc_out)
        enc_out = self.projection(enc_out)

        if self.output_attention:
            return enc_out, series, prior, sigmas
        else:
            return enc_out

    @staticmethod
    def fit_threshold(
        energy: np.ndarray,
        covariance_type: str = 'full',
        max_iter: int = 100,
        init_params: str = 'k-means++',
        n_init: int = 10,
        majority: float = 0.5,
    ) -> Tuple[float, float, List[Tuple[int, float]]]:
        """EM-GMM automated thresholding (paper Sec. 3.5.1): fit a Gaussian mixture to the
        scores with EM (component count by BIC over GMM_BIC_COMPONENTS), order the components
        by their means mu_1 <= ... <= mu_M, and accumulate the lowest-mean ones until their
        mixture weights reach ``majority`` (tau). The normal ratio r (%) is that weight sum and
        the threshold λ the r-th percentile of the scores. Returns (λ, r, every component's
        (index, weight %) in mean order). A block is anomalous when its score is strictly
        greater than λ.
        """
        if not 0 < float(majority) <= 1:
            raise ValueError(f"gmm_majority must be in (0, 1], not {majority!r}")
        energy = np.asarray(energy)
        gm = fit_mixture(energy.reshape(-1, 1), covariance_type, max_iter, init_params, n_init)
        order = np.argsort(gm.means_.ravel())
        weights = gm.weights_[order]
        u = int(np.searchsorted(np.cumsum(weights), float(majority) - 1e-12)) + 1   # smallest u reaching tau
        normal_ratio = float(np.sum(weights[:u])) * 100
        cluster_pcts = [(int(k), float(w) * 100) for k, w in zip(order, weights)]
        logging.debug("Components by mean (weight %%): %s; normal = the lowest %d", cluster_pcts, u)
        threshold = float(np.percentile(energy, min(normal_ratio, 100.0)))
        return threshold, normal_ratio, cluster_pcts
