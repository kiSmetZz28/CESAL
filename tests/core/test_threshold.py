import numpy as np
import pytest

from cesal_core.models.EMAT import EMAT, GMM_BIC_COMPONENTS, fit_mixture


def test_fit_mixture_picks_the_lowest_bic(small_energy):
    from sklearn.mixture import GaussianMixture
    x = small_energy.reshape(-1, 1)
    gm = fit_mixture(x)
    bics = {n: GaussianMixture(n_components=n, covariance_type='full', max_iter=100, init_params='k-means++',
                               n_init=10, random_state=42).fit(x).bic(x) for n in GMM_BIC_COMPONENTS}
    assert gm.n_components == min(bics, key=bics.get)


def test_fit_mixture_runs_on_one_thread(small_energy, monkeypatch):
    """The fit depends on the BLAS/OpenMP thread count, so it is pinned to one thread."""
    from sklearn.mixture import GaussianMixture
    from threadpoolctl import threadpool_info

    seen = []
    original = GaussianMixture.fit

    def recording_fit(self, X, y=None):
        seen.extend(pool['num_threads'] for pool in threadpool_info())
        return original(self, X, y)

    monkeypatch.setattr(GaussianMixture, 'fit', recording_fit)
    fit_mixture(small_energy.reshape(-1, 1), components=(2,))
    assert seen and set(seen) == {1}


@pytest.mark.parametrize('covariance_type, majority', [('full', 0.5), ('tied', 0.95)])
def test_threshold_follows_the_majority_rule(covariance_type, majority):
    """Components in mean order, the lowest-mean ones until their weights reach tau; threshold =
    that weight sum as a percentile of the scores."""
    rng = np.random.default_rng(0)
    energy = np.concatenate([rng.normal(0.1, 0.02, 700), rng.normal(0.5, 0.05, 250), rng.normal(2.0, 0.1, 50)])
    thresh, ratio, pcts = EMAT.fit_threshold(energy, covariance_type=covariance_type, majority=majority)
    gm = fit_mixture(energy.reshape(-1, 1), covariance_type)
    order = np.argsort(gm.means_.ravel())
    weights = gm.weights_[order]
    u = next(i + 1 for i in range(len(weights)) if weights[:i + 1].sum() >= majority - 1e-12)
    assert ratio == pytest.approx(weights[:u].sum() * 100)
    assert thresh == pytest.approx(np.percentile(energy, min(ratio, 100)))
    assert [k for k, _ in pcts] == order.tolist() and sum(p for _, p in pcts) == pytest.approx(100)
    assert energy.min() <= thresh <= energy.max()


def test_threshold_rejects_a_majority_outside_0_1(small_energy):
    for bad in (0, 1.5, -0.2):
        with pytest.raises(ValueError):
            EMAT.fit_threshold(small_energy, majority=bad)
