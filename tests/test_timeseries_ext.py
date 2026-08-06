"""Extended time-series tests: fractional differencing, CUSUM break events, spectral
estimators, rolling entropy, and the scalar Kalman filters.

Each function is checked against a synthetic process with a *known* answer — a random
walk for fracdiff's memory/stationarity trade-off, an injected mean shift for CUSUM,
a pure sinusoid for the periodogram, a simulated local-level model for the Kalman
filter and a ramping true beta for dynamic_beta. Seeded and fast.
"""
import numpy as np
import pandas as pd

from edgekit import timeseries as ts


def _rng(seed=11):
    return np.random.default_rng(seed)


# ---- fracdiff --------------------------------------------------------------------


def test_fracdiff_d0_is_identity():
    s = pd.Series(100.0 + np.cumsum(_rng(1).normal(0, 1, 300)))
    fd0 = ts.fracdiff(s, 0.0)
    assert np.allclose(fd0.to_numpy(), s.to_numpy())


def test_fracdiff_d1_is_first_difference():
    s = pd.Series(100.0 + np.cumsum(_rng(1).normal(0, 1, 300)))
    fd1 = ts.fracdiff(s, 1.0)
    ref = s.diff()
    assert np.isnan(fd1.iloc[0])
    mask = fd1.notna()
    assert np.allclose(fd1[mask].to_numpy(), ref[mask].to_numpy())


def test_fracdiff_keeps_memory_while_reducing_persistence():
    walk = pd.Series(np.cumsum(_rng(2).normal(0, 1, 2000)))
    fd = ts.fracdiff(walk, 0.4)
    both = pd.concat([walk, fd], axis=1).dropna()
    corr = np.corrcoef(both.iloc[:, 0], both.iloc[:, 1])[0, 1]
    assert corr > 0.6                       # still strongly tied to the level (memory kept)
    ac_walk = ts.autocorr(walk.to_numpy(), 1)
    ac_fd = ts.autocorr(fd.dropna().to_numpy(), 1)
    assert ac_fd < ac_walk                  # but closer to stationary than the walk


# ---- cusum breaks ----------------------------------------------------------------


def test_cusum_breaks_quiet_on_white_noise():
    quiet = pd.Series(_rng(3).normal(0, 1, 800))
    assert ts.cusum_breaks(quiet) == []


def test_cusum_breaks_fires_at_mean_shift():
    s = pd.Series(_rng(3).normal(0, 1, 800))
    s.iloc[400:] += 10.0
    events = ts.cusum_breaks(s)
    assert len(events) >= 1
    assert any(395 <= e <= 410 for e in events)


# ---- spectral --------------------------------------------------------------------


def test_periodogram_peaks_at_cycle_frequency():
    t = np.arange(400)
    x = np.sin(2.0 * np.pi * t / 20.0)      # 20-bar cycle -> 0.05 cycles/bar
    freq, power = ts.periodogram(x)
    assert np.isclose(freq[np.argmax(power)], 0.05, atol=0.005)
    assert freq.min() >= 0.0 and freq.max() <= 0.5


def test_spectral_density_smoother_than_periodogram():
    x = _rng(4).normal(0, 1, 1024)          # flat true spectrum
    _, raw = ts.periodogram(x)
    freq, smooth = ts.spectral_density(x, n_smooth=7)
    assert len(smooth) == len(raw) == len(freq)
    assert np.var(smooth) < 0.5 * np.var(raw)          # variance knocked down...
    assert np.isclose(smooth.mean(), raw.mean(), rtol=0.1)  # ...without moving the level


# ---- entropy ---------------------------------------------------------------------


def test_shannon_entropy_bounds_and_contrast():
    noise = ts.shannon_entropy(_rng(5).normal(0, 1, 400), bins=10, window=100)
    assert noise.iloc[:99].isna().all()     # warmup
    tail = noise.dropna()
    assert ((tail > 0) & (tail <= np.log2(10) + 1e-9)).all()
    conc = np.zeros(400)
    conc[::50] = 5.0                        # almost all mass in one bin
    conc_ent = ts.shannon_entropy(conc, bins=10, window=100)
    assert conc_ent.dropna().mean() < tail.mean()  # concentration = low entropy


# ---- kalman filter / dynamic beta ------------------------------------------------


def test_kalman_filter_beats_raw_observations():
    rng = _rng(6)
    n = 2000
    level = np.cumsum(rng.normal(0, np.sqrt(1e-5), n))          # slow drift
    obs = level + rng.normal(0, np.sqrt(1e-3), n)               # noisy observations
    filt = ts.kalman_filter(obs).to_numpy()
    mse_filt = np.mean((filt[100:] - level[100:]) ** 2)
    mse_obs = np.mean((obs[100:] - level[100:]) ** 2)
    assert mse_filt < 0.5 * mse_obs         # filter recovers the level far better


def test_kalman_filter_index_and_warmup():
    idx = pd.date_range("2024-01-01", periods=50, freq="D")
    y = pd.Series(np.linspace(0, 1, 50), index=idx)
    out = ts.kalman_filter(y)
    assert (out.index == idx).all()
    assert np.isclose(out.iloc[0], y.iloc[0])   # diffuse start on first observation


def test_dynamic_beta_tracks_ramp():
    rng = _rng(7)
    n = 1500
    x = rng.normal(0, 1.0, n)
    beta_true = np.linspace(0.5, 1.5, n)
    y = beta_true * x + rng.normal(0, 0.05, n)
    b = ts.dynamic_beta(y, x).to_numpy()
    assert abs(np.mean(b[100:200]) - np.mean(beta_true[100:200])) < 0.15  # early ~ 0.5
    assert abs(np.mean(b[-100:]) - 1.5) < 0.15                            # final ~ 1.5
