"""Feature engineering for meta-labelling. Every feature at bar ``i`` uses only
bars ``<= i`` — the causal contract; the pipeline reads the row at
``entry_index - 1`` (the closed signal bar) for each label.

Families are toggled by name (``build_features(df, ["price","trend",...])``), so an
experiment declares its inputs in config and the surface stays fixed. Generalised
from the FX research build to price units (no pip scaling) and trimmed to the
families computable from numpy/pandas + :mod:`edgekit.indicators`; each keeps its
original causal construction. Higher-timeframe (mtf) context is shifted by one
completed bar so it never peeks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..indicators import adx as _adx
from ..indicators import atr as _atr

FAMILIES = ["price", "atr", "trend", "macd", "structure", "volume", "time", "mtf",
            "reversal", "extra"]


def _safe_div(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.divide(a, b, out=np.zeros_like(a), where=np.abs(b) > 1e-12)


def build_features(df: pd.DataFrame, families: list[str] | None = None,
                   mtf_rule: str = "1h") -> pd.DataFrame:
    """Build the selected causal feature families as a DataFrame aligned to ``df``.

    ``families`` defaults to all of :data:`FAMILIES`. ``mtf_rule`` is the pandas
    offset for the higher-timeframe context (shifted one completed bar).
    """
    families = list(FAMILIES if families is None else families)
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    has_vol = "tick_volume" in df.columns
    v = df["tick_volume"].to_numpy(float) if has_vol else None
    idx = df.index
    cs = pd.Series(c, index=idx)
    feat: dict[str, np.ndarray] = {}

    a = _atr(h, l, c, 14, wilder=True)
    rng = h - l
    body = c - o

    if "price" in families:
        for w in (1, 3, 6, 12, 48):
            feat[f"ret_{w}"] = cs.pct_change(w).to_numpy()
        feat["body_frac"] = _safe_div(np.abs(body), rng)
        feat["close_loc"] = _safe_div((c - l) - (h - c), rng)          # -1..+1
        upper_wick = h - np.maximum(o, c)
        lower_wick = np.minimum(o, c) - l
        feat["wick_imb"] = _safe_div(upper_wick - lower_wick, rng)
        feat["range_atr"] = _safe_div(rng, a)

    if "atr" in families:
        feat["atr"] = a
        med = pd.Series(a, index=idx).rolling(96, min_periods=20).median().to_numpy()
        feat["atr_regime"] = _safe_div(a, med)

    if "trend" in families:
        ema20 = cs.ewm(span=20, adjust=False).mean()
        ema50 = cs.ewm(span=50, adjust=False).mean()
        feat["ema20_slope"] = _safe_div(ema20.diff(6).to_numpy(), a)
        feat["ema50_slope"] = _safe_div(ema50.diff(12).to_numpy(), a)
        feat["ema_align"] = (np.sign(c - ema20.to_numpy()) +
                             np.sign(ema20.to_numpy() - ema50.to_numpy()))
        feat["adx"] = _adx(h, l, c, 14)
        net = cs.diff(20).abs()                                        # Kaufman efficiency ratio
        path = cs.diff().abs().rolling(20, min_periods=5).sum()
        feat["efficiency_ratio"] = _safe_div(net.to_numpy(), path.to_numpy())
        feat["pullback_from_high"] = _safe_div(
            pd.Series(h, index=idx).rolling(20, min_periods=5).max().to_numpy() - c, a)
        feat["pullback_from_low"] = _safe_div(
            c - pd.Series(l, index=idx).rolling(20, min_periods=5).min().to_numpy(), a)

    if "macd" in families:
        macd_line = (cs.ewm(span=12, adjust=False).mean() - cs.ewm(span=26, adjust=False).mean())
        signal = macd_line.ewm(span=9, adjust=False).mean()
        hist = macd_line - signal
        feat["macd_line"] = macd_line.to_numpy()
        feat["macd_hist"] = hist.to_numpy()
        feat["macd_hist_slope"] = hist.diff(3).to_numpy()
        feat["macd_cross"] = np.sign((macd_line - signal).to_numpy())

    if "structure" in families:
        hi20 = pd.Series(h, index=idx).rolling(20, min_periods=5).max().to_numpy()
        lo20 = pd.Series(l, index=idx).rolling(20, min_periods=5).min().to_numpy()
        width = np.where(hi20 > lo20, hi20 - lo20, np.nan)
        feat["range_pos"] = _safe_div(c - lo20, width)
        feat["dist_swing_hi_atr"] = _safe_div(hi20 - c, a)
        feat["dist_swing_lo_atr"] = _safe_div(c - lo20, a)
        # prior-day levels (causal: previous UTC day's H/L/C, shifted one day)
        day = idx.normalize()
        dd = pd.DataFrame({"h": h, "l": l, "c": c}, index=idx)
        daily = dd.groupby(day).agg({"h": "max", "l": "min", "c": "last"})
        pdh = daily["h"].shift(1).reindex(day).to_numpy()
        pdl = daily["l"].shift(1).reindex(day).to_numpy()
        pdc = daily["c"].shift(1).reindex(day).to_numpy()
        feat["dist_pdh_atr"] = _safe_div(pdh - c, a)
        feat["dist_pdl_atr"] = _safe_div(c - pdl, a)
        feat["dist_pdc_atr"] = _safe_div(c - pdc, a)

    if "volume" in families and has_vol:
        vs = pd.Series(v, index=idx)
        tod = (idx.hour * 60 + idx.minute)
        base = vs.groupby(tod).transform(lambda s: s.rolling(20, min_periods=5).median())
        feat["vol_surge"] = _safe_div(v, base.to_numpy())
        feat["vol_z"] = ((vs - vs.rolling(96, min_periods=20).mean()) /
                         vs.rolling(96, min_periods=20).std()).to_numpy()

    if "time" in families:
        mod = (idx.hour * 60 + idx.minute).to_numpy()
        feat["tod_sin"] = np.sin(2 * np.pi * mod / 1440)
        feat["tod_cos"] = np.cos(2 * np.pi * mod / 1440)
        dow = idx.dayofweek.to_numpy()
        feat["dow_sin"] = np.sin(2 * np.pi * dow / 7)
        feat["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    if "reversal" in families:
        delta = cs.diff()
        up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rsi = 100 - 100 / (1 + _safe_div(up.to_numpy(), dn.to_numpy()))
        feat["rsi"] = rsi
        sma = cs.rolling(20, min_periods=5).mean()
        std = cs.rolling(20, min_periods=5).std()
        feat["boll_pctb"] = _safe_div(c - sma.to_numpy(), 2 * std.to_numpy())
        vel = _safe_div(cs.diff(6).to_numpy(), a)
        feat["velocity"] = vel
        feat["acceleration"] = pd.Series(vel, index=idx).diff(3).to_numpy()
        feat["streak5"] = pd.Series(np.sign(cs.diff().to_numpy()),
                                    index=idx).rolling(5, min_periods=1).sum().to_numpy()
        feat["wick_up_atr"] = _safe_div(h - np.maximum(o, c), a)
        feat["wick_dn_atr"] = _safe_div(np.minimum(o, c) - l, a)

    if "extra" in families:
        ret1 = cs.diff()
        feat["ret_z"] = _safe_div(ret1.to_numpy(), ret1.rolling(96, min_periods=20).std().to_numpy())
        feat["autocorr1"] = ret1.rolling(50, min_periods=20).corr(ret1.shift(1)).to_numpy()
        feat["body_atr"] = _safe_div(np.abs(body), a)
        po, pc = np.roll(o, 1), np.roll(c, 1)
        ph, pl = np.roll(h, 1), np.roll(l, 1)
        pbody = pc - po
        feat["bull_engulf"] = ((body > 0) & (pbody < 0) & (c >= po) & (o <= pc)).astype(float)
        feat["bear_engulf"] = ((body < 0) & (pbody > 0) & (c <= po) & (o >= pc)).astype(float)
        feat["inside_bar"] = ((h < ph) & (l > pl)).astype(float)
        feat["outside_bar"] = ((h > ph) & (l < pl)).astype(float)
        feat["bull_engulf"][0] = feat["bear_engulf"][0] = 0.0          # np.roll wrap guard
        feat["inside_bar"][0] = feat["outside_bar"][0] = 0.0

    if "mtf" in families:
        # higher-TF context from COMPLETED bars only (shift 1 -> no leak), ffilled down
        agg = {"open": "first", "high": "max", "low": "min", "close": "last"}
        htf = df[["open", "high", "low", "close"]].resample(mtf_rule).agg(agg).dropna()
        if len(htf) > 26:
            htf_ema = htf["close"].ewm(span=24, adjust=False).mean()
            htf_trend = np.sign(htf["close"] - htf_ema)
            htf_atr = _atr(htf["high"].to_numpy(), htf["low"].to_numpy(),
                           htf["close"].to_numpy(), 14, wilder=True)
            hf = pd.DataFrame({"htf_trend": htf_trend.shift(1),
                               "htf_atr": pd.Series(htf_atr, index=htf.index).shift(1)},
                              index=htf.index)
            aligned = hf.reindex(idx, method="ffill")
            feat["htf_trend"] = aligned["htf_trend"].to_numpy()
            feat["htf_atr"] = aligned["htf_atr"].to_numpy()

    fdf = pd.DataFrame(feat, index=idx)
    return fdf.replace([np.inf, -np.inf], np.nan)
