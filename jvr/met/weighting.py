"""Heat-stress-weighted directional weights for the two design windows.

Proposal section 03:

    W_day(theta)   = sum_h f(theta, h) * max(0, UTCI_h - 32 C)
    W_night(theta) = sum_h f(theta, h) * max(0, Ta_h  - T*_night)

Summing the exceedance over every observed hour that falls in the window and
in sector theta is the same as frequency times mean exceedance. Weights are
normalised to sum to one within each window. Windows are never combined.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import AST_OFFSET_H, DesignWindow, sector_edges


def to_ast(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Naive-UTC index -> naive AST index."""
    return pd.DatetimeIndex(index) + pd.Timedelta(hours=AST_OFFSET_H)


def in_sector(wd: np.ndarray, start: float, end: float) -> np.ndarray:
    """True where direction lies in [start, end) clockwise (handles wrap through 360)."""
    wd = np.asarray(wd, float) % 360.0
    if start <= end:
        return (wd >= start) & (wd < end)
    return (wd >= start) | (wd < end)


def sector_index(wd: np.ndarray, edges: list[tuple[float, float]]) -> np.ndarray:
    """Index of the sector bin each direction falls in (-1 for NaN / calm)."""
    out = np.full(np.shape(wd), -1, dtype=int)
    for k, (a, b) in enumerate(edges):
        out[in_sector(wd, a, b) & np.isfinite(wd)] = k
    return out


def window_mask(index: pd.DatetimeIndex, window: DesignWindow) -> np.ndarray:
    ast = to_ast(index)
    return np.isin(ast.hour, window.hours_ast) & np.isin(ast.month, window.months)


def sector_mask(wd: np.ndarray, window: DesignWindow) -> np.ndarray:
    m = np.zeros(np.shape(wd), dtype=bool)
    for a, b in window.sectors:
        m |= in_sector(wd, a, b)
    return m


def provisional_night_threshold(ta: pd.Series, window: DesignWindow, quantile: float = 0.5) -> float:
    """Placeholder T*_night until gap G5 is closed with health data.

    Uses a quantile of the window's own nocturnal temperatures, so the weight
    goes to the hotter half (by default) of summer nights. The value and its
    sensitivity are reported, never hidden.
    """
    m = window_mask(ta.index, window)
    return float(np.nanquantile(ta[m], quantile))


def direction_weights(df: pd.DataFrame, window: DesignWindow, stress_col: str, threshold: float,
                      edges: list[tuple[float, float]] | None = None,
                      restrict_to_window_sectors: bool = True) -> pd.DataFrame:
    """Per-sector weights for one design window.

    ``df``: hourly UTC frame with ``wd`` (deg, NaN when calm), ``calm`` (bool)
    and the stress variable ``stress_col`` (UTCI or Ta, deg C).

    Returns one row per sector with hours, frequency, mean exceedance, raw
    weight and normalised weight. Calm hours are reported in ``df.attrs``
    because no layout can ventilate them and they must not inflate any sector.
    """
    edges = edges or sector_edges()
    m = window_mask(df.index, window)
    d = df.loc[m].copy()
    exc = np.clip(d[stress_col].to_numpy() - threshold, 0, None)
    d["exceed"] = exc
    calm = d["calm"].to_numpy(bool) | ~np.isfinite(d["wd"].to_numpy())
    use = ~calm
    if restrict_to_window_sectors:
        use &= sector_mask(d["wd"].to_numpy(), window)
    k = sector_index(d["wd"].to_numpy(), edges)
    rows = []
    n_total = int(np.isfinite(d[stress_col]).sum())
    for i, (a, b) in enumerate(edges):
        sel = use & (k == i) & np.isfinite(exc)
        rows.append({
            "sector": f"{a:g}-{b:g}", "start": a, "end": b,
            "hours": int(sel.sum()),
            "frequency": sel.sum() / max(n_total, 1),
            "mean_exceedance": float(exc[sel].mean()) if sel.any() else 0.0,
            "raw_weight": float(exc[sel].sum()),
        })
    w = pd.DataFrame(rows)
    tot = w["raw_weight"].sum()
    w["weight"] = w["raw_weight"] / tot if tot > 0 else 0.0
    w.attrs.update({
        "window": window.name, "threshold": threshold, "hours_in_window": n_total,
        "calm_hours": int(calm.sum()), "calm_exceedance": float(exc[calm & np.isfinite(exc)].sum()),
        "out_of_sector_exceedance": float(exc[~calm & ~use & np.isfinite(exc)].sum()),
    })
    return w


def frequency_weights(df: pd.DataFrame, edges: list[tuple[float, float]] | None = None) -> pd.DataFrame:
    """Hong Kong-style annual wind-frequency weights (all hours, all months) for comparison."""
    edges = edges or sector_edges()
    calm = df["calm"].to_numpy(bool) | ~np.isfinite(df["wd"].to_numpy())
    k = sector_index(df["wd"].to_numpy(), edges)
    n = (~calm).sum()
    rows = [{"sector": f"{a:g}-{b:g}", "start": a, "end": b,
             "weight": float(((k == i) & ~calm).sum() / max(n, 1))} for i, (a, b) in enumerate(edges)]
    return pd.DataFrame(rows)


def stress_hours_captured(df: pd.DataFrame, window: DesignWindow, stress_col: str, threshold: float) -> float:
    """Share of the year's total heat-stress exceedance that falls inside ``window``."""
    exc = np.clip(df[stress_col].to_numpy() - threshold, 0, None)
    exc = np.where(np.isfinite(exc), exc, 0.0)
    tot = exc.sum()
    return float(exc[window_mask(df.index, window)].sum() / tot) if tot > 0 else float("nan")
