"""User-side features: weighted interaction matrix, seen items, popularity."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .vectors import ItemSpace


def interaction_matrix(events: pd.DataFrame, user_index: dict, space: ItemSpace, cfg: dict,
                       now: pd.Timestamp, decay: bool = True) -> sp.csr_matrix:
    """users x items, value = sum over events of weight(event_type) * 0.5^(age/half_life)."""
    e = events[events.user_id.isin(user_index.keys()) & events.product_id.isin(space.index.keys())]
    w = e.event_type.map(cfg["event_weights"]).fillna(1.0).to_numpy(float)
    if decay:
        age = (now - e.event_ts).dt.total_seconds().to_numpy() / 86400.0
        w = w * np.power(0.5, age / cfg["u2i"]["half_life_days"])
    rows = e.user_id.map(user_index).to_numpy()
    cols = e.product_id.map(space.index).to_numpy()
    return sp.csr_matrix((w, (rows, cols)), shape=(len(user_index), len(space.ids)))


def seen_matrix(events: pd.DataFrame, user_index: dict, space: ItemSpace) -> sp.csr_matrix:
    e = events[events.user_id.isin(user_index.keys()) & events.product_id.isin(space.index.keys())]
    m = sp.csr_matrix((np.ones(len(e)), (e.user_id.map(user_index), e.product_id.map(space.index))),
                      shape=(len(user_index), len(space.ids)))
    m.data[:] = 1.0
    return m


def popularity(events: pd.DataFrame, space: ItemSpace, cfg: dict, now: pd.Timestamp,
               days: int | None = None) -> np.ndarray:
    """log-scaled weighted event count in the last `days` days, in [0, 1]."""
    days = days or cfg["u2i"]["pop_days"]
    e = events[(events.event_ts >= now - pd.Timedelta(days=days)) & events.product_id.isin(space.index.keys())]
    w = e.event_type.map(cfg["event_weights"]).fillna(1.0)
    cnt = np.bincount(e.product_id.map(space.index), weights=w, minlength=len(space.ids))
    p = np.log1p(cnt)
    return (p / p.max()).astype(np.float32) if p.max() > 0 else p.astype(np.float32)


def impute_new_items_pop(pop: np.ndarray, has_history: np.ndarray, category: np.ndarray,
                         factor: float) -> np.ndarray:
    """Items without history get factor * mean popularity of their L2 category."""
    out = pop.copy()
    hist = pd.Series(pop[has_history]).groupby(category[has_history]).mean()
    global_mean = float(pop[has_history].mean()) if has_history.any() else 0.0
    fill = pd.Series(category).map(hist).fillna(global_mean).to_numpy()
    out[~has_history] = factor * fill[~has_history]
    return out.astype(np.float32)
