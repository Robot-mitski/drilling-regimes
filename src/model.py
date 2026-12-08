"""Кластеризация и независимое внутри каждого блока сглаживание."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

def distances(features, columns, weights):
    x = features[columns]
    bounds = x.quantile([0.01, 0.99])
    trimmed = x.clip(bounds.loc[0.01], bounds.loc[0.99], axis=1)
    scaler = StandardScaler().fit(trimmed, sample_weight=weights)
    scaled = scaler.transform(trimmed)
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=9, n_init=5, random_state=42, algorithm="lloyd")
        model.fit(scaled, sample_weight=weights)
        d = model.transform(scaled)
    # Номера кластеров удобнее читать по возрастанию медиан потока и HL.
    order = features.groupby(d.argmin(axis=1))[["InletFlow", "HL"]].median()
    order = order.sort_values(["InletFlow", "HL"], kind="stable").index
    if len(order) != 9:
        raise ValueError("На входных данных не удалось выделить девять кластеров.")
    return pd.DataFrame(d[:, order] ** 2, index=x.index, columns=range(1, 10))

def assign(costs, blocks, weights, window):
    parts = []
    for _, part in costs.groupby(blocks):
        if window:
            part = part.mul(weights.loc[part.index], axis=0).rolling(
                f"{window}s", center=True, closed="both", min_periods=1).sum()
        parts.append(part.idxmin(axis=1))
    return pd.concat(parts).rename("class")

def diagnostics(labels, blocks):
    changes = singles = 0
    for _, part in labels.groupby(blocks):
        a = part.to_numpy()
        edges = np.flatnonzero(np.r_[True, a[1:] != a[:-1], True])
        changes += len(edges) - 2
        singles += int((np.diff(edges) == 1).sum())
    return {"changes": changes, "single_timestamp_segments": singles,
            "classes": labels.nunique()}
