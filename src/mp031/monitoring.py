import numpy as np
import pandas as pd


def calculate_psi(reference, current, bins=10):
    reference = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    current = pd.to_numeric(current, errors="coerce").dropna().to_numpy()
    if bins < 2:
        raise ValueError("bins must be at least 2")
    if reference.size == 0 or current.size == 0:
        raise ValueError("PSI requires non-empty reference and current data")

    edges = np.unique(
        np.percentile(reference, np.linspace(0, 100, bins + 1))
    )
    if edges.size < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts = np.histogram(reference, bins=edges)[0]
    cur_counts = np.histogram(current, bins=edges)[0]
    ref_pct = np.clip(ref_counts / reference.size, 0.0001, None)
    cur_pct = np.clip(cur_counts / current.size, 0.0001, None)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def calculate_all_psi(reference_data, current_data, bins=10):
    numeric_columns = reference_data.select_dtypes(
        include="number"
    ).columns.intersection(
        current_data.select_dtypes(include="number").columns
    )
    return {
        column: calculate_psi(
            reference_data[column], current_data[column], bins=bins
        )
        for column in numeric_columns
    }