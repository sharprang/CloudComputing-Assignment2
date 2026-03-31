import numpy as np
import pandas as pd
import os


def load_scores(csv_path):
    df = pd.read_csv(csv_path)
    return df


def compute_statistics(df):
    scores = df["pagerank"].values
    stats = {
        "num_nodes": len(scores),
        "sum": scores.sum(),
        "mean": scores.mean(),
        "median": np.median(scores),
        "std": scores.std(),
        "min": scores.min(),
        "max": scores.max(),
        "top1_pct": scores.max() / scores.sum() * 100,
        "top10_pct": np.sort(scores)[-10:].sum() / scores.sum() * 100,
        "top100_pct": np.sort(scores)[-100:].sum() / scores.sum() * 100,
        "gini": _gini_coefficient(scores),
    }
    return stats


def _gini_coefficient(values):
    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * sorted_vals) / (n * np.sum(sorted_vals))) - (n + 1) / n


def load_residuals(csv_path):
    df = pd.read_csv(csv_path)
    return df
