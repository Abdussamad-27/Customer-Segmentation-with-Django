import base64
import io
from functools import lru_cache
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CSV_PATH = Path(__file__).resolve().parent.parent / "customers.csv"

INCOME_COL = "Annual Income (k$)"
SPEND_COL = "Spending Score (1-100)"


@lru_cache(maxsize=1)
def load_customers() -> pd.DataFrame:
    df = pd.read_csv(CSV_PATH)
    rename_map = {
        "Annual Income": INCOME_COL,
        "Spending Score": SPEND_COL,
    }
    return df.rename(columns=rename_map)


def get_scaled_features(df: pd.DataFrame) -> np.ndarray:
    scaler = StandardScaler()
    return scaler.fit_transform(df[[INCOME_COL, SPEND_COL]])


def _fig_to_base64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def label_clusters(df_with_labels: pd.DataFrame) -> dict[int, str]:
    summary = df_with_labels.groupby("Cluster")[[INCOME_COL, SPEND_COL]].mean()
    inc_med = summary[INCOME_COL].median()
    spd_med = summary[SPEND_COL].median()

    labels = {}
    for cluster_id, row in summary.iterrows():
        inc_tag = "High income" if row[INCOME_COL] >= inc_med else "Low income"
        spd_tag = "high spending" if row[SPEND_COL] >= spd_med else "low spending"
        labels[int(cluster_id)] = f"{inc_tag}, {spd_tag}"
    return labels


def elbow_plot_base64(X_scaled: np.ndarray) -> str:
    inertias = []
    ks = list(range(2, 9))
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)

    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(ks, inertias, marker="o")
    ax.set_title("K-Means Elbow Method")
    ax.set_xlabel("Number of Clusters (k)")
    ax.set_ylabel("Inertia")
    ax.grid(True, linestyle="--", alpha=0.4)
    return _fig_to_base64(fig)


def dendrogram_plot_base64(X_scaled: np.ndarray) -> str:
    Z = linkage(X_scaled, method="ward")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    dendrogram(Z, truncate_mode="lastp", p=24, ax=ax)
    ax.set_title("Hierarchical Clustering Dendrogram (Ward)")
    ax.set_xlabel("Cluster / Sample Groups")
    ax.set_ylabel("Distance")
    return _fig_to_base64(fig)


def scatter_plot_base64(df_clustered: pd.DataFrame, label_map: dict[int, str], title: str) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for cid, grp in df_clustered.groupby("Cluster"):
        ax.scatter(
            grp[INCOME_COL],
            grp[SPEND_COL],
            label=f"C{cid}: {label_map[cid]}",
            alpha=0.8,
            s=45,
        )
    ax.set_title(title)
    ax.set_xlabel(INCOME_COL)
    ax.set_ylabel(SPEND_COL)
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, linestyle="--", alpha=0.35)
    return _fig_to_base64(fig)


def run_clustering(algorithm: str, n_clusters: int) -> dict:
    df = load_customers().copy()
    X_scaled = get_scaled_features(df)

    if algorithm == "hierarchical":
        model = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward")
        clusters = model.fit_predict(X_scaled)
        algo_name = "Hierarchical (Ward)"
    else:
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = model.fit_predict(X_scaled)
        algo_name = "K-Means"
        algorithm = "kmeans"

    df["Cluster"] = clusters
    score = float(silhouette_score(X_scaled, clusters))
    label_map = label_clusters(df)
    df["Segment"] = df["Cluster"].map(label_map)

    stats = (
        df.groupby(["Cluster", "Segment"])[[INCOME_COL, SPEND_COL]]
        .agg(["count", "mean"])
        .round(2)
    )
    cluster_rows = [
        {
            "cluster": cid,
            "label": label_map[cid],
            "count": int(stats.loc[(cid, label_map[cid]), (INCOME_COL, "count")]),
            "avg_income": float(stats.loc[(cid, label_map[cid]), (INCOME_COL, "mean")]),
            "avg_spending": float(stats.loc[(cid, label_map[cid]), (SPEND_COL, "mean")]),
        }
        for cid in sorted(label_map.keys())
    ]

    return {
        "algorithm": algorithm,
        "algo_name": algo_name,
        "n_clusters": n_clusters,
        "silhouette": round(score, 4),
        "scatter_b64": scatter_plot_base64(df, label_map, f"{algo_name} (k={n_clusters})"),
        "cluster_rows": cluster_rows,
        "customers": df.to_dict(orient="records"),
    }


def compare_algorithms(n_clusters: int) -> dict:
    km = run_clustering("kmeans", n_clusters)
    hc = run_clustering("hierarchical", n_clusters)
    df = load_customers()
    X_scaled = get_scaled_features(df)

    if km["silhouette"] > hc["silhouette"]:
        winner = f"K-Means performs better ({km['silhouette']} vs {hc['silhouette']})."
    elif hc["silhouette"] > km["silhouette"]:
        winner = f"Hierarchical (Ward) performs better ({hc['silhouette']} vs {km['silhouette']})."
    else:
        winner = f"Both perform equally ({km['silhouette']})."

    return {
        "n_clusters": n_clusters,
        "kmeans": km,
        "hierarchical": hc,
        "elbow_b64": elbow_plot_base64(X_scaled),
        "dendrogram_b64": dendrogram_plot_base64(X_scaled),
        "winner": winner,
    }