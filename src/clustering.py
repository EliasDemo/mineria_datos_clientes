import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage


def prepare_clustering_data(
    df: pd.DataFrame,
    feature_columns: list[str],
    max_rows: int = 20000,
    random_state: int = 42,
) -> dict:
    """Prepara datos para clustering con escalamiento y submuestreo."""
    df = df.copy()
    df_features = df[feature_columns].copy().astype("float64")
    df_features = df_features.fillna(df_features.median())

    X_raw = df_features.values

    if len(X_raw) > max_rows:
        rng = np.random.default_rng(random_state)
        sample_indices = rng.choice(len(X_raw), max_rows, replace=False)
        X_sample = X_raw[sample_indices]
    else:
        sample_indices = np.arange(len(X_raw))
        X_sample = X_raw

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_sample)

    return {
        "df": df,
        "X_raw": X_raw,
        "X_sample": X_sample,
        "X_scaled": X_scaled,
        "sample_indices": sample_indices,
        "scaler": scaler,
    }


def calculate_silhouette_scores(
    X_scaled,
    min_k: int = 2,
    max_k: int = 8,
    random_state: int = 42,
) -> tuple[pd.DataFrame, int]:
    """Calcula silhouette score para varios valores de k."""
    if len(X_scaled) < 20:
        max_k = min(max_k, max(2, len(X_scaled) - 1))

    k_values = range(min_k, max_k + 1)
    scores = []

    for k in k_values:
        try:
            model = KMeans(
                n_clusters=k,
                random_state=random_state,
                n_init=10,
                max_iter=300,
            )
            labels = model.fit_predict(X_scaled)

            if len(np.unique(labels)) < 2:
                score = -1
            else:
                score = float(
                    silhouette_score(
                        X_scaled,
                        labels,
                        sample_size=min(5000, len(X_scaled)),
                        random_state=random_state,
                    )
                )

            scores.append(score)
        except Exception:
            scores.append(-1)

    result_df = pd.DataFrame(
        {
            "k": list(k_values),
            "Silhouette": scores,
        }
    )

    best_k = int(result_df.loc[result_df["Silhouette"].idxmax(), "k"])

    return result_df, best_k


def run_kmeans_clustering(
    df: pd.DataFrame,
    feature_columns: list[str],
    n_clusters: int,
    max_rows: int = 20000,
    random_state: int = 42,
) -> dict:
    """Ejecuta K-Means y asigna clústeres a todo el DataFrame."""
    prepared = prepare_clustering_data(
        df=df,
        feature_columns=feature_columns,
        max_rows=max_rows,
        random_state=random_state,
    )

    X_scaled = prepared["X_scaled"]
    X_raw = prepared["X_raw"]
    sample_indices = prepared["sample_indices"]
    scaler = prepared["scaler"]

    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
        max_iter=300,
    )

    sample_labels = model.fit_predict(X_scaled)

    df_clustered = df.copy()
    df_clustered["cluster_kmeans"] = -1
    df_clustered.iloc[
        sample_indices,
        df_clustered.columns.get_loc("cluster_kmeans"),
    ] = sample_labels

    if len(X_raw) > len(sample_indices):
        rest_indices = np.setdiff1d(np.arange(len(X_raw)), sample_indices)
        X_rest_scaled = scaler.transform(X_raw[rest_indices].astype("float64"))
        rest_labels = model.predict(X_rest_scaled)

        df_clustered.iloc[
            rest_indices,
            df_clustered.columns.get_loc("cluster_kmeans"),
        ] = rest_labels

    df_clustered["cluster_kmeans"] = df_clustered["cluster_kmeans"].astype(int)

    return {
        "model": model,
        "df_clustered": df_clustered,
        "labels_sample": sample_labels,
        "X_scaled": X_scaled,
        "sample_indices": sample_indices,
        "scaler": scaler,
    }


def create_pca_projection(X_scaled, labels, random_state: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    """Crea proyección PCA de 2 dimensiones para visualizar clústeres."""
    n_components = min(2, X_scaled.shape[1])

    pca = PCA(n_components=n_components, random_state=random_state)
    X_pca = pca.fit_transform(X_scaled)

    pca_df = pd.DataFrame()

    pca_df["PC1"] = X_pca[:, 0]

    if n_components >= 2:
        pca_df["PC2"] = X_pca[:, 1]
    else:
        pca_df["PC2"] = 0

    pca_df["Clúster"] = labels.astype(str)

    return pca_df, pca.explained_variance_ratio_


def create_hierarchical_linkage(
    X_scaled,
    max_rows: int = 500,
    random_state: int = 42,
):
    """Crea matriz de linkage para dendrograma."""
    if len(X_scaled) > max_rows:
        rng = np.random.default_rng(random_state)
        indices = rng.choice(len(X_scaled), max_rows, replace=False)
        X_linkage = X_scaled[indices]
    else:
        indices = np.arange(len(X_scaled))
        X_linkage = X_scaled

    linkage_matrix = linkage(X_linkage, method="ward")

    return linkage_matrix, indices


def run_hierarchical_clustering(X_scaled, n_clusters: int) -> np.ndarray:
    """Ejecuta clustering jerárquico con linkage Ward."""
    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward",
    )

    return model.fit_predict(X_scaled)


def build_cluster_profiles(
    df_clustered: pd.DataFrame,
    feature_columns: list[str],
    target_column: str | None = None,
    max_profile_columns: int = 10,
) -> pd.DataFrame:
    """Construye resumen de perfiles por clúster."""
    if "cluster_kmeans" not in df_clustered.columns:
        raise ValueError("El DataFrame no contiene la columna cluster_kmeans.")

    selected_features = feature_columns[:max_profile_columns]

    summary = (
        df_clustered
        .groupby("cluster_kmeans")[selected_features]
        .mean()
        .round(2)
    )

    summary["N_clientes"] = df_clustered.groupby("cluster_kmeans").size()

    if target_column and target_column in df_clustered.columns:
        target_numeric = pd.to_numeric(df_clustered[target_column], errors="coerce")

        if target_numeric.notna().sum() > 0:
            summary["Tasa_resp(%)"] = (
                df_clustered
                .groupby("cluster_kmeans")
                .apply(lambda group: pd.to_numeric(group[target_column], errors="coerce").mean() * 100)
                .round(1)
            )

    return summary.reset_index()