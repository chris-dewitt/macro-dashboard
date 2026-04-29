import os
import logging

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)

MODEL_DIR = "models"
_REGIME_LABELS = {0: "expansion", 1: "neutral", 2: "contraction"}


def build_features(macro_df: pd.DataFrame) -> pd.DataFrame:
    df = pd.DataFrame(index=macro_df.index)
    df["UNRATE"] = macro_df["UNRATE"]
    df["CPI_YOY"] = macro_df["CPIAUCSL"].pct_change(12) * 100
    df["GDP_QOQ"] = macro_df["GDP"].pct_change(3) * 100
    df["T10Y2Y"] = macro_df["T10Y2Y"]
    df["VIXCLS"] = macro_df["VIXCLS"]
    return df.dropna()


def _assign_semantic_labels(kmeans: KMeans, scaler: StandardScaler) -> dict[int, int]:
    centroids_scaled = kmeans.cluster_centers_
    centroids = scaler.inverse_transform(centroids_scaled)
    unrate_col = 0  # first feature is UNRATE
    order = np.argsort(centroids[:, unrate_col])
    # order[i] = cluster id with i-th lowest UNRATE
    # lowest UNRATE → expansion (0), highest → contraction (2), middle → neutral (1)
    return {int(order[i]): i for i in range(len(order))}


def fit_regime_model(
    macro_df: pd.DataFrame,
    method: str = "kmeans",
    n_clusters: int = 3,
    model_dir: str = MODEL_DIR,
) -> pd.Series:
    os.makedirs(model_dir, exist_ok=True)
    features = build_features(macro_df)

    scaler = StandardScaler()
    X = scaler.fit_transform(features.values)

    if method == "hdbscan":
        import hdbscan
        clusterer = hdbscan.HDBSCAN(min_cluster_size=6, prediction_data=True)
        raw_labels = clusterer.fit_predict(X)
        model = clusterer
    else:
        model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        raw_labels = model.fit_predict(X)
        label_map = _assign_semantic_labels(model, scaler)
        raw_labels = np.array([label_map[l] for l in raw_labels])

    joblib.dump(model, os.path.join(model_dir, "regime_model.joblib"))
    joblib.dump(scaler, os.path.join(model_dir, "scaler.joblib"))
    logger.info("Regime model fitted and saved (%d samples)", len(features))

    return pd.Series(raw_labels, index=features.index, name="regime", dtype=int)


def load_regime_model(model_dir: str = MODEL_DIR) -> tuple:
    model = joblib.load(os.path.join(model_dir, "regime_model.joblib"))
    scaler = joblib.load(os.path.join(model_dir, "scaler.joblib"))
    return model, scaler


def predict_regimes(
    macro_df: pd.DataFrame,
    model_dir: str = MODEL_DIR,
) -> pd.Series:
    model_path = os.path.join(model_dir, "regime_model.joblib")
    if not os.path.exists(model_path):
        return fit_regime_model(macro_df, model_dir=model_dir)

    model, scaler = load_regime_model(model_dir)
    features = build_features(macro_df)
    X = scaler.transform(features.values)
    raw_labels = model.predict(X)

    if isinstance(model, KMeans):
        label_map = _assign_semantic_labels(model, scaler)
        raw_labels = np.array([label_map[l] for l in raw_labels])

    return pd.Series(raw_labels, index=features.index, name="regime", dtype=int)
