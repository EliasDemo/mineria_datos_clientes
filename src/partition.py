import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.evaluation import calculate_metrics

try:
    from imblearn.over_sampling import SMOTE

    SMOTE_AVAILABLE = True
except Exception:
    SMOTE_AVAILABLE = False


def create_train_validation_test_split(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
    test_size_total: float = 0.30,
    validation_size_from_temp: float = 0.50,
    random_state: int = 42,
    use_smote: bool = False,
    is_binary: bool = True,
) -> dict:
    """
    Crea partición 70/15/15, codifica target y escala variables sin data leakage.
    """
    if not feature_columns:
        raise ValueError("No hay columnas predictoras disponibles.")

    df = df.copy()

    X = df[feature_columns].copy().astype("float64")
    y_raw = df[target_column].copy()

    label_encoder = LabelEncoder()
    y = pd.Series(
        label_encoder.fit_transform(y_raw.astype(str)),
        index=y_raw.index,
        dtype="int64",
    )

    min_class_count = y.value_counts().min()

    if min_class_count < 3:
        raise ValueError(
            f"La clase con menos registros tiene solo {min_class_count}. "
            "Se necesitan al menos 3 registros por clase."
        )

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=test_size_total,
        random_state=random_state,
        stratify=y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=validation_size_from_temp,
        random_state=random_state,
        stratify=y_temp,
    )

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    smote_applied = False

    if use_smote and SMOTE_AVAILABLE and is_binary:
        min_train_class = pd.Series(y_train).value_counts().min()

        if min_train_class >= 6:
            smote = SMOTE(
                random_state=random_state,
                k_neighbors=min(5, min_train_class - 1),
            )
            X_train_scaled, y_train = smote.fit_resample(X_train_scaled, y_train)
            smote_applied = True

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "y_train": np.array(y_train),
        "y_val": np.array(y_val),
        "y_test": np.array(y_test),
        "scaler": scaler,
        "label_encoder": label_encoder,
        "class_names": [str(value) for value in label_encoder.classes_],
        "feature_names": feature_columns,
        "smote_applied": smote_applied,
        "split_sizes": {
            "total": len(X),
            "train": len(X_train_scaled),
            "validation": len(X_val_scaled),
            "test": len(X_test_scaled),
        },
    }


def train_baseline_models(
    X_train,
    X_test,
    y_train,
    y_test,
    is_binary: bool,
    n_classes: int,
    random_state: int = 42,
) -> dict:
    """Entrena modelos baseline para comparar contra modelos avanzados."""
    baseline_models = {
        "Baseline (Dummy)": DummyClassifier(
            strategy="most_frequent",
            random_state=random_state,
        ),
        "Baseline (Log.Reg)": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
            class_weight="balanced",
            solver="saga",
        ),
    }

    results = {}

    for model_name, model in baseline_models.items():
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        try:
            y_prob = model.predict_proba(X_test)
        except Exception:
            y_prob = None

        accuracy, precision, recall, f1, auc = calculate_metrics(
            y_true=y_test,
            y_pred=y_pred,
            y_prob=y_prob,
            is_binary=is_binary,
            n_classes=n_classes,
        )

        results[model_name] = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "AUC": auc,
            "CV_mean": None,
            "CV_std": None,
            "Interpretación": "Modelo mínimo de referencia.",
            "model": model,
            "y_pred": y_pred,
            "y_prob": y_prob,
        }

    return results