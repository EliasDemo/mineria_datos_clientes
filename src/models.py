import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from src.evaluation import calculate_metrics

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False


def get_model_catalog(
    max_depth: int = 5,
    n_estimators: int = 100,
    class_weight=None,
    is_binary: bool = True,
    random_state: int = 42,
) -> dict:
    """Construye el catálogo de modelos supervisados."""
    models = {
        "🌲 Árbol de Decisión": DecisionTreeClassifier(
            max_depth=max_depth,
            random_state=random_state,
            class_weight=class_weight,
        ),
        "🌲🌲 Random Forest": RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            class_weight=class_weight,
            n_jobs=-1,
        ),
        "⚡ Gradient Boosting": GradientBoostingClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
        ),
        "📉 Reg. Logística": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
            class_weight=class_weight,
            solver="saga",
        ),
    }

    if XGBOOST_AVAILABLE:
        models["🚀 XGBoost"] = XGBClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            verbosity=0,
            eval_metric="logloss" if is_binary else "mlogloss",
        )

    return models


def get_model_interpretations() -> dict:
    """Explicaciones breves para cada modelo."""
    return {
        "🌲 Árbol de Decisión": "Modelo interpretable basado en reglas de decisión.",
        "🌲🌲 Random Forest": "Conjunto de árboles; reduce sobreajuste y mejora estabilidad.",
        "⚡ Gradient Boosting": "Modelo secuencial que corrige errores de modelos anteriores.",
        "📉 Reg. Logística": "Modelo lineal rápido, simple e interpretable.",
        "🚀 XGBoost": "Algoritmo boosting optimizado, potente para patrones complejos.",
    }


def train_single_model(
    model,
    X_train,
    X_test,
    y_train,
    y_test,
    is_binary: bool,
    n_classes: int,
) -> dict:
    """Entrena y evalúa un modelo individual."""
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

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "AUC": auc,
        "model": model,
        "y_pred": y_pred,
        "y_prob": y_prob,
    }


def calculate_cross_validation_score(
    model,
    X,
    y,
    is_binary: bool,
    cv_folds: int = 5,
    random_state: int = 42,
) -> tuple[float | None, float | None]:
    """Calcula validación cruzada con AUC; si falla, usa accuracy."""
    splitter = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state,
    )

    scoring = "roc_auc" if is_binary else "roc_auc_ovr_weighted"

    try:
        scores = cross_val_score(
            model,
            X,
            y,
            cv=splitter,
            scoring=scoring,
            n_jobs=-1,
        )
        return float(scores.mean()), float(scores.std())
    except Exception:
        try:
            scores = cross_val_score(
                model,
                X,
                y,
                cv=splitter,
                scoring="accuracy",
                n_jobs=-1,
            )
            return float(scores.mean()), float(scores.std())
        except Exception:
            return None, None


def train_all_models(
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
    is_binary: bool,
    n_classes: int,
    max_depth: int = 5,
    n_estimators: int = 100,
    class_weight_option: str = "balanced",
    use_cross_validation: bool = True,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict:
    """Entrena todos los modelos y devuelve resultados comparables."""
    class_weight = "balanced" if class_weight_option == "balanced" else None

    models = get_model_catalog(
        max_depth=max_depth,
        n_estimators=n_estimators,
        class_weight=class_weight,
        is_binary=is_binary,
        random_state=random_state,
    )

    interpretations = get_model_interpretations()

    X_cv = np.vstack([X_train, X_val])
    y_cv = np.concatenate([y_train, y_val])

    results = {}

    for model_name, model in models.items():
        result = train_single_model(
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            is_binary=is_binary,
            n_classes=n_classes,
        )

        cv_mean, cv_std = None, None

        if use_cross_validation:
            cv_mean, cv_std = calculate_cross_validation_score(
                model=model,
                X=X_cv,
                y=y_cv,
                is_binary=is_binary,
                cv_folds=cv_folds,
                random_state=random_state,
            )

        result["CV_mean"] = cv_mean
        result["CV_std"] = cv_std
        result["Interpretación"] = interpretations.get(model_name, "")

        results[model_name] = result

    return results


def get_random_forest_importance(model, feature_names: list[str]):
    """Extrae importancia de variables si el modelo la soporta."""
    if not hasattr(model, "feature_importances_"):
        return None

    return model.feature_importances_, feature_names