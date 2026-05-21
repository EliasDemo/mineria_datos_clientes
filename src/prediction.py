import numpy as np
import pandas as pd


def get_default_prediction_values(
    df_reference: pd.DataFrame,
    feature_names: list[str],
) -> dict:
    """Obtiene valores medianos por defecto para predicción individual."""
    values = {}

    for feature in feature_names:
        if df_reference is not None and feature in df_reference.columns:
            serie = pd.to_numeric(df_reference[feature], errors="coerce").dropna()
            values[feature] = float(serie.median()) if len(serie) > 0 else 0.0
        else:
            values[feature] = 0.0

    return values


def build_prediction_array(values: dict, feature_names: list[str]):
    """Construye array ordenado para predicción."""
    return np.array(
        [[float(values.get(feature, 0.0)) for feature in feature_names]],
        dtype="float64",
    )


def predict_single_customer(
    model,
    scaler,
    values: dict,
    feature_names: list[str],
    label_encoder=None,
) -> dict:
    """Predice la clase y probabilidades de un cliente individual."""
    X_new = build_prediction_array(values, feature_names)
    X_new_scaled = scaler.transform(X_new)

    y_pred = model.predict(X_new_scaled)[0]

    try:
        y_prob = model.predict_proba(X_new_scaled)[0]
    except Exception:
        y_prob = None

    if label_encoder is not None:
        predicted_class = label_encoder.inverse_transform([int(y_pred)])[0]
    else:
        predicted_class = str(y_pred)

    return {
        "predicted_class": predicted_class,
        "prediction_encoded": int(y_pred),
        "probabilities": y_prob,
        "input_values": values,
    }


def interpret_binary_prediction(probability_positive: float) -> dict:
    """Interpreta una predicción binaria en lenguaje gerencial."""
    if probability_positive >= 0.70:
        priority = "Alta"
        recommendation = "Contactar con oferta prioritaria o premium."
    elif probability_positive >= 0.40:
        priority = "Media"
        recommendation = "Incluir en campaña estándar."
    else:
        priority = "Baja"
        recommendation = "Contactar solo si el costo de campaña es bajo."

    response = "Sí responderá" if probability_positive > 0.50 else "No responderá"

    confidence = (
        "Alta"
        if abs(probability_positive - 0.50) > 0.30
        else "Media"
        if abs(probability_positive - 0.50) > 0.15
        else "Baja"
    )

    return {
        "response": response,
        "probability_positive": probability_positive,
        "priority": priority,
        "confidence": confidence,
        "recommendation": recommendation,
    }


def build_multiclass_probability_table(
    probabilities,
    class_names: list[str],
) -> pd.DataFrame:
    """Construye tabla de probabilidades para problema multiclase."""
    if probabilities is None:
        return pd.DataFrame()

    probability_df = pd.DataFrame(
        {
            "Clase": class_names,
            "Probabilidad": [round(float(prob), 4) for prob in probabilities],
        }
    )

    return probability_df.sort_values(
        "Probabilidad",
        ascending=False,
    ).reset_index(drop=True)