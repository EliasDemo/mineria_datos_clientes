import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
)


def get_average_strategy(is_binary: bool) -> str:
    """Define estrategia de promedio para métricas."""
    return "binary" if is_binary else "weighted"


def calculate_metrics(
    y_true,
    y_pred,
    y_prob,
    is_binary: bool,
    n_classes: int,
) -> tuple[float, float, float, float, float | None]:
    """Calcula Accuracy, Precision, Recall, F1 y AUC."""
    average = get_average_strategy(is_binary)

    accuracy = float(accuracy_score(y_true, y_pred))

    precision = float(
        precision_score(
            y_true,
            y_pred,
            average=average,
            zero_division=0,
        )
    )

    recall = float(
        recall_score(
            y_true,
            y_pred,
            average=average,
            zero_division=0,
        )
    )

    f1 = float(
        f1_score(
            y_true,
            y_pred,
            average=average,
            zero_division=0,
        )
    )

    auc = None

    if y_prob is not None:
        try:
            classes_in_test = np.unique(y_true)

            if len(classes_in_test) < 2:
                auc = None
            elif is_binary:
                auc = float(roc_auc_score(y_true, y_prob[:, 1]))
            else:
                auc = float(
                    roc_auc_score(
                        y_true,
                        y_prob,
                        multi_class="ovr",
                        average="weighted",
                        labels=list(range(n_classes)),
                    )
                )
        except ValueError:
            auc = None
        except IndexError:
            auc = None

    return accuracy, precision, recall, f1, auc


def build_comparison_table(results: dict) -> pd.DataFrame:
    """Construye tabla comparativa de modelos."""
    rows = []

    for model_name, result in results.items():
        rows.append(
            {
                "Modelo": model_name,
                "Accuracy": round(result.get("Accuracy", 0), 4),
                "Precision": round(result.get("Precision", 0), 4),
                "Recall": round(result.get("Recall", 0), 4),
                "F1-Score": round(result.get("F1", 0), 4),
                "AUC": round(result.get("AUC") or 0, 4),
                "CV AUC": (
                    f"{result['CV_mean']:.4f} ± {result['CV_std']:.4f}"
                    if result.get("CV_mean") is not None
                    else "—"
                ),
                "Interpretación": result.get("Interpretación", ""),
            }
        )

    comparison_df = pd.DataFrame(rows)

    if not comparison_df.empty:
        comparison_df = comparison_df.sort_values(
            "AUC",
            ascending=False,
        ).reset_index(drop=True)

    return comparison_df


def get_best_model_name(results: dict) -> str | None:
    """Devuelve el nombre del mejor modelo según AUC."""
    if not results:
        return None

    return max(results, key=lambda name: results[name].get("AUC") or 0)


def get_confusion_matrix_data(y_true, y_pred):
    """Calcula matriz de confusión."""
    return confusion_matrix(y_true, y_pred)


def safe_division(numerator: float, denominator: float) -> float:
    """Evita división entre cero."""
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def get_binary_confusion_matrix_metrics(confusion_matrix_values) -> dict:
    """
    Calcula métricas completas desde matriz de confusión binaria.

    Estructura esperada sklearn:
        [[VN, FP],
         [FN, VP]]
    """
    if confusion_matrix_values.shape != (2, 2):
        raise ValueError("Las métricas VP/VN/FP/FN solo aplican a clasificación binaria.")

    vn, fp, fn, vp = confusion_matrix_values.ravel()

    precision = safe_division(vp, vp + fp)
    accuracy = safe_division(vp + vn, vp + fp + fn + vn)
    specificity = safe_division(vn, vn + fp)
    sensitivity = safe_division(vp, vp + fn)
    false_negative_rate = safe_division(fn, fn + vp)
    positive_predictive_value = safe_division(vp, fp + vp)
    negative_predictive_value = safe_division(vn, vn + fn)

    return {
        "VP": int(vp),
        "VN": int(vn),
        "FP": int(fp),
        "FN": int(fn),
        "Error tipo I": int(fp),
        "Error tipo II": int(fn),
        "Precisión": precision,
        "Exactitud": accuracy,
        "Especificidad": specificity,
        "Sensibilidad": sensitivity,
        "Tasa falsos negativos": false_negative_rate,
        "Valor predictivo positivo": positive_predictive_value,
        "Valor predictivo negativo": negative_predictive_value,
        "Formula precisión": "VP / (VP + FP)",
        "Formula exactitud": "(VP + VN) / (VP + FP + FN + VN)",
        "Formula especificidad": "VN / (VN + FP)",
        "Formula sensibilidad": "VP / (VP + FN)",
        "Formula tasa falsos negativos": "FN / (FN + VP)",
        "Formula valor predictivo positivo": "VP / (FP + VP)",
        "Formula valor predictivo negativo": "VN / (VN + FN)",
    }


def build_binary_confusion_metrics_table(confusion_matrix_values) -> pd.DataFrame:
    """Construye tabla formal de métricas de matriz de confusión binaria."""
    metrics = get_binary_confusion_matrix_metrics(confusion_matrix_values)

    rows = [
        {
            "Métrica": "Precisión",
            "Fórmula": metrics["Formula precisión"],
            "Valor": metrics["Precisión"],
            "Interpretación": "Proporción de predicciones positivas que realmente fueron positivas.",
        },
        {
            "Métrica": "Exactitud",
            "Fórmula": metrics["Formula exactitud"],
            "Valor": metrics["Exactitud"],
            "Interpretación": "Proporción total de predicciones correctas.",
        },
        {
            "Métrica": "Especificidad",
            "Fórmula": metrics["Formula especificidad"],
            "Valor": metrics["Especificidad"],
            "Interpretación": "Capacidad del modelo para identificar correctamente los negativos reales.",
        },
        {
            "Métrica": "Sensibilidad / Recall",
            "Fórmula": metrics["Formula sensibilidad"],
            "Valor": metrics["Sensibilidad"],
            "Interpretación": "Capacidad del modelo para identificar correctamente los positivos reales.",
        },
        {
            "Métrica": "Tasa falsos negativos",
            "Fórmula": metrics["Formula tasa falsos negativos"],
            "Valor": metrics["Tasa falsos negativos"],
            "Interpretación": "Proporción de positivos reales que el modelo clasificó erróneamente como negativos.",
        },
        {
            "Métrica": "Valor predictivo positivo",
            "Fórmula": metrics["Formula valor predictivo positivo"],
            "Valor": metrics["Valor predictivo positivo"],
            "Interpretación": "Equivale a la precisión: confiabilidad de una predicción positiva.",
        },
        {
            "Métrica": "Valor predictivo negativo",
            "Fórmula": metrics["Formula valor predictivo negativo"],
            "Valor": metrics["Valor predictivo negativo"],
            "Interpretación": "Confiabilidad de una predicción negativa.",
        },
    ]

    df = pd.DataFrame(rows)
    df["Valor"] = df["Valor"].apply(lambda value: f"{value:.2%}")

    return df


def get_confusion_matrix_academic_interpretation(confusion_matrix_values) -> str:
    """Genera interpretación académica de VP, VN, FP y FN."""
    metrics = get_binary_confusion_matrix_metrics(confusion_matrix_values)

    return (
        f"El modelo obtuvo {metrics['VP']} Verdaderos Positivos (VP), "
        f"lo que significa que identificó correctamente casos positivos. "
        f"También obtuvo {metrics['VN']} Verdaderos Negativos (VN), "
        f"es decir, casos negativos correctamente clasificados. "
        f"Además, cometió {metrics['FP']} Falsos Positivos (FP), "
        f"también conocidos como Error tipo I, donde clasificó como positivo "
        f"un caso que realmente era negativo. Finalmente, cometió {metrics['FN']} "
        f"Falsos Negativos (FN), también conocidos como Error tipo II, donde "
        f"clasificó como negativo un caso que realmente era positivo."
    )


def get_classification_report_text(
    y_true,
    y_pred,
    class_names: list[str],
) -> str:
    """Genera reporte de clasificación en texto."""
    return classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )


def get_binary_roc_curve(y_true, y_prob):
    """Calcula curva ROC binaria."""
    if y_prob is None:
        raise ValueError("El modelo no tiene probabilidades.")

    return roc_curve(y_true, y_prob[:, 1])


def get_multiclass_roc_data(y_true, y_prob, n_classes: int, class_names: list[str]) -> list[dict]:
    """Calcula datos ROC para multiclase One-vs-Rest."""
    from sklearn.preprocessing import label_binarize

    if y_prob is None:
        raise ValueError("El modelo no tiene probabilidades.")

    y_binary = label_binarize(y_true, classes=list(range(n_classes)))
    roc_data = []

    for class_index in range(n_classes):
        try:
            fpr, tpr, _ = roc_curve(y_binary[:, class_index], y_prob[:, class_index])
            auc_value = float(roc_auc_score(y_binary[:, class_index], y_prob[:, class_index]))

            roc_data.append(
                {
                    "class_name": class_names[class_index],
                    "fpr": fpr,
                    "tpr": tpr,
                    "auc": auc_value,
                }
            )
        except ValueError:
            continue
        except IndexError:
            continue

    return roc_data