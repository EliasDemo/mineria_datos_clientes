import pandas as pd

from src.evaluation import build_comparison_table, get_best_model_name


def explain_metric_for_business(metric_name: str, value: float | None) -> str:
    """Traduce una métrica técnica a lenguaje gerencial."""
    if value is None:
        return f"{metric_name}: no disponible para este modelo."

    value_percent = value * 100

    explanations = {
        "Accuracy": (
            f"Accuracy {value_percent:.1f}%: porcentaje total de predicciones correctas."
        ),
        "Precision": (
            f"Precision {value_percent:.1f}%: de los clientes marcados como positivos, "
            "qué proporción realmente pertenece a esa clase."
        ),
        "Recall": (
            f"Recall {value_percent:.1f}%: capacidad del modelo para encontrar los casos positivos reales."
        ),
        "F1": (
            f"F1-Score {value_percent:.1f}%: equilibrio entre precisión y recall."
        ),
        "AUC": (
            f"AUC {value_percent:.1f}%: capacidad del modelo para separar clientes positivos y negativos."
        ),
    }

    return explanations.get(metric_name, f"{metric_name}: {value_percent:.1f}%")


def generate_executive_summary(results: dict) -> dict:
    """Genera resumen ejecutivo a partir de los resultados."""
    if not results:
        raise ValueError("No hay resultados de modelos disponibles.")

    comparison_df = build_comparison_table(results)
    best_model_name = get_best_model_name(results)
    best_result = results[best_model_name]

    auc_value = best_result.get("AUC") or 0
    accuracy_value = best_result.get("Accuracy") or 0
    f1_value = best_result.get("F1") or 0
    precision_value = best_result.get("Precision") or 0
    recall_value = best_result.get("Recall") or 0

    summary_text = (
        f"El mejor modelo fue {best_model_name}, con AUC={auc_value:.1%}, "
        f"Accuracy={accuracy_value:.1%} y F1-Score={f1_value:.1%}. "
        "Esto indica que el sistema puede apoyar la priorización de clientes "
        "según su probabilidad estimada de respuesta."
    )

    return {
        "best_model_name": best_model_name,
        "best_result": best_result,
        "comparison_df": comparison_df,
        "summary_text": summary_text,
        "business_metrics": {
            "Accuracy": explain_metric_for_business("Accuracy", accuracy_value),
            "Precision": explain_metric_for_business("Precision", precision_value),
            "Recall": explain_metric_for_business("Recall", recall_value),
            "F1": explain_metric_for_business("F1", f1_value),
            "AUC": explain_metric_for_business("AUC", auc_value),
        },
    }


def generate_baseline_impact(results: dict, best_model_name: str) -> str:
    """Explica impacto del mejor modelo contra baseline."""
    if "Baseline (Dummy)" not in results:
        return "No se encontró baseline para comparar."

    best_auc = results[best_model_name].get("AUC") or 0
    baseline_auc = results["Baseline (Dummy)"].get("AUC") or 0
    improvement = best_auc - baseline_auc

    return (
        f"El modelo {best_model_name} supera al baseline en {improvement:.1%} puntos de AUC. "
        "Esto sugiere que el modelo avanzado aporta valor frente a una regla simple "
        "basada en la clase mayoritaria."
    )


def generate_model_comparison_analysis(results: dict) -> str:
    """Genera análisis crítico de comparación entre modelos."""
    comparison_df = build_comparison_table(results)

    if comparison_df.empty:
        return "No hay modelos para comparar."

    best = comparison_df.iloc[0]

    return (
        f"El modelo con mejor desempeño fue {best['Modelo']}, con AUC={best['AUC']} "
        f"y F1-Score={best['F1-Score']}. "
        "Para seleccionar el modelo final no solo debe observarse la precisión, "
        "sino también su estabilidad, interpretabilidad y desempeño frente al baseline."
    )


def generate_limitations() -> list[str]:
    """Devuelve limitaciones profesionales del sistema."""
    return [
        "El modelo aprende de datos históricos y puede no capturar cambios recientes.",
        "La calidad del resultado depende de la calidad del dataset cargado.",
        "Variables externas como economía, competencia o estacionalidad no siempre están incluidas.",
        "Antes de usarlo masivamente, conviene validarlo con un piloto controlado.",
        "Debe revisarse periódicamente para evitar degradación del rendimiento.",
    ]


def generate_action_plan(best_model_name: str) -> list[str]:
    """Genera plan de acción gerencial."""
    return [
        f"Usar {best_model_name} para priorizar clientes antes de lanzar campañas.",
        "Segmentar mensajes según perfil de cliente o clúster.",
        "Comparar conversión real contra conversión predicha.",
        "Ejecutar prueba A/B antes de escalar la campaña completa.",
        "Reentrenar el modelo cada 3 a 6 meses con datos recientes.",
    ]


def generate_cluster_business_labels(summary_df: pd.DataFrame) -> pd.DataFrame:
    """Agrega etiquetas gerenciales a perfiles de clúster."""
    df = summary_df.copy()

    numeric_columns = [
        column
        for column in df.columns
        if column not in ["cluster_kmeans", "N_clientes"]
        and pd.api.types.is_numeric_dtype(df[column])
    ]

    if not numeric_columns:
        df["Perfil"] = "Segmento general"
        df["Recomendación"] = "Analizar comportamiento con más variables."
        return df

    score = df[numeric_columns].mean(axis=1)
    rank = score.rank(method="first")
    total = len(rank)

    profiles = []
    recommendations = []

    for value in rank:
        if value >= total * 0.75:
            profiles.append("Premium")
            recommendations.append("Beneficios exclusivos y atención prioritaria.")
        elif value >= total * 0.50:
            profiles.append("Frecuente")
            recommendations.append("Programas de fidelización.")
        elif value >= total * 0.25:
            profiles.append("Económico")
            recommendations.append("Promociones y descuentos directos.")
        else:
            profiles.append("Inactivo")
            recommendations.append("Campañas de reactivación.")

    df["Perfil"] = profiles
    df["Recomendación"] = recommendations

    return df