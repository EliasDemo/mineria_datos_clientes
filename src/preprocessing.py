import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder


def identify_feature_columns(
    df: pd.DataFrame,
    target_column: str,
    max_null_percent: float = 0.95,
) -> tuple[list[str], list[str]]:
    """
    Identifica columnas numéricas y categóricas válidas.
    Excluye variable objetivo, columnas constantes y columnas con demasiados nulos.
    """
    candidate_columns = [column for column in df.columns if column != target_column]

    valid_columns = []

    for column in candidate_columns:
        if df[column].nunique(dropna=True) < 2:
            continue

        null_ratio = df[column].isnull().sum() / max(len(df), 1)

        if null_ratio > max_null_percent:
            continue

        valid_columns.append(column)

    numeric_columns = [
        column
        for column in valid_columns
        if pd.api.types.is_numeric_dtype(df[column])
    ]

    categorical_columns = [
        column
        for column in valid_columns
        if column not in numeric_columns
    ]

    return numeric_columns, categorical_columns


def to_float64(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Convierte columnas a float64 de forma robusta."""
    df = df.copy()

    for column in columns:
        if column not in df.columns:
            continue

        try:
            serie = df[column]

            if serie.dtype == object:
                serie = serie.astype(str).str.replace(",", ".", regex=False)

            serie = pd.to_numeric(serie, errors="coerce")
            serie = serie.replace([np.inf, -np.inf], np.nan)

            df[column] = serie.astype("float64")
        except Exception:
            continue

    return df


def impute_numeric_columns(df: pd.DataFrame, numeric_columns: list[str]) -> pd.DataFrame:
    """Imputa nulos numéricos usando la mediana."""
    df = df.copy()

    for column in numeric_columns:
        if column not in df.columns:
            continue

        if df[column].isnull().any():
            median_value = df[column].median()
            df[column] = df[column].fillna(
                median_value if pd.notna(median_value) else 0.0
            )

    return df


def impute_categorical_columns(
    df: pd.DataFrame,
    categorical_columns: list[str],
) -> pd.DataFrame:
    """Imputa nulos categóricos usando la moda."""
    df = df.copy()

    for column in categorical_columns:
        if column not in df.columns:
            continue

        if df[column].isnull().any():
            mode_value = df[column].mode()
            fill_value = mode_value.iloc[0] if len(mode_value) > 0 else "desconocido"
            df[column] = df[column].fillna(fill_value)

    return df


def encode_categorical_columns(
    df: pd.DataFrame,
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, LabelEncoder]]:
    """Codifica columnas categóricas con LabelEncoder."""
    df = df.copy()
    encoders = {}

    for column in categorical_columns:
        if column not in df.columns:
            continue

        encoder = LabelEncoder()
        df[column] = encoder.fit_transform(df[column].astype(str))
        df[column] = df[column].astype("float64")
        encoders[column] = encoder

    return df, encoders


def preprocess_dataframe(
    df: pd.DataFrame,
    target_column: str,
    max_null_percent: float = 0.95,
) -> tuple[pd.DataFrame, list[str], list[str], list[str], dict[str, LabelEncoder]]:
    """
    Ejecuta el preprocesamiento completo.

    Retorna:
    - DataFrame procesado
    - columnas finales predictoras
    - columnas numéricas
    - columnas categóricas originales
    - encoders categóricos
    """
    df = df.copy()
    df = df.dropna(subset=[target_column])

    numeric_columns, categorical_columns = identify_feature_columns(
        df=df,
        target_column=target_column,
        max_null_percent=max_null_percent,
    )

    if len(numeric_columns) + len(categorical_columns) == 0:
        raise ValueError("No se encontraron variables predictoras válidas.")

    df = to_float64(df, numeric_columns)
    df = impute_numeric_columns(df, numeric_columns)
    df = impute_categorical_columns(df, categorical_columns)
    df, encoders = encode_categorical_columns(df, categorical_columns)

    feature_columns = [
        column
        for column in numeric_columns + categorical_columns
        if column in df.columns
    ]

    return df, feature_columns, numeric_columns, categorical_columns, encoders