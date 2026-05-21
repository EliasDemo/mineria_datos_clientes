import io
import pandas as pd


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia nombres de columnas para evitar errores en el pipeline."""
    df = df.copy()

    df.columns = [
        str(column)
        .strip()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("(", "")
        .replace(")", "")
        for column in df.columns
    ]

    return df


def convert_numeric_like_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convierte columnas tipo texto a numéricas cuando sea posible."""
    df = df.copy()

    for column in df.select_dtypes(include="object").columns:
        try:
            converted = pd.to_numeric(
                df[column].astype(str).str.replace(",", ".", regex=False),
                errors="coerce",
            )

            valid_ratio = converted.notna().sum() / max(len(df), 1)

            if valid_ratio > 0.80:
                df[column] = converted
        except (ValueError, TypeError):
            continue

    return df


def prepare_student_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepara automáticamente el dataset student-mat.

    Si existe la columna G3:
    - Crea aprobado = Si si G3 >= 10, No si G3 < 10.
    - Elimina G3 para evitar data leakage.
    """
    df = df.copy()

    if "G3" in df.columns:
        df["aprobado"] = (pd.to_numeric(df["G3"], errors="coerce") >= 10).map(
            {
                True: "Si",
                False: "No",
            }
        )

        df = df.drop(columns=["G3"])

    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpieza inicial del DataFrame:
    - Limpia nombres de columnas.
    - Elimina columnas completamente vacías.
    - Convierte columnas numéricas guardadas como texto.
    - Si detecta student-mat, crea aprobado y elimina G3.
    """
    df = df.copy()

    df = clean_column_names(df)
    df = df.dropna(axis=1, how="all")
    df = convert_numeric_like_columns(df)
    df = prepare_student_dataset(df)

    return df


def read_csv_file(uploaded_file) -> pd.DataFrame:
    """
    Lee un archivo CSV probado con varios encodings comunes.
    Detecta automáticamente separadores como coma, punto y coma o tabulación.
    Compatible con st.file_uploader.
    """
    raw_data = uploaded_file.read()

    encodings = ["utf-8", "latin-1", "cp1252", "iso-8859-1"]

    for encoding in encodings:
        try:
            df = pd.read_csv(
                io.BytesIO(raw_data),
                encoding=encoding,
                sep=None,
                engine="python",
            )

            return clean_dataframe(df)

        except (UnicodeDecodeError, pd.errors.ParserError, ValueError):
            continue

    raise ValueError("No se pudo leer el archivo CSV con los encodings disponibles.")


def detect_target_candidates(df: pd.DataFrame) -> list[str]:
    """Detecta columnas candidatas a variable objetivo."""
    keywords = [
        "aprobado",
        "target",
        "label",
        "class",
        "respond",
        "response",
        "objetivo",
        "output",
        "y_",
        "_y",
    ]

    return [
        column
        for column in df.columns
        if any(keyword in column.lower() for keyword in keywords)
    ]


def validate_target_column(
    df: pd.DataFrame,
    target_column: str,
    max_classes: int = 50,
) -> tuple[bool, int, list[str]]:
    """
    Valida que la variable objetivo sea útil para clasificación.

    Retorna:
    - is_binary
    - número de clases
    - nombres de clases
    """
    target_data = df[target_column].dropna()
    unique_values = target_data.nunique()

    if unique_values < 2:
        raise ValueError("La columna objetivo tiene menos de 2 valores únicos.")

    if unique_values > max_classes:
        raise ValueError(
            f"La columna objetivo tiene {unique_values} valores únicos. "
            "Parece continua; elige una variable categórica."
        )

    is_binary = unique_values == 2
    class_names = sorted([str(value) for value in target_data.unique()])

    return is_binary, unique_values, class_names