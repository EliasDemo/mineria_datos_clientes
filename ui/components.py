import streamlit as st
import pandas as pd
import traceback


def html_box(css_class: str, content: str) -> str:
    """Devuelve una caja HTML reutilizable."""
    return f'<div class="{css_class}">{content}</div>'


def render_banner(title: str, subtitle: str) -> None:
    """Muestra el encabezado principal de cada módulo."""
    st.markdown(
        f"""
        <div class="main-banner">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_card(value: str, label: str, green: bool = False) -> str:
    """Devuelve una tarjeta HTML para métricas."""
    css_class = "metric-card-green" if green else "metric-card"
    return f"""
    <div class="{css_class}">
        <h2>{value}</h2>
        <p>{label}</p>
    </div>
    """


def show_error(message: str, exc: Exception | None = None) -> None:
    """Muestra errores de forma amigable."""
    st.markdown(
        html_box("danger-box", f"❌ <b>Error:</b> {message}"),
        unsafe_allow_html=True,
    )

    if exc:
        with st.expander("Ver detalle técnico"):
            st.code(traceback.format_exc())


def cap_columns_for_display(df: pd.DataFrame, max_columns: int = 50) -> pd.DataFrame:
    """Limita columnas visibles para evitar tablas demasiado grandes."""
    if df.shape[1] > max_columns:
        st.caption(f"Mostrando {max_columns} de {df.shape[1]} columnas.")
        return df.iloc[:, :max_columns]

    return df