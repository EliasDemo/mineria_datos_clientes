import streamlit as st


MENU_OPTIONS = [
    "🏠 Inicio",
    "📁 Carga de Datos",
    "⚙️ Preprocesamiento",
    "📊 Partición y Baseline",
    "🔵 Segmentación",
    "🤖 Clasificación",
    "📈 Evaluación",
    "📋 Comparativa",
    "🔮 Predicción Individual",
    "💼 Informe Gerencial",
]


def render_sidebar() -> str:
    """Renderiza el menú lateral y devuelve la opción seleccionada."""

    with st.sidebar:
        st.markdown("## 🎯 Minería de Datos")
        st.markdown("---")

        selected_menu = st.radio(
            "Módulos",
            MENU_OPTIONS,
            label_visibility="collapsed",
        )

        st.markdown("---")

        state = st.session_state

        if state.get("df_raw") is not None:
            st.success(
                f"✅ {state.df_raw.shape[0]:,} filas · "
                f"{state.df_raw.shape[1]} columnas"
            )

            if state.get("target_col"):
                problem_type = (
                    "Binario"
                    if state.get("is_binary")
                    else f"Multiclase ({state.get('n_classes')} clases)"
                )
                st.success(f"🎯 `{state.target_col}` · {problem_type}")
            else:
                st.warning("⚠️ Sin variable objetivo")

            if state.get("partition_done"):
                st.success("✂️ Partición OK")

            if state.get("models_trained"):
                st.success("🤖 Modelos OK")
        else:
            st.info("📤 Sin dataset")

        st.markdown("---")
        st.caption("Universidad Peruana Unión · 2025")

    return selected_menu