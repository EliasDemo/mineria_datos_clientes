import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from scipy.cluster.hierarchy import dendrogram

from config.settings import (
    APP_ICON,
    APP_TITLE,
    APP_VERSION,
    MAX_CORR_COLUMNS,
    MAX_DENDROGRAM_ROWS,
    MAX_DISPLAY_COLUMNS,
    MAX_NULL_PERCENT,
    MAX_PROFILE_COLUMNS,
    MAX_SCATTER_POINTS,
    MAX_TARGET_CLASSES,
    PALETTE,
    RANDOM_STATE,
    TEST_SIZE_TOTAL,
    VALIDATION_SIZE_FROM_TEMP,
)

from ui.styles import load_styles
from ui.sidebar import render_sidebar
from ui.components import (
    cap_columns_for_display,
    html_box,
    metric_card,
    render_banner,
    show_error,
)

from src.data_loader import (
    detect_target_candidates,
    read_csv_file,
    validate_target_column,
)

from src.preprocessing import preprocess_dataframe

from src.partition import (
    create_train_validation_test_split,
    train_baseline_models,
)

from src.clustering import (
    build_cluster_profiles,
    calculate_silhouette_scores,
    create_hierarchical_linkage,
    create_pca_projection,
    run_hierarchical_clustering,
    run_kmeans_clustering,
)

from src.models import (
    get_random_forest_importance,
    train_all_models,
)

from src.evaluation import (
    build_binary_confusion_metrics_table,
    build_comparison_table,
    get_best_model_name,
    get_binary_confusion_matrix_metrics,
    get_binary_roc_curve,
    get_classification_report_text,
    get_confusion_matrix_academic_interpretation,
    get_confusion_matrix_data,
    get_multiclass_roc_data,
)

from src.prediction import (
    build_multiclass_probability_table,
    get_default_prediction_values,
    interpret_binary_prediction,
    predict_single_customer,
)

from src.reports import (
    generate_action_plan,
    generate_baseline_impact,
    generate_executive_summary,
    generate_limitations,
    generate_model_comparison_analysis,
)


# =============================================================================
# CONFIGURACIÓN GENERAL
# =============================================================================

st.set_page_config(
    page_title=f"{APP_TITLE} {APP_VERSION}",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

load_styles()


# =============================================================================
# SESSION STATE
# =============================================================================

DEFAULT_STATE = {
    "df_raw": None,
    "df_proc": None,
    "target_col": None,
    "feature_cols": [],
    "numeric_cols": [],
    "categorical_cols": [],
    "categorical_encoders": {},
    "is_binary": True,
    "n_classes": 2,
    "class_names": [],
    "partition_data": None,
    "results": {},
    "df_clustered": None,
    "best_k": 3,
    "models_trained": False,
    "partition_done": False,
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_model_state() -> None:
    """Reinicia estados dependientes del dataset."""
    st.session_state.df_proc = None
    st.session_state.feature_cols = []
    st.session_state.numeric_cols = []
    st.session_state.categorical_cols = []
    st.session_state.categorical_encoders = {}
    st.session_state.partition_data = None
    st.session_state.results = {}
    st.session_state.df_clustered = None
    st.session_state.models_trained = False
    st.session_state.partition_done = False


def require_dataset() -> None:
    """Detiene el flujo si no hay dataset cargado."""
    if st.session_state.df_raw is None:
        st.warning("Primero carga un dataset.")
        st.stop()


def require_target() -> None:
    """Detiene el flujo si no hay variable objetivo."""
    if not st.session_state.target_col:
        st.warning("Primero confirma la variable objetivo.")
        st.stop()


def require_preprocessing() -> None:
    """Detiene el flujo si no se ejecutó preprocesamiento."""
    if st.session_state.df_proc is None:
        st.warning("Primero ejecuta el preprocesamiento.")
        st.stop()


def require_partition() -> None:
    """Detiene el flujo si no se ejecutó partición."""
    if not st.session_state.partition_done or st.session_state.partition_data is None:
        st.warning("Primero ejecuta Partición y Baseline.")
        st.stop()


def get_trained_model_results() -> dict:
    """Devuelve solo modelos entrenados reales, excluyendo baseline."""
    return {
        key: value
        for key, value in st.session_state.results.items()
        if "model" in value and not key.startswith("Baseline")
    }


# =============================================================================
# SIDEBAR
# =============================================================================

menu = render_sidebar()


# =============================================================================
# MÓDULO 0: INICIO
# =============================================================================

if menu == "🏠 Inicio":
    render_banner(
        f"{APP_ICON} {APP_TITLE}",
        "Minería de datos · Segmentación · Clasificación · Predicción · Informe gerencial",
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(metric_card("10", "Módulos"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("5+", "Modelos ML"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("K-Means", "Segmentación"), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("ROC/AUC", "Evaluación"), unsafe_allow_html=True)

    st.markdown("---")

    c1, c2 = st.columns([3, 2])

    with c1:
        st.markdown(
            """
            <div class="content-card">
                <h3>Arquitectura del sistema</h3>
                <ul>
                    <li>Carga y limpieza inicial de datos.</li>
                    <li>Preprocesamiento sin data leakage.</li>
                    <li>Partición entrenamiento / validación / prueba.</li>
                    <li>Baseline para comparación académica.</li>
                    <li>Segmentación con K-Means y clustering jerárquico.</li>
                    <li>Clasificación con Árbol, Random Forest, Gradient Boosting, Regresión Logística y XGBoost.</li>
                    <li>Evaluación con matriz de confusión, VP, VN, FP, FN, ROC, AUC y F1.</li>
                    <li>Predicción individual e informe gerencial.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="content-card">
                <h3>Flujo recomendado</h3>
                <ol>
                    <li>Cargar CSV.</li>
                    <li>Elegir variable objetivo.</li>
                    <li>Preprocesar datos.</li>
                    <li>Crear partición y baseline.</li>
                    <li>Ejecutar segmentación.</li>
                    <li>Entrenar modelos.</li>
                    <li>Evaluar y comparar.</li>
                    <li>Generar informe gerencial.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        html_box(
            "info-box",
            "Comienza en <b>📁 Carga de Datos</b> subiendo un archivo CSV.",
        ),
        unsafe_allow_html=True,
    )


# =============================================================================
# MÓDULO 1: CARGA DE DATOS
# =============================================================================

elif menu == "📁 Carga de Datos":
    render_banner(
        "📁 Carga y Exploración de Datos",
        "Carga CSV · Selección de variable objetivo · Diagnóstico inicial",
    )

    uploaded_file = st.file_uploader("Selecciona tu archivo CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df = read_csv_file(uploaded_file)
            st.session_state.df_raw = df
            reset_model_state()

            st.success(
                f"Archivo cargado correctamente: {uploaded_file.name} "
                f"({df.shape[0]:,} filas · {df.shape[1]:,} columnas)"
            )
        except ValueError as exc:
            show_error("No se pudo leer el archivo CSV.", exc)
            st.stop()

    if st.session_state.df_raw is None:
        st.markdown(
            html_box("warning-box", "Sube un archivo CSV para comenzar."),
            unsafe_allow_html=True,
        )
        st.stop()

    df = st.session_state.df_raw

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(metric_card(f"{df.shape[0]:,}", "Filas"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card(f"{df.shape[1]:,}", "Columnas"), unsafe_allow_html=True)
    with c3:
        st.markdown(
            metric_card(
                str(len(df.select_dtypes(include="number").columns)),
                "Numéricas",
            ),
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            metric_card(
                str(len(df.select_dtypes(include="object").columns)),
                "Categóricas",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.subheader("🎯 Variable objetivo")

    columns = list(df.columns)
    candidates = detect_target_candidates(df)

    default_index = 0

    if st.session_state.target_col in columns:
        default_index = columns.index(st.session_state.target_col)
    elif candidates:
        default_index = columns.index(candidates[0])

    selected_target = st.selectbox(
        "Columna que deseas predecir:",
        columns,
        index=default_index,
    )

    if st.button("Confirmar variable objetivo", type="primary"):
        try:
            is_binary, n_classes, class_names = validate_target_column(
                df=df,
                target_column=selected_target,
                max_classes=MAX_TARGET_CLASSES,
            )

            st.session_state.target_col = selected_target
            st.session_state.is_binary = is_binary
            st.session_state.n_classes = n_classes
            st.session_state.class_names = class_names

            reset_model_state()

            st.success(
                f"Variable objetivo confirmada: {selected_target} · "
                f"{'Binaria' if is_binary else f'Multiclase ({n_classes} clases)'}"
            )
        except ValueError as exc:
            show_error(str(exc))

    if st.session_state.target_col:
        target_col = st.session_state.target_col
        target_counts = df[target_col].value_counts(dropna=False)

        c1, c2 = st.columns([2, 3])

        with c1:
            st.markdown(
                html_box(
                    "info-box",
                    f"<b>Objetivo actual:</b> {target_col}<br>"
                    f"<b>Clases:</b> {st.session_state.n_classes}<br>"
                    f"<b>Tipo:</b> {'Binario' if st.session_state.is_binary else 'Multiclase'}",
                ),
                unsafe_allow_html=True,
            )

            st.dataframe(
                target_counts.rename_axis("Clase").reset_index(name="Registros"),
                use_container_width=True,
                hide_index=True,
            )

        with c2:
            fig = px.pie(
                df,
                names=target_col,
                title="Distribución de la variable objetivo",
                color_discrete_sequence=PALETTE,
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Vista previa", "Tipos de datos", "Nulos", "Estadísticas"]
    )

    with tab1:
        st.dataframe(
            cap_columns_for_display(df.head(100), MAX_DISPLAY_COLUMNS),
            use_container_width=True,
        )

    with tab2:
        types_df = pd.DataFrame(
            {
                "Variable": df.columns,
                "Dtype": [str(df[col].dtype) for col in df.columns],
                "Únicos": [df[col].nunique(dropna=True) for col in df.columns],
                "Nulos": [int(df[col].isnull().sum()) for col in df.columns],
                "% Nulos": [
                    round(df[col].isnull().sum() / max(len(df), 1) * 100, 2)
                    for col in df.columns
                ],
            }
        )
        st.dataframe(types_df, use_container_width=True, hide_index=True)

    with tab3:
        null_df = pd.DataFrame(
            {
                "Variable": df.columns,
                "Nulos": df.isnull().sum().values,
                "% Nulos": (df.isnull().sum().values / max(len(df), 1) * 100).round(2),
            }
        ).sort_values("Nulos", ascending=False)

        st.dataframe(null_df, use_container_width=True, hide_index=True)

    with tab4:
        numeric_df = df.select_dtypes(include="number")

        if numeric_df.empty:
            st.info("No hay columnas numéricas.")
        else:
            st.dataframe(
                cap_columns_for_display(
                    numeric_df.describe().T.round(3),
                    MAX_DISPLAY_COLUMNS,
                ),
                use_container_width=True,
            )


# =============================================================================
# MÓDULO 2: PREPROCESAMIENTO
# =============================================================================

elif menu == "⚙️ Preprocesamiento":
    render_banner(
        "⚙️ Preprocesamiento",
        "Limpieza · Imputación · Codificación · Preparación para machine learning",
    )

    require_dataset()
    require_target()

    st.markdown(
        html_box(
            "info-box",
            "<b>Sin data leakage:</b> en este módulo se limpian e imputan datos. "
            "El escalamiento se hará después, ajustando el scaler únicamente con entrenamiento.",
        ),
        unsafe_allow_html=True,
    )

    if st.button("Ejecutar preprocesamiento", type="primary"):
        try:
            (
                df_proc,
                feature_cols,
                numeric_cols,
                categorical_cols,
                encoders,
            ) = preprocess_dataframe(
                df=st.session_state.df_raw,
                target_column=st.session_state.target_col,
                max_null_percent=MAX_NULL_PERCENT,
            )

            st.session_state.df_proc = df_proc
            st.session_state.feature_cols = feature_cols
            st.session_state.numeric_cols = numeric_cols
            st.session_state.categorical_cols = categorical_cols
            st.session_state.categorical_encoders = encoders

            st.session_state.partition_data = None
            st.session_state.results = {}
            st.session_state.partition_done = False
            st.session_state.models_trained = False
            st.session_state.df_clustered = None

            st.success("Preprocesamiento completado correctamente.")

        except ValueError as exc:
            show_error(str(exc), exc)

    if st.session_state.df_proc is not None:
        df_proc = st.session_state.df_proc

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Filas finales", f"{df_proc.shape[0]:,}")
        with c2:
            st.metric("Features", len(st.session_state.feature_cols))
        with c3:
            st.metric("Numéricas", len(st.session_state.numeric_cols))
        with c4:
            st.metric("Categóricas codificadas", len(st.session_state.categorical_cols))

        st.markdown("---")

        st.subheader("Variables predictoras finales")
        st.write(st.session_state.feature_cols)

        st.subheader("Vista previa procesada")
        st.dataframe(
            cap_columns_for_display(df_proc.head(100), MAX_DISPLAY_COLUMNS),
            use_container_width=True,
        )

        numeric_features = st.session_state.feature_cols[:MAX_CORR_COLUMNS]

        if len(numeric_features) >= 2:
            st.subheader("Mapa de correlación")

            corr = df_proc[numeric_features].corr()

            fig, ax = plt.subplots(figsize=(12, 7))
            sns.heatmap(
                corr,
                cmap="RdBu_r",
                center=0,
                ax=ax,
                linewidths=0.3,
                cbar_kws={"shrink": 0.7},
            )
            ax.set_title("Correlación de variables predictoras")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)


# =============================================================================
# MÓDULO 3: PARTICIÓN Y BASELINE
# =============================================================================

elif menu == "📊 Partición y Baseline":
    render_banner(
        "📊 Partición y Baseline",
        "Train / Validation / Test · Escalamiento correcto · Modelo de referencia",
    )

    require_preprocessing()

    st.markdown(
        html_box(
            "info-box",
            "<b>Proceso académico:</b> se divide el dataset en entrenamiento, validación y prueba. "
            "Después se codifica la variable objetivo como clases internas y se ajusta el scaler "
            "solo con entrenamiento para evitar data leakage.",
        ),
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        use_smote = st.checkbox(
            "Usar SMOTE",
            value=False,
            disabled=not st.session_state.is_binary,
            help="Disponible para clasificación binaria.",
        )

    with c2:
        include_cluster = st.checkbox(
            "Incluir clúster K-Means como feature",
            value=False,
            disabled=st.session_state.df_clustered is None,
        )

    with c3:
        st.markdown("<br>", unsafe_allow_html=True)
        run_split = st.button("Ejecutar partición y baseline", type="primary")

    if run_split:
        try:
            df_for_split = (
                st.session_state.df_clustered.copy()
                if include_cluster and st.session_state.df_clustered is not None
                else st.session_state.df_proc.copy()
            )

            feature_cols = list(st.session_state.feature_cols)

            if include_cluster and "cluster_kmeans" in df_for_split.columns:
                feature_cols.append("cluster_kmeans")

            partition_data = create_train_validation_test_split(
                df=df_for_split,
                target_column=st.session_state.target_col,
                feature_columns=feature_cols,
                test_size_total=TEST_SIZE_TOTAL,
                validation_size_from_temp=VALIDATION_SIZE_FROM_TEMP,
                random_state=RANDOM_STATE,
                use_smote=use_smote,
                is_binary=st.session_state.is_binary,
            )

            baseline_results = train_baseline_models(
                X_train=partition_data["X_train"],
                X_test=partition_data["X_test"],
                y_train=partition_data["y_train"],
                y_test=partition_data["y_test"],
                is_binary=st.session_state.is_binary,
                n_classes=st.session_state.n_classes,
                random_state=RANDOM_STATE,
            )

            st.session_state.partition_data = partition_data
            st.session_state.results = baseline_results
            st.session_state.partition_done = True
            st.session_state.models_trained = False

            st.success("Partición y baseline completados.")

        except ValueError as exc:
            show_error(str(exc), exc)

    if st.session_state.partition_done and st.session_state.partition_data:
        split_sizes = st.session_state.partition_data["split_sizes"]

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric("Total", f"{split_sizes['total']:,}")
        with c2:
            st.metric("Train", f"{split_sizes['train']:,}")
        with c3:
            st.metric("Validation", f"{split_sizes['validation']:,}")
        with c4:
            st.metric("Test", f"{split_sizes['test']:,}")

        st.markdown(
            html_box(
                "success-box",
                "Scaler ajustado solo con entrenamiento. Validación y prueba "
                "se transforman con ese mismo scaler.",
            ),
            unsafe_allow_html=True,
        )

        if st.session_state.partition_data["smote_applied"]:
            st.info("SMOTE fue aplicado al conjunto de entrenamiento.")

        st.subheader("Resultados baseline")

        comparison_df = build_comparison_table(st.session_state.results)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)


# =============================================================================
# MÓDULO 4: SEGMENTACIÓN
# =============================================================================

elif menu == "🔵 Segmentación":
    render_banner(
        "🔵 Segmentación de Clientes",
        "K-Means · Silhouette · Clustering jerárquico · Perfiles de negocio",
    )

    require_preprocessing()

    tab1, tab2, tab3 = st.tabs(["K-Means", "Jerárquico", "Perfiles"])

    with tab1:
        st.subheader("K-Means")

        st.markdown(
            html_box(
                "info-box",
                "<b>Silhouette:</b> cercano a 1 indica clústeres bien separados; "
                "cercano a 0 indica grupos superpuestos. Se usa para justificar el mejor k.",
            ),
            unsafe_allow_html=True,
        )

        try:
            temp_result = run_kmeans_clustering(
                df=st.session_state.df_proc,
                feature_columns=st.session_state.feature_cols,
                n_clusters=2,
                random_state=RANDOM_STATE,
            )

            silhouette_df, best_k = calculate_silhouette_scores(
                X_scaled=temp_result["X_scaled"],
                min_k=2,
                max_k=8,
                random_state=RANDOM_STATE,
            )

            st.session_state.best_k = best_k

            c1, c2 = st.columns([3, 2])

            with c1:
                fig = px.line(
                    silhouette_df,
                    x="k",
                    y="Silhouette",
                    markers=True,
                    title="Silhouette Score por número de clústeres",
                )
                fig.add_vline(x=best_k, line_dash="dash", line_color="red")
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                st.dataframe(silhouette_df, use_container_width=True, hide_index=True)
                st.success(f"Mejor k sugerido: {best_k}")

            selected_k = st.slider("Número de clústeres", 2, 8, best_k)

            if st.button("Ejecutar K-Means", type="primary"):
                result = run_kmeans_clustering(
                    df=st.session_state.df_proc,
                    feature_columns=st.session_state.feature_cols,
                    n_clusters=selected_k,
                    random_state=RANDOM_STATE,
                )

                st.session_state.df_clustered = result["df_clustered"]

                pca_df, explained_variance = create_pca_projection(
                    result["X_scaled"],
                    result["labels_sample"],
                    random_state=RANDOM_STATE,
                )

                if len(pca_df) > MAX_SCATTER_POINTS:
                    pca_df = pca_df.sample(MAX_SCATTER_POINTS, random_state=RANDOM_STATE)

                fig = px.scatter(
                    pca_df,
                    x="PC1",
                    y="PC2",
                    color="Clúster",
                    title=(
                        f"Visualización PCA de clústeres · "
                        f"PC1={explained_variance[0]*100:.1f}%"
                    ),
                    color_discrete_sequence=PALETTE,
                    opacity=0.7,
                )
                st.plotly_chart(fig, use_container_width=True)

                st.success(f"K-Means ejecutado con k={selected_k}.")

        except ValueError as exc:
            show_error(str(exc), exc)

    with tab2:
        st.subheader("Clustering jerárquico")

        selected_h = st.slider("Número de clústeres jerárquicos", 2, 8, 3)

        try:
            temp_result = run_kmeans_clustering(
                df=st.session_state.df_proc,
                feature_columns=st.session_state.feature_cols,
                n_clusters=selected_h,
                random_state=RANDOM_STATE,
            )

            x_scaled = temp_result["X_scaled"]

            linkage_matrix, _ = create_hierarchical_linkage(
                X_scaled=x_scaled,
                max_rows=MAX_DENDROGRAM_ROWS,
                random_state=RANDOM_STATE,
            )

            fig, ax = plt.subplots(figsize=(13, 5))
            dendrogram(
                linkage_matrix,
                ax=ax,
                truncate_mode="lastp",
                p=40,
                leaf_rotation=90,
                leaf_font_size=8,
                show_contracted=True,
            )
            ax.set_title("Dendrograma con método Ward")
            ax.set_xlabel("Muestra")
            ax.set_ylabel("Distancia")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            labels = run_hierarchical_clustering(x_scaled, selected_h)

            dist_df = pd.Series(labels).value_counts().sort_index().reset_index()
            dist_df.columns = ["Clúster", "Registros"]

            fig = px.bar(
                dist_df,
                x="Clúster",
                y="Registros",
                text="Registros",
                title="Distribución de clústeres jerárquicos",
                color="Clúster",
                color_discrete_sequence=PALETTE,
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown(
                html_box(
                    "info-box",
                    "El clustering jerárquico permite observar cómo se agrupan los registros "
                    "según su distancia. El método Ward busca minimizar la varianza interna "
                    "de los grupos.",
                ),
                unsafe_allow_html=True,
            )

        except ValueError as exc:
            show_error(str(exc), exc)

    with tab3:
        st.subheader("Perfiles de clústeres")

        if st.session_state.df_clustered is None:
            st.warning("Primero ejecuta K-Means.")
            st.stop()

        try:
            profiles_df = build_cluster_profiles(
                df_clustered=st.session_state.df_clustered,
                feature_columns=st.session_state.feature_cols,
                target_column=st.session_state.target_col,
                max_profile_columns=MAX_PROFILE_COLUMNS,
            )

            st.dataframe(profiles_df, use_container_width=True, hide_index=True)

            st.markdown(
                html_box(
                    "info-box",
                    "Los perfiles permiten interpretar qué caracteriza a cada grupo "
                    "y facilitan decisiones como fidelización, reactivación o campañas diferenciadas.",
                ),
                unsafe_allow_html=True,
            )

            csv = st.session_state.df_clustered.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Descargar datos con clústeres",
                data=csv,
                file_name="clientes_segmentados.csv",
                mime="text/csv",
            )

        except ValueError as exc:
            show_error(str(exc), exc)


# =============================================================================
# MÓDULO 5: CLASIFICACIÓN
# =============================================================================

elif menu == "🤖 Clasificación":
    render_banner(
        "🤖 Clasificación",
        "Entrenamiento de modelos supervisados · Cross-validation · Importancia de variables",
    )

    require_partition()

    partition_data = st.session_state.partition_data

    st.markdown(
        html_box(
            "info-box",
            f"<b>Problema:</b> {'Binario' if st.session_state.is_binary else 'Multiclase'} · "
            f"<b>Clases:</b> {st.session_state.n_classes}. "
            "Los modelos se entrenan con la variable objetivo codificada internamente como clases.",
        ),
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        max_depth = st.slider("Profundidad máxima del árbol", 2, 20, 5)
        n_estimators = st.slider("Número de estimadores", 50, 500, 100, 50)

    with c2:
        use_cv = st.checkbox("Usar Cross-Validation", value=True)
        cv_folds = st.slider("Folds CV", 3, 10, 5, disabled=not use_cv)

    with c3:
        class_weight_option = st.selectbox("Peso de clases", ["balanced", "none"])
        st.markdown("<br>", unsafe_allow_html=True)
        train_button = st.button("Entrenar modelos", type="primary")

    if train_button:
        try:
            model_results = train_all_models(
                X_train=partition_data["X_train"],
                X_val=partition_data["X_val"],
                X_test=partition_data["X_test"],
                y_train=partition_data["y_train"],
                y_val=partition_data["y_val"],
                y_test=partition_data["y_test"],
                is_binary=st.session_state.is_binary,
                n_classes=st.session_state.n_classes,
                max_depth=max_depth,
                n_estimators=n_estimators,
                class_weight_option=class_weight_option,
                use_cross_validation=use_cv,
                cv_folds=cv_folds,
                random_state=RANDOM_STATE,
            )

            st.session_state.results.update(model_results)
            st.session_state.models_trained = True

            st.success("Modelos entrenados correctamente.")

        except ValueError as exc:
            show_error(str(exc), exc)

    if st.session_state.models_trained:
        comparison_df = build_comparison_table(st.session_state.results)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        trained_results = get_trained_model_results()
        best_model_name = get_best_model_name(trained_results)

        if best_model_name:
            best_model = st.session_state.results[best_model_name]["model"]

            st.markdown(
                html_box(
                    "success-box",
                    f"<b>Mejor modelo actual:</b> {best_model_name}",
                ),
                unsafe_allow_html=True,
            )

            importance = get_random_forest_importance(
                best_model,
                partition_data["feature_names"],
            )

            if importance is not None:
                values, names = importance

                importance_df = (
                    pd.DataFrame(
                        {
                            "Variable": names,
                            "Importancia": values,
                        }
                    )
                    .sort_values("Importancia", ascending=False)
                    .head(30)
                )

                fig = px.bar(
                    importance_df,
                    x="Importancia",
                    y="Variable",
                    orientation="h",
                    title=f"Importancia de variables · {best_model_name}",
                )
                fig.update_layout(yaxis={"categoryorder": "total ascending"})
                st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# MÓDULO 6: EVALUACIÓN
# =============================================================================

elif menu == "📈 Evaluación":
    render_banner(
        "📈 Evaluación de Modelos",
        "Matriz de confusión · VP/VN/FP/FN · Métricas · ROC · Reporte",
    )

    model_results = get_trained_model_results()

    if not model_results:
        st.warning("Primero entrena los modelos.")
        st.stop()

    selected_model = st.selectbox("Modelo a evaluar", list(model_results.keys()))
    result = model_results[selected_model]

    y_test = st.session_state.partition_data["y_test"]
    y_pred = result["y_pred"]
    y_prob = result["y_prob"]

    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.metric("Accuracy", f"{result['Accuracy']:.3f}")
    with c2:
        st.metric("Precision", f"{result['Precision']:.3f}")
    with c3:
        st.metric("Recall", f"{result['Recall']:.3f}")
    with c4:
        st.metric("F1", f"{result['F1']:.3f}")
    with c5:
        st.metric("AUC", f"{result['AUC']:.3f}" if result["AUC"] else "N/A")

    st.markdown("---")

    cm = get_confusion_matrix_data(y_test, y_pred)

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Matriz de confusión")

        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=st.session_state.class_names,
            yticklabels=st.session_state.class_names,
            ax=ax,
        )
        ax.set_xlabel("Valores de predicción")
        ax.set_ylabel("Valores reales")
        ax.set_title(f"Matriz de Confusión · {selected_model}")
        st.pyplot(fig)
        plt.close(fig)

        st.markdown(
            html_box(
                "info-box",
                "La matriz compara las clases reales contra las clases predichas por el modelo. "
                "No se genera con el CSV crudo: se usa <b>y_test</b> contra <b>y_pred</b>, "
                "después del preprocesamiento, codificación, partición y entrenamiento.",
            ),
            unsafe_allow_html=True,
        )

    with c2:
        st.subheader("Curva ROC")

        if y_prob is None:
            st.info("Este modelo no permite calcular probabilidades.")
        elif st.session_state.is_binary:
            fpr, tpr, _ = get_binary_roc_curve(y_test, y_prob)

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{selected_model} AUC={result['AUC']:.3f}",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Aleatorio",
                    line={"dash": "dash"},
                )
            )
            fig.update_layout(
                xaxis_title="FPR",
                yaxis_title="TPR",
                title="ROC binaria",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            roc_data = get_multiclass_roc_data(
                y_true=y_test,
                y_prob=y_prob,
                n_classes=st.session_state.n_classes,
                class_names=st.session_state.class_names,
            )

            fig = go.Figure()

            for item in roc_data:
                fig.add_trace(
                    go.Scatter(
                        x=item["fpr"],
                        y=item["tpr"],
                        mode="lines",
                        name=f"{item['class_name']} AUC={item['auc']:.3f}",
                    )
                )

            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Aleatorio",
                    line={"dash": "dash"},
                )
            )

            fig.update_layout(
                xaxis_title="FPR",
                yaxis_title="TPR",
                title="ROC multiclase OVR",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    if st.session_state.is_binary:
        st.subheader("Elaboración e interpretación de la matriz de confusión")

        binary_metrics = get_binary_confusion_matrix_metrics(cm)
        academic_text = get_confusion_matrix_academic_interpretation(cm)
        metrics_table = build_binary_confusion_metrics_table(cm)

        c_vp, c_fp = st.columns(2)
        c_fn, c_vn = st.columns(2)

        with c_vp:
            st.markdown(
                html_box(
                    "success-box",
                    f"<b>Verdaderos Positivos (VP)</b><br>"
                    f"{binary_metrics['VP']} casos<br>"
                    f"Acierto tipo 1",
                ),
                unsafe_allow_html=True,
            )

        with c_fp:
            st.markdown(
                html_box(
                    "danger-box",
                    f"<b>Falsos Positivos (FP)</b><br>"
                    f"{binary_metrics['FP']} casos<br>"
                    f"Error tipo I",
                ),
                unsafe_allow_html=True,
            )

        with c_fn:
            st.markdown(
                html_box(
                    "danger-box",
                    f"<b>Falsos Negativos (FN)</b><br>"
                    f"{binary_metrics['FN']} casos<br>"
                    f"Error tipo II",
                ),
                unsafe_allow_html=True,
            )

        with c_vn:
            st.markdown(
                html_box(
                    "success-box",
                    f"<b>Verdaderos Negativos (VN)</b><br>"
                    f"{binary_metrics['VN']} casos<br>"
                    f"Acierto tipo 2",
                ),
                unsafe_allow_html=True,
            )

        st.subheader("Métricas derivadas de la matriz de confusión")

        st.dataframe(
            metrics_table,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown(
            html_box(
                "info-box",
                f"<b>Interpretación académica:</b><br>{academic_text}",
            ),
            unsafe_allow_html=True,
        )

        st.markdown(
            html_box(
                "success-box",
                "<b>Fórmulas usadas:</b><br>"
                "Precisión = VP / (VP + FP)<br>"
                "Exactitud = (VP + VN) / (VP + FP + FN + VN)<br>"
                "Especificidad = VN / (VN + FP)<br>"
                "Sensibilidad / Recall = VP / (VP + FN)<br>"
                "Tasa falsos negativos = FN / (FN + VP)<br>"
                "Valor predictivo positivo = VP / (FP + VP)<br>"
                "Valor predictivo negativo = VN / (VN + FN)",
            ),
            unsafe_allow_html=True,
        )

    else:
        st.subheader("Interpretación para matriz multiclase")

        st.markdown(
            html_box(
                "info-box",
                "En clasificación multiclase, la matriz muestra los aciertos en la diagonal principal "
                "y los errores fuera de la diagonal. Para VP, VN, FP y FN se interpreta cada clase "
                "bajo enfoque One-vs-Rest.",
            ),
            unsafe_allow_html=True,
        )

    with st.expander("Reporte de clasificación completo"):
        report = get_classification_report_text(
            y_true=y_test,
            y_pred=y_pred,
            class_names=st.session_state.class_names,
        )
        st.code(report)


# =============================================================================
# MÓDULO 7: COMPARATIVA
# =============================================================================

elif menu == "📋 Comparativa":
    render_banner(
        "📋 Comparativa de Modelos",
        "Tabla comparativa · Mejor modelo · Interpretación crítica",
    )

    if not st.session_state.results:
        st.warning("Primero ejecuta baseline y clasificación.")
        st.stop()

    comparison_df = build_comparison_table(st.session_state.results)

    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

    if not comparison_df.empty:
        best = comparison_df.iloc[0]

        st.markdown(
            html_box(
                "success-box",
                f"<b>Mejor modelo:</b> {best['Modelo']} · "
                f"AUC={best['AUC']} · F1={best['F1-Score']} · "
                f"Accuracy={best['Accuracy']}",
            ),
            unsafe_allow_html=True,
        )

        metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC"]

        fig = go.Figure()

        for metric in metrics:
            fig.add_trace(
                go.Bar(
                    name=metric,
                    x=comparison_df["Modelo"],
                    y=comparison_df[metric],
                )
            )

        fig.update_layout(
            barmode="group",
            title="Comparación de métricas",
            yaxis_range=[0, 1],
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown(
            html_box(
                "info-box",
                generate_model_comparison_analysis(st.session_state.results),
            ),
            unsafe_allow_html=True,
        )


# =============================================================================
# MÓDULO 8: PREDICCIÓN INDIVIDUAL
# =============================================================================

elif menu == "🔮 Predicción Individual":
    render_banner(
        "🔮 Predicción Individual",
        "Ingresa datos de un cliente y obtiene una predicción",
    )

    model_results = get_trained_model_results()

    if not model_results:
        st.warning("Primero entrena los modelos.")
        st.stop()

    selected_model = st.selectbox("Modelo para predicción", list(model_results.keys()))

    partition_data = st.session_state.partition_data
    feature_names = partition_data["feature_names"]

    default_values = get_default_prediction_values(
        df_reference=st.session_state.df_proc,
        feature_names=feature_names,
    )

    st.subheader("Datos del cliente")

    values = {}

    visible_features = feature_names[:60]

    rows = [
        visible_features[index : index + 3]
        for index in range(0, len(visible_features), 3)
    ]

    for row in rows:
        columns = st.columns(len(row))

        for column_ui, feature in zip(columns, row):
            with column_ui:
                values[feature] = st.number_input(
                    feature,
                    value=float(default_values.get(feature, 0.0)),
                    key=f"pred_{feature}",
                )

    for feature in feature_names:
        if feature not in values:
            values[feature] = float(default_values.get(feature, 0.0))

    if st.button("Predecir", type="primary"):
        prediction = predict_single_customer(
            model=model_results[selected_model]["model"],
            scaler=partition_data["scaler"],
            values=values,
            feature_names=feature_names,
            label_encoder=partition_data["label_encoder"],
        )

        st.markdown("---")
        st.subheader("Resultado")

        if st.session_state.is_binary and prediction["probabilities"] is not None:
            probability_positive = float(prediction["probabilities"][1])
            interpretation = interpret_binary_prediction(probability_positive)

            c1, c2, c3 = st.columns(3)

            with c1:
                st.metric("Predicción", interpretation["response"])
            with c2:
                st.metric("Probabilidad positiva", f"{probability_positive:.1%}")
            with c3:
                st.metric("Prioridad", interpretation["priority"])

            st.markdown(
                html_box(
                    "success-box" if probability_positive >= 0.50 else "warning-box",
                    f"<b>Confianza:</b> {interpretation['confidence']}<br>"
                    f"<b>Recomendación:</b> {interpretation['recommendation']}",
                ),
                unsafe_allow_html=True,
            )

        else:
            st.metric("Clase predicha", prediction["predicted_class"])

            probability_df = build_multiclass_probability_table(
                probabilities=prediction["probabilities"],
                class_names=st.session_state.class_names,
            )

            if not probability_df.empty:
                fig = px.bar(
                    probability_df,
                    x="Clase",
                    y="Probabilidad",
                    text="Probabilidad",
                    title="Probabilidades por clase",
                )
                st.plotly_chart(fig, use_container_width=True)

        with st.expander("Datos ingresados"):
            st.dataframe(pd.DataFrame([values]), use_container_width=True)


# =============================================================================
# MÓDULO 9: INFORME GERENCIAL
# =============================================================================

elif menu == "💼 Informe Gerencial":
    render_banner(
        "💼 Informe Gerencial",
        "Resumen ejecutivo · Impacto · Limitaciones · Plan de acción",
    )

    model_results = get_trained_model_results()

    if not model_results:
        st.warning("Primero entrena los modelos.")
        st.stop()

    summary = generate_executive_summary(model_results)
    best_model_name = summary["best_model_name"]
    best_result = summary["best_result"]

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            metric_card(
                f"{(best_result.get('AUC') or 0):.1%}",
                "AUC",
                green=True,
            ),
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            metric_card(f"{best_result.get('F1', 0):.1%}", "F1-Score"),
            unsafe_allow_html=True,
        )

    with c3:
        st.markdown(
            metric_card(f"{best_result.get('Accuracy', 0):.1%}", "Accuracy"),
            unsafe_allow_html=True,
        )

    with c4:
        st.markdown(
            metric_card(f"{best_result.get('Precision', 0):.1%}", "Precision"),
            unsafe_allow_html=True,
        )

    st.markdown("---")

    st.markdown(
        f"""
        <div class="content-card">
            <h3>Resumen ejecutivo</h3>
            <p>{summary["summary_text"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)

    with c1:
        metric_lines = "".join(
            [f"<li>{text}</li>" for text in summary["business_metrics"].values()]
        )

        st.markdown(
            f"""
            <div class="content-card">
                <h3>Interpretación gerencial de métricas</h3>
                <ul>{metric_lines}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            f"""
            <div class="content-card">
                <h3>Impacto frente al baseline</h3>
                <p>{generate_baseline_impact(st.session_state.results, best_model_name)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c3, c4 = st.columns(2)

    with c3:
        action_items = "".join(
            [f"<li>{item}</li>" for item in generate_action_plan(best_model_name)]
        )

        st.markdown(
            f"""
            <div class="content-card">
                <h3>Plan de acción</h3>
                <ol>{action_items}</ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c4:
        limitation_items = "".join(
            [f"<li>{item}</li>" for item in generate_limitations()]
        )

        st.markdown(
            f"""
            <div class="content-card">
                <h3>Limitaciones</h3>
                <ul>{limitation_items}</ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        html_box(
            "success-box",
            f"<b>Conclusión:</b> el modelo recomendado es <b>{best_model_name}</b>. "
            "Puede utilizarse para priorizar campañas, reducir costos y mejorar la toma "
            "de decisiones comerciales.",
        ),
        unsafe_allow_html=True,
    )