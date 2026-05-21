import streamlit as st


def load_styles() -> None:
    """Carga estilos CSS globales para la interfaz Streamlit."""

    st.markdown(
        """
        <style>
        .main-banner {
            background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
            color: white;
            padding: 26px;
            border-radius: 15px;
            text-align: center;
            margin-bottom: 20px;
            box-shadow: 0 6px 20px rgba(0,0,0,.25);
        }

        .main-banner h1 {
            font-size: 1.75rem;
            margin-bottom: 5px;
        }

        .main-banner p {
            font-size: .93rem;
            opacity: .9;
            margin: 0;
        }

        .metric-card {
            background: linear-gradient(135deg, #1e3a5f, #2d6a9f);
            padding: 16px;
            border-radius: 12px;
            color: white;
            text-align: center;
            box-shadow: 0 4px 12px rgba(0,0,0,.2);
            margin: 3px;
        }

        .metric-card-green {
            background: linear-gradient(135deg, #1a5c38, #27ae60);
            padding: 16px;
            border-radius: 12px;
            color: white;
            text-align: center;
            box-shadow: 0 4px 12px rgba(0,0,0,.2);
            margin: 3px;
        }

        .metric-card h2,
        .metric-card-green h2 {
            font-size: 1.7rem;
            margin: 0;
        }

        .metric-card p,
        .metric-card-green p {
            margin: 0;
            font-size: .82rem;
            opacity: .9;
        }

        .content-card {
            background: white;
            color: #2c3e50 !important;
            padding: 20px;
            border-radius: 12px;
            box-shadow: 0 2px 10px rgba(0,0,0,.08);
            margin-bottom: 16px;
            border-left: 5px solid #2d6a9f;
        }

        .content-card h3,
        .content-card h4 {
            color: #1e3a5f !important;
            font-weight: 700;
        }

        .content-card p,
        .content-card li,
        .content-card b,
        .content-card small,
        .content-card ol,
        .content-card ul {
            color: #2c3e50 !important;
        }

        .info-box {
            background: linear-gradient(135deg,#e8f4fd,#d1ecf1);
            padding: 13px 17px;
            border-radius: 10px;
            border-left: 4px solid #17a2b8;
            margin: 8px 0;
            font-size: .91rem;
            color: #2c3e50;
        }

        .success-box {
            background: linear-gradient(135deg,#d4edda,#c3e6cb);
            padding: 13px 17px;
            border-radius: 10px;
            border-left: 4px solid #28a745;
            margin: 8px 0;
            color: #2c3e50;
        }

        .warning-box {
            background: #fff3cd;
            padding: 13px 17px;
            border-radius: 10px;
            border-left: 4px solid #ffc107;
            margin: 8px 0;
            color: #2c3e50;
        }

        .danger-box {
            background: #f8d7da;
            padding: 13px 17px;
            border-radius: 10px;
            border-left: 4px solid #dc3545;
            margin: 8px 0;
            color: #2c3e50;
        }

        hr {
            border: none;
            border-top: 2px solid #e9ecef;
            margin: 16px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )