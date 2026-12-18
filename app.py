"""Modern Bilingual (TR / EN) Streamlit Web Application for SciCite NLP Project."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    DATASET_STATS_PATH,
    ERROR_ANALYSIS_PATH,
    FIGURES_DIR,
    LABEL_META,
    LABELS,
    METRICS_PATH,
)
from src.i18n import (
    SAMPLE_CITATIONS,
    format_label,
    format_label_short,
    label_description,
    t,
)
from src.inference import PredictionResult, SciCitePredictor

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="SciCite | Citation Intent Classification",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom Modern Academic Styling (Adaptive for Light & Dark Themes)
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }
    .hero-box {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #1D4ED8 100%);
        color: #FFFFFF;
        padding: 1.55rem 1.85rem;
        border-radius: 16px;
        margin-bottom: 1.15rem;
        box-shadow: 0 10px 30px rgba(15, 23, 42, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.10);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        color: #E0F2FE;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        padding: 0.25rem 0.72rem;
        border-radius: 999px;
        margin-bottom: 0.55rem;
    }
    .hero-title {
        font-size: 1.72rem;
        font-weight: 800;
        margin: 0 0 0.4rem 0;
        line-height: 1.25;
        color: #FFFFFF;
    }
    .hero-subtitle {
        font-size: 0.98rem;
        color: #DBEAFE;
        margin: 0;
        line-height: 1.55;
        max-width: 960px;
    }
    .pred-card {
        background: var(--secondary-background-color, #FFFFFF);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        margin-bottom: 0.8rem;
    }
    .pred-card-title {
        font-size: 1.06rem;
        font-weight: 700;
        color: var(--text-color, #0F172A);
        margin-bottom: 0.15rem;
    }
    .pred-card-sub {
        font-size: 0.82rem;
        opacity: 0.74;
        margin-bottom: 0.85rem;
    }
    .intent-pill {
        display: inline-block;
        font-weight: 700;
        font-size: 0.98rem;
        padding: 0.44rem 0.96rem;
        border-radius: 10px;
        margin-bottom: 0.8rem;
    }
    .meta-row {
        display: flex;
        gap: 1.25rem;
        flex-wrap: wrap;
        font-size: 0.9rem;
        color: var(--text-color, #334155);
        margin-bottom: 0.7rem;
    }
    .desc-muted {
        font-size: 0.87rem;
        color: var(--text-color, #475569);
        opacity: 0.88;
        line-height: 1.5;
        background: rgba(148, 163, 184, 0.10);
        border-left: 3px solid #3B82F6;
        padding: 0.6rem 0.82rem;
        border-radius: 0 8px 8px 0;
    }
    .kpi-card {
        background: var(--secondary-background-color, #FFFFFF);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        opacity: 0.74;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        margin-bottom: 0.35rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: var(--text-color, #0F172A);
        line-height: 1.15;
    }
    .kpi-delta {
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 0.28rem;
    }
    .quote-box {
        background: rgba(59, 130, 246, 0.08);
        border-left: 4px solid #3B82F6;
        padding: 0.8rem 1rem;
        border-radius: 0 10px 10px 0;
        font-family: Georgia, "Times New Roman", serif;
        font-size: 0.96rem;
        color: var(--text-color, #1E293B);
        line-height: 1.55;
        margin-bottom: 0.75rem;
    }
    .badge-inline {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        font-size: 0.79rem;
        font-weight: 700;
        margin-right: 0.35rem;
    }
    .status-chip {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.85rem;
        font-weight: 600;
        padding: 0.44rem 0.72rem;
        border-radius: 8px;
        margin-bottom: 0.4rem;
    }
    .status-ok {
        background: rgba(16, 185, 129, 0.16);
        color: #10B981;
        border: 1px solid rgba(16, 185, 129, 0.40);
    }
    .status-warn {
        background: rgba(245, 158, 11, 0.16);
        color: #F59E0B;
        border: 1px solid rgba(245, 158, 11, 0.40);
    }
    .class-guide-card {
        background: var(--secondary-background-color, #FFFFFF);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.5rem;
        border-bottom: 2px solid rgba(148, 163, 184, 0.25);
    }
    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.95rem;
        padding: 0.6rem 1.05rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached Loaders
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_predictor() -> SciCitePredictor:
    return SciCitePredictor()


@st.cache_data(show_spinner=False)
def load_json_artifact(path_str: str) -> Optional[Dict[str, Any]]:
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# State Helpers
# ---------------------------------------------------------------------------
if "lang" not in st.session_state:
    st.session_state["lang"] = "tr"

if "citation_input" not in st.session_state:
    st.session_state["citation_input"] = SAMPLE_CITATIONS[1]["text"]


def set_language(new_lang: str) -> None:
    st.session_state["lang"] = new_lang


def _badge_html(label: str, lang: str) -> str:
    meta = LABEL_META[label]
    text = html.escape(format_label(label, lang, bilingual=True))
    return (
        f'<span class="badge-inline" style="background:{meta["soft_bg"]};'
        f'color:{meta["color"]};border:1px solid {meta["color"]}45;">{text}</span>'
    )


def _kpi_card(label: str, value: str, delta: str = "", delta_color: str = "#10B981") -> None:
    delta_html = (
        f'<div class="kpi-delta" style="color:{delta_color};">{html.escape(delta)}</div>'
        if delta
        else ""
    )
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Plotly Chart Builders (100% Bilingual, Light & Dark Theme Friendly)
# ---------------------------------------------------------------------------
def build_probability_bar(result: PredictionResult, lang: str) -> go.Figure:
    y_labels = [format_label_short(lbl, lang) for lbl in LABELS]
    vals = [result.probabilities[lbl] * 100.0 for lbl in LABELS]
    colors = [LABEL_META[lbl]["color"] for lbl in LABELS]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=y_labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="rgba(148,163,184,0.3)", width=1)),
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
            textfont=dict(size=12),
            hovertemplate="%{y}: <b>%{x:.2f}%</b><extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(text=t(lang, "prob_chart_title"), font=dict(size=13), x=0),
        xaxis=dict(
            title=t(lang, "prob_axis_x"),
            range=[0, 114],
            gridcolor="rgba(148,163,184,0.22)",
            zeroline=False,
        ),
        yaxis=dict(autorange="reversed", tickfont=dict(size=12)),
        margin=dict(l=10, r=28, t=38, b=36),
        height=245,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def build_overall_comparison_chart(metrics: dict, lang: str) -> go.Figure:
    models = metrics["models"]
    model_names = t(lang, "model_names")
    metric_keys = ["accuracy", "macro_f1", "weighted_f1"]
    metric_labels = [t(lang, "col_acc"), t(lang, "col_macro_f1"), t(lang, "col_weighted_f1")]
    palette = {"majority": "#94A3B8", "tfidf_lr": "#3B82F6"}

    fig = go.Figure()
    for m_key in ("majority", "tfidf_lr"):
        vals = [models[m_key][mk] * 100.0 for mk in metric_keys]
        fig.add_trace(
            go.Bar(
                name=model_names[m_key],
                x=metric_labels,
                y=vals,
                marker_color=palette[m_key],
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                hovertemplate="<b>%{fullData.name}</b><br>%{x}: %{y:.2f}%<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text=t(lang, "chart_overall_title"), font=dict(size=14)),
        barmode="group",
        yaxis=dict(title=t(lang, "chart_score_axis"), range=[0, 100], gridcolor="rgba(148,163,184,0.22)"),
        xaxis=dict(tickfont=dict(size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=65, b=35),
        height=370,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_per_class_f1_chart(metrics: dict, lang: str) -> go.Figure:
    models = metrics["models"]
    model_names = t(lang, "model_names")
    class_labels = [format_label_short(lbl, lang) for lbl in LABELS]
    palette = {"majority": "#94A3B8", "tfidf_lr": "#3B82F6"}

    fig = go.Figure()
    for m_key in ("majority", "tfidf_lr"):
        vals = [models[m_key]["per_class"][lbl]["f1"] * 100.0 for lbl in LABELS]
        fig.add_trace(
            go.Bar(
                name=model_names[m_key],
                x=class_labels,
                y=vals,
                marker_color=palette[m_key],
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
                hovertemplate="<b>%{fullData.name}</b><br>%{x}: %{y:.2f}%<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text=t(lang, "chart_per_class_title"), font=dict(size=14)),
        barmode="group",
        yaxis=dict(title=t(lang, "chart_score_axis"), range=[0, 100], gridcolor="rgba(148,163,184,0.22)"),
        xaxis=dict(tickfont=dict(size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=65, b=35),
        height=370,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_confusion_matrix_chart(
    cm_list: list[list[int]], title: str, lang: str, colorscale: str = "Blues"
) -> go.Figure:
    cm = np.array(cm_list, dtype=int)
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_pct = (cm / row_sums) * 100.0

    axis_labels = [format_label_short(lbl, lang) for lbl in LABELS]
    text_matrix = [
        [f"<b>{cm[r, c]:,}</b><br>({cm_pct[r, c]:.1f}%)" for c in range(len(LABELS))]
        for r in range(len(LABELS))
    ]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm_pct,
            x=axis_labels,
            y=axis_labels,
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=12),
            colorscale=colorscale,
            zmin=0,
            zmax=100,
            showscale=True,
            colorbar=dict(title="%", thickness=14),
            hovertemplate=(
                f"{t(lang, 'cm_true_axis')}: %{{y}}<br>"
                f"{t(lang, 'cm_pred_axis')}: %{{x}}<br>"
                "Recall: %{z:.1f}%<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=14)),
        xaxis=dict(title=t(lang, "cm_pred_axis"), side="bottom"),
        yaxis=dict(title=t(lang, "cm_true_axis"), autorange="reversed"),
        margin=dict(l=20, r=20, t=52, b=45),
        height=390,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_dataset_distribution_chart(stats: dict, lang: str) -> go.Figure:
    split_keys = ["train", "validation", "test"]
    split_labels = [t(lang, "split_train"), t(lang, "split_val"), t(lang, "split_test")]

    fig = go.Figure()
    for lbl in LABELS:
        counts = [stats["splits"][s]["class_counts"][lbl] for s in split_keys]
        fig.add_trace(
            go.Bar(
                name=format_label_short(lbl, lang),
                x=split_labels,
                y=counts,
                marker_color=LABEL_META[lbl]["color"],
                text=[f"{c:,}" for c in counts],
                textposition="outside",
                hovertemplate="<b>%{fullData.name}</b><br>%{x}: %{y:,}<extra></extra>",
            )
        )
    fig.update_layout(
        title=dict(text=t(lang, "dist_chart_title"), font=dict(size=14)),
        barmode="group",
        yaxis=dict(gridcolor="rgba(148,163,184,0.22)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=62, b=35),
        height=370,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Load Artifacts & Model
# ---------------------------------------------------------------------------
predictor = load_predictor()
metrics_data = load_json_artifact(str(METRICS_PATH))
stats_data = load_json_artifact(str(DATASET_STATS_PATH))
error_data = load_json_artifact(str(ERROR_ANALYSIS_PATH))

lang = st.session_state["lang"]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(f"### 🌐 {t(lang, 'lang_label')}")
    sb_c1, sb_c2 = st.columns(2)
    with sb_c1:
        st.button(
            "🇹🇷 Türkçe",
            key="sb_lang_tr",
            type="primary" if lang == "tr" else "secondary",
            width="stretch",
            on_click=set_language,
            args=("tr",),
        )
    with sb_c2:
        st.button(
            "🇬🇧 English",
            key="sb_lang_en",
            type="primary" if lang == "en" else "secondary",
            width="stretch",
            on_click=set_language,
            args=("en",),
        )

    st.divider()
    st.markdown(f"#### ⚙️ {t(lang, 'sidebar_status_title')}")

    tfidf_cls = "status-ok" if predictor.has_tfidf else "status-warn"
    tfidf_txt = t(lang, "sidebar_tfidf_ready") if predictor.has_tfidf else t(lang, "sidebar_tfidf_missing")
    st.markdown(f'<div class="status-chip {tfidf_cls}">● {html.escape(tfidf_txt)}</div>', unsafe_allow_html=True)

    if metrics_data:
        st.divider()
        st.markdown(f"#### 📊 {t(lang, 'sidebar_quick_metrics')}")
        tfidf_m = metrics_data["models"]["tfidf_lr"]
        maj_m = metrics_data["models"]["majority"]
        st.metric(
            label="TF-IDF + LR Macro F1",
            value=f"{tfidf_m['macro_f1'] * 100:.2f}%",
            delta=f"+{(tfidf_m['macro_f1'] - maj_m['macro_f1']) * 100:.2f} pp vs Majority",
        )
        st.metric(
            label="TF-IDF + LR Accuracy",
            value=f"{tfidf_m['accuracy'] * 100:.2f}%",
            delta=f"n = {metrics_data['test_samples']:,} test",
            delta_color="off",
        )

    st.divider()
    st.markdown(f"#### 🏷️ {t(lang, 'sidebar_legend_title')}")
    for lbl in LABELS:
        st.markdown(_badge_html(lbl, lang), unsafe_allow_html=True)
        st.caption(label_description(lbl, lang))

    st.divider()
    st.caption(t(lang, "sidebar_footer"))

# ---------------------------------------------------------------------------
# Top Header + Prominent Right-Aligned Language Toggle
# ---------------------------------------------------------------------------
hdr_left, hdr_right = st.columns([4.4, 1.35], vertical_alignment="center")
with hdr_left:
    st.markdown(
        f"""
        <div class="hero-box">
            <div class="hero-badge">{html.escape(t(lang, 'hero_badge'))}</div>
            <div class="hero-title">{html.escape(t(lang, 'hero_title'))}</div>
            <p class="hero-subtitle">{html.escape(t(lang, 'hero_subtitle'))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_right:
    st.markdown(f"**🌐 {t(lang, 'lang_label')}**")
    top_c1, top_c2 = st.columns(2)
    with top_c1:
        st.button(
            "🇹🇷 TR",
            key="top_lang_tr",
            type="primary" if lang == "tr" else "secondary",
            width="stretch",
            on_click=set_language,
            args=("tr",),
        )
    with top_c2:
        st.button(
            "🇬🇧 EN",
            key="top_lang_en",
            type="primary" if lang == "en" else "secondary",
            width="stretch",
            on_click=set_language,
            args=("en",),
        )

# ---------------------------------------------------------------------------
# Main Navigation Tabs
# ---------------------------------------------------------------------------
tab_live, tab_compare, tab_errors, tab_about = st.tabs(
    [
        f"🔮 {t(lang, 'tab_live')}",
        f"📈 {t(lang, 'tab_compare')}",
        f"🔍 {t(lang, 'tab_errors')}",
        f"📘 {t(lang, 'tab_about')}",
    ]
)

# ===========================================================================
# TAB 1: LIVE PREDICTION
# ===========================================================================
with tab_live:
    st.subheader(t(lang, "live_header"))
    st.markdown(t(lang, "live_desc"))

    st.markdown(f"**{t(lang, 'presets_label')}**")
    preset_cols = st.columns(len(SAMPLE_CITATIONS))
    for col, sample in zip(preset_cols, SAMPLE_CITATIONS):
        btn_label = sample["title_tr"] if lang == "tr" else sample["title_en"]
        with col:
            if st.button(btn_label, key=f"preset_{sample['id']}", width="stretch"):
                st.session_state["citation_input"] = sample["text"]
                st.rerun()

    user_text = st.text_area(
        label=t(lang, "input_label"),
        key="citation_input",
        height=115,
        placeholder=t(lang, "input_placeholder"),
    )

    act_c1, act_c2, _ = st.columns([1.4, 0.7, 3.9])
    with act_c1:
        run_clicked = st.button(
            f"🚀 {t(lang, 'btn_predict')}",
            type="primary",
            width="stretch",
        )
    with act_c2:
        if st.button(t(lang, "btn_clear"), width="stretch"):
            st.session_state["citation_input"] = ""
            st.rerun()

    if not predictor.has_tfidf:
        st.error(t(lang, "models_missing_err"))
    elif user_text.strip():
        tfidf_res = predictor.predict(user_text)
        meta = LABEL_META[tfidf_res.predicted_label]
        bilingual_lbl = format_label(tfidf_res.predicted_label, lang, bilingual=True)
        desc = label_description(tfidf_res.predicted_label, lang)

        res_c1, res_c2 = st.columns([1.05, 1.15], gap="large", vertical_alignment="center")
        with res_c1:
            st.markdown(
                f"""
                <div class="pred-card">
                    <div class="pred-card-title">{html.escape(t(lang, 'card_tfidf_title'))}</div>
                    <div class="pred-card-sub">{html.escape(t(lang, 'card_tfidf_sub'))}</div>
                    <div class="intent-pill" style="background:{meta['soft_bg']};color:{meta['color']};border:1px solid {meta['color']}55;">
                        {html.escape(bilingual_lbl)}
                    </div>
                    <div class="meta-row">
                        <span><strong>{html.escape(t(lang, 'confidence'))}:</strong> {tfidf_res.confidence * 100:.1f}%</span>
                        <span><strong>{html.escape(t(lang, 'latency'))}:</strong> {tfidf_res.latency_ms:.1f} ms</span>
                    </div>
                    <div class="desc-muted">{html.escape(desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with res_c2:
            st.plotly_chart(
                build_probability_bar(tfidf_res, lang),
                width="stretch",
                config={"displayModeBar": False},
            )
    elif run_clicked:
        st.warning(t(lang, "warn_empty"))

    st.divider()
    st.markdown(f"#### 🏷️ {t(lang, 'class_guide_title')}")
    guide_cols = st.columns(3)
    for col, lbl in zip(guide_cols, LABELS):
        meta = LABEL_META[lbl]
        with col:
            st.markdown(
                f"""
                <div class="class-guide-card" style="border-top: 4px solid {meta['color']};">
                    <div style="font-weight:700;font-size:1rem;color:{meta['color']};margin-bottom:0.4rem;">
                        {html.escape(format_label(lbl, lang, bilingual=True))}
                    </div>
                    <div style="font-size:0.87rem;opacity:0.86;line-height:1.5;">
                        {html.escape(label_description(lbl, lang))}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ===========================================================================
# TAB 2: MODEL COMPARISON & METRICS
# ===========================================================================
with tab_compare:
    st.subheader(t(lang, "cmp_header"))
    st.markdown(t(lang, "cmp_desc"))

    if not metrics_data:
        st.error(t(lang, "data_missing_err"))
    else:
        models = metrics_data["models"]
        maj_m = models["majority"]
        tfidf_m = models["tfidf_lr"]
        train_times = metrics_data.get("training_metadata", {}).get("training_seconds", {})
        model_names = t(lang, "model_names")

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            _kpi_card(
                t(lang, "kpi_best_macro"),
                f"{tfidf_m['macro_f1'] * 100:.2f}%",
                delta=f"+{(tfidf_m['macro_f1'] - maj_m['macro_f1']) * 100:.2f} pp vs Majority",
            )
        with k2:
            _kpi_card(
                t(lang, "kpi_best_acc"),
                f"{tfidf_m['accuracy'] * 100:.2f}%",
                delta=f"+{(tfidf_m['accuracy'] - maj_m['accuracy']) * 100:.2f} pp vs Majority",
            )
        with k3:
            _kpi_card(
                t(lang, "kpi_weighted_f1"),
                f"{tfidf_m['weighted_f1'] * 100:.2f}%",
                delta=f"+{(tfidf_m['weighted_f1'] - maj_m['weighted_f1']) * 100:.2f} pp vs Majority",
                delta_color="#3B82F6",
            )
        with k4:
            _kpi_card(
                t(lang, "kpi_test_size"),
                f"{metrics_data['test_samples']:,}",
                delta="allenai/scicite (test)",
                delta_color="#94A3B8",
            )

        st.markdown(f"#### 📋 {t(lang, 'cmp_table_title')}")
        rows = []
        for m_key in ("majority", "tfidf_lr"):
            m = models[m_key]
            rows.append(
                {
                    t(lang, "col_model"): model_names[m_key],
                    t(lang, "col_acc"): f"{m['accuracy'] * 100:.2f}%",
                    t(lang, "col_macro_f1"): f"{m['macro_f1'] * 100:.2f}%",
                    t(lang, "col_weighted_f1"): f"{m['weighted_f1'] * 100:.2f}%",
                    f"{format_label_short('background', lang)} F1": f"{m['per_class']['background']['f1'] * 100:.2f}%",
                    f"{format_label_short('method', lang)} F1": f"{m['per_class']['method']['f1'] * 100:.2f}%",
                    f"{format_label_short('result', lang)} F1": f"{m['per_class']['result']['f1'] * 100:.2f}%",
                    t(lang, "col_train_time"): f"{train_times.get(m_key, 0.0):.2f}s",
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        ch1, ch2 = st.columns(2)
        with ch1:
            st.plotly_chart(
                build_overall_comparison_chart(metrics_data, lang),
                width="stretch",
                config={"displayModeBar": False},
            )
        with ch2:
            st.plotly_chart(
                build_per_class_f1_chart(metrics_data, lang),
                width="stretch",
                config={"displayModeBar": False},
            )

        st.divider()
        st.markdown(f"#### 🧩 {t(lang, 'cm_section_title')}")
        cm_c1, cm_c2 = st.columns([1.15, 1.0], gap="large", vertical_alignment="center")
        with cm_c1:
            st.plotly_chart(
                build_confusion_matrix_chart(
                    tfidf_m["confusion_matrix"],
                    t(lang, "cm_tfidf_title"),
                    lang,
                    colorscale="Blues",
                ),
                width="stretch",
                config={"displayModeBar": False},
            )
        with cm_c2:
            st.markdown(f"##### 🎯 {t(lang, 'per_class_detail_title')}")
            selected_model_key = st.selectbox(
                t(lang, "select_model_detail"),
                options=["tfidf_lr", "majority"],
                format_func=lambda k: model_names[k],
            )
            per_cls = models[selected_model_key]["per_class"]
            detail_rows = []
            for lbl in LABELS:
                c_info = per_cls[lbl]
                detail_rows.append(
                    {
                        t(lang, "col_class"): format_label(lbl, lang, bilingual=True),
                        t(lang, "col_precision"): f"{c_info['precision'] * 100:.2f}%",
                        t(lang, "col_recall"): f"{c_info['recall'] * 100:.2f}%",
                        t(lang, "col_f1"): f"{c_info['f1'] * 100:.2f}%",
                        t(lang, "col_support"): c_info["support"],
                    }
                )
            st.dataframe(pd.DataFrame(detail_rows), width="stretch", hide_index=True)

        with st.expander(f"🖼️ {t(lang, 'pub_figures_expander')}"):
            fig_cmp = FIGURES_DIR / "model_comparison.png"
            fig_cm_tfidf = FIGURES_DIR / "confusion_matrix_tfidf.png"
            if fig_cmp.exists():
                st.image(str(fig_cmp), caption=t(lang, "fig_caption_cmp"), width="stretch")
            if fig_cm_tfidf.exists():
                st.image(str(fig_cm_tfidf), caption=t(lang, "fig_caption_cm_tfidf"), width="stretch")

# ===========================================================================
# TAB 3: ERROR ANALYSIS (TF-IDF + LOGISTIC REGRESSION)
# ===========================================================================
with tab_errors:
    st.subheader(t(lang, "err_header"))
    st.markdown(t(lang, "err_desc"))

    if not error_data:
        st.error(t(lang, "data_missing_err"))
    else:
        pairs = error_data.get("confusion_pairs", {})
        top_pair_str = next(iter(pairs.keys()), "-")
        top_pair_cnt = pairs.get(top_pair_str, 0)

        best_cls_name = "background"
        best_cls_f1 = 0.0
        if metrics_data:
            per_c = metrics_data["models"]["tfidf_lr"]["per_class"]
            best_cls_name = max(LABELS, key=lambda l: per_c[l]["f1"])
            best_cls_f1 = per_c[best_cls_name]["f1"] * 100.0

        ek1, ek2, ek3, ek4 = st.columns(4)
        with ek1:
            _kpi_card(
                t(lang, "err_kpi_total"),
                f"{error_data['total_errors']:,}",
                delta=f"/ {error_data['total_test_samples']:,} test",
                delta_color="#94A3B8",
            )
        with ek2:
            _kpi_card(
                t(lang, "err_kpi_rate"),
                f"{error_data['error_rate'] * 100:.2f}%",
                delta="TF-IDF + LR (test set)",
                delta_color="#EF4444",
            )
        with ek3:
            _kpi_card(
                t(lang, "err_kpi_top_pair"),
                top_pair_str.replace("->", "→"),
                delta=f"{top_pair_cnt} cases",
                delta_color="#F59E0B",
            )
        with ek4:
            _kpi_card(
                t(lang, "err_kpi_best_cls"),
                format_label_short(best_cls_name, lang),
                delta=f"{best_cls_f1:.2f}% F1",
                delta_color="#10B981",
            )

        st.markdown("")
        ec1, ec2 = st.columns(2)
        with ec1:
            if pairs:
                pair_labels = [
                    f"{format_label_short(p.split(' -> ')[0], lang)} → {format_label_short(p.split(' -> ')[1], lang)}"
                    for p in pairs.keys()
                ]
                pair_vals = list(pairs.values())
                fig_pair = go.Figure(
                    go.Bar(
                        x=pair_vals,
                        y=pair_labels,
                        orientation="h",
                        marker_color="#EF4444",
                        text=pair_vals,
                        textposition="outside",
                    )
                )
                fig_pair.update_layout(
                    title=dict(text=t(lang, "err_pair_chart_title"), font=dict(size=14)),
                    xaxis=dict(title=t(lang, "err_count_axis"), gridcolor="rgba(148,163,184,0.22)"),
                    yaxis=dict(autorange="reversed"),
                    margin=dict(l=15, r=35, t=50, b=35),
                    height=330,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_pair, width="stretch", config={"displayModeBar": False})

        with ec2:
            sec_bd = error_data.get("section_breakdown", [])
            if sec_bd:
                sec_names = [item["section_name"] for item in sec_bd]
                sec_rates = [item["error_rate"] * 100.0 for item in sec_bd]
                fig_sec = go.Figure(
                    go.Bar(
                        x=sec_rates,
                        y=sec_names,
                        orientation="h",
                        marker_color="#6366F1",
                        text=[f"{r:.1f}%" for r in sec_rates],
                        textposition="outside",
                    )
                )
                fig_sec.update_layout(
                    title=dict(text=t(lang, "err_section_chart_title"), font=dict(size=14)),
                    xaxis=dict(
                        title=t(lang, "err_rate_axis"),
                        range=[0, max(sec_rates + [20]) * 1.25],
                        gridcolor="rgba(148,163,184,0.22)",
                    ),
                    yaxis=dict(autorange="reversed"),
                    margin=dict(l=15, r=35, t=50, b=35),
                    height=330,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                st.plotly_chart(fig_sec, width="stretch", config={"displayModeBar": False})

        st.divider()
        st.markdown(f"#### 🎛️ {t(lang, 'err_filters_title')}")
        examples = error_data.get("examples", [])
        all_lbl = t(lang, "filter_all")

        f1, f2, f3, f4, f5 = st.columns([1.1, 1.1, 1.4, 1.3, 1.1])
        with f1:
            sel_true = st.selectbox(
                t(lang, "filter_true"),
                options=[all_lbl] + LABELS,
                format_func=lambda x: all_lbl if x == all_lbl else format_label_short(x, lang),
            )
        with f2:
            sel_pred = st.selectbox(
                t(lang, "filter_pred"),
                options=[all_lbl] + LABELS,
                format_func=lambda x: all_lbl if x == all_lbl else format_label_short(x, lang),
            )
        with f3:
            unique_pairs = sorted({ex["error_pair"] for ex in examples})
            sel_pair = st.selectbox(
                t(lang, "filter_pair"),
                options=[all_lbl] + unique_pairs,
                format_func=lambda x: x if x == all_lbl else x.replace("->", "→"),
            )
        with f4:
            unique_secs = sorted({ex["section_name"] for ex in examples})
            sel_sec = st.selectbox(t(lang, "filter_section"), options=[all_lbl] + unique_secs)
        with f5:
            min_conf = st.slider(t(lang, "filter_min_conf"), min_value=0, max_value=95, value=0, step=5)

        filtered = []
        for ex in examples:
            if sel_true != all_lbl and ex["true_label"] != sel_true:
                continue
            if sel_pred != all_lbl and ex["pred_label"] != sel_pred:
                continue
            if sel_pair != all_lbl and ex["error_pair"] != sel_pair:
                continue
            if sel_sec != all_lbl and ex["section_name"] != sel_sec:
                continue
            if ex["confidence"] * 100.0 < min_conf:
                continue
            filtered.append(ex)

        st.caption(f"**{t(lang, 'err_showing')}:** `{len(filtered)} / {len(examples)}`")

        if not filtered:
            st.info(t(lang, "err_no_match"))
        else:
            st.markdown(f"##### 📋 {t(lang, 'err_table_title')}")
            table_rows = []
            for ex in filtered:
                table_rows.append(
                    {
                        "#": ex["rank"],
                        t(lang, "err_true_lbl"): format_label_short(ex["true_label"], lang),
                        t(lang, "err_pred_lbl"): format_label_short(ex["pred_label"], lang),
                        t(lang, "confidence"): f"{ex['confidence'] * 100:.1f}%",
                        t(lang, "err_section_lbl"): ex["section_name"],
                        "Citation Sentence": ex["text"][:155] + ("…" if len(ex["text"]) > 155 else ""),
                    }
                )
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

            st.markdown(f"##### 🔎 {t(lang, 'err_cards_title')}")
            for ex in filtered:
                header_str = (
                    f"#{ex['rank']}  |  {t(lang, 'err_true_lbl')}: {ex['true_label']}  →  "
                    f"{t(lang, 'err_pred_lbl')}: {ex['pred_label']}  "
                    f"({ex['confidence'] * 100:.1f}%)  •  {ex['section_name']}"
                )
                with st.expander(header_str, expanded=(ex["rank"] <= 3 and len(filtered) <= 6)):
                    st.markdown(
                        f'<div class="quote-box">“{html.escape(ex["text"])}”</div>',
                        unsafe_allow_html=True,
                    )
                    m_c1, m_c2, m_c3 = st.columns(3)
                    with m_c1:
                        st.markdown(
                            f"**{t(lang, 'err_true_lbl')}:** {_badge_html(ex['true_label'], lang)}",
                            unsafe_allow_html=True,
                        )
                    with m_c2:
                        st.markdown(
                            f"**{t(lang, 'err_pred_lbl')}:** {_badge_html(ex['pred_label'], lang)} (`{ex['confidence']*100:.1f}%`)",
                            unsafe_allow_html=True,
                        )
                    with m_c3:
                        st.markdown(f"**{t(lang, 'err_section_lbl')}:** `{ex['section_name']}`")

                    prob_cols = st.columns(3)
                    for p_col, lbl in zip(prob_cols, LABELS):
                        with p_col:
                            p_val = ex["probabilities"][lbl]
                            st.progress(
                                min(max(p_val, 0.0), 1.0),
                                text=f"{format_label_short(lbl, lang)}: {p_val*100:.1f}%",
                            )

                    note_text = ex["analysis_tr"] if lang == "tr" else ex["analysis_en"]
                    st.info(f"**{t(lang, 'err_note_lbl')}:** {note_text}")

# ===========================================================================
# TAB 4: ABOUT PROJECT & DATASET
# ===========================================================================
with tab_about:
    st.subheader(t(lang, "about_header"))

    st.markdown(f"#### {t(lang, 'about_overview_title')}")
    st.markdown(t(lang, "about_overview_body"))

    st.markdown(f"#### {t(lang, 'about_dataset_title')}")
    st.markdown(t(lang, "about_dataset_body"))

    if stats_data:
        split_table_rows = []
        split_label_map = {
            "train": t(lang, "split_train"),
            "validation": t(lang, "split_val"),
            "test": t(lang, "split_test"),
        }
        for s_key in ("train", "validation", "test"):
            s_info = stats_data["splits"][s_key]
            split_table_rows.append(
                {
                    t(lang, "col_split"): split_label_map[s_key],
                    t(lang, "col_total"): f"{s_info['num_samples']:,}",
                    format_label_short("background", lang): (
                        f"{s_info['class_counts']['background']:,} ({s_info['class_percentages']['background']:.1f}%)"
                    ),
                    format_label_short("method", lang): (
                        f"{s_info['class_counts']['method']:,} ({s_info['class_percentages']['method']:.1f}%)"
                    ),
                    format_label_short("result", lang): (
                        f"{s_info['class_counts']['result']:,} ({s_info['class_percentages']['result']:.1f}%)"
                    ),
                    t(lang, "col_avg_words"): f"{s_info['avg_word_length']:.1f}",
                }
            )
        st.dataframe(pd.DataFrame(split_table_rows), width="stretch", hide_index=True)

        st.plotly_chart(
            build_dataset_distribution_chart(stats_data, lang),
            width="stretch",
            config={"displayModeBar": False},
        )

        fig_dist = FIGURES_DIR / "class_distribution.png"
        if fig_dist.exists():
            with st.expander(f"🖼️ {t(lang, 'fig_caption_dist')}"):
                st.image(str(fig_dist), caption=t(lang, "fig_caption_dist"), width="stretch")

    st.markdown(f"#### {t(lang, 'about_method_title')}")
    st.markdown(t(lang, "about_method_body"))

    st.markdown(f"#### {t(lang, 'about_stack_title')}")
    stack_rows = [
        {"Component": "Dataset / Veri Kümesi", "Technology": "HuggingFace datasets (`allenai/scicite` — 10,969 sentences)"},
        {"Component": "Baseline Model", "Technology": "scikit-learn (`DummyClassifier(strategy='most_frequent')`)"},
        {"Component": "Classification Pipeline", "Technology": "scikit-learn (`TfidfVectorizer(max_features=10000, ngram_range=(1,2), sublinear_tf=True)` + `LogisticRegression(class_weight='balanced')`)"},
        {"Component": "Model Serialization", "Technology": "`joblib` (`models/tfidf_lr.joblib`)"},
        {"Component": "Visualization & Web UI", "Technology": "Streamlit + Plotly + Matplotlib / Seaborn (300 DPI)"},
    ]
    st.dataframe(pd.DataFrame(stack_rows), width="stretch", hide_index=True)

    st.markdown(f"#### {t(lang, 'about_limits_title')}")
    st.markdown(t(lang, "about_limits_body"))
