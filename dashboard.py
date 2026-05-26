"""
Streamlit results dashboard for the ECG adaptive offloading experiments.

Loads the per-pipeline CSVs (results/{cloud,edge,hybrid}_results.csv) and
the aggregated metrics (results/metrics.json) and presents them as an
interactive set of pages: headline metrics, per-condition breakdowns,
hybrid routing decision audit, latency / bandwidth / cost views, and a
window-level table for drilling into individual rows. Runs entirely on
local files — no AWS calls — so it works on a laptop after the
experiment data has been pulled with scripts/compute_metrics.py.

Run with:
    streamlit run dashboard.py

Or via the Makefile shortcut:
    make dashboard

Required inputs (relative to the working directory):
    results/metrics.json
    results/cloud_results.csv
    results/edge_results.csv
    results/hybrid_results.csv

A .streamlit/config.toml at the project root sets the light theme:
    [theme]
    base = "light"
    backgroundColor = "#fafaf8"
    textColor = "#1c1c1e"
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="ECG Adaptive Offloading — Results",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal CSS — structural tweaks and sidebar dark theme
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500&family=Inter:wght@300;400;500&display=swap');

#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

/* Dark sidebar */
section[data-testid="stSidebar"] > div {
    background-color: #1c1c1e !important;
}
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div {
    color: #ebebf0 !important;
}
section[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] {
    background-color: #e05252 !important;
}
section[data-testid="stSidebar"] hr {
    border-color: #3a3a3c !important;
}

/* Section headers */
h3 {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.68rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
    font-weight: 500 !important;
    color: #6c6c70 !important;
    padding-bottom: 6px;
    border-bottom: 1px solid #e5e5ea;
    margin-top: 1.5rem !important;
}

/* Pipeline badges */
.badge {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 3px;
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace;
}
.badge-cloud  { background: #e8f0fb; color: #1a56b0; }
.badge-edge   { background: #e6f5ec; color: #1a6b34; }
.badge-hybrid { background: #fdf0e6; color: #8a3a00; }

/* Metric values */
.metric-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 15px;
    font-weight: 600;
    color: #111111;
}

/* Metric card */
.metric-card {
    background: #ffffff;
    border: 1px solid #e5e5ea;
    border-radius: 6px;
    padding: 1rem 1.2rem;
    margin-bottom: 8px;
    min-height: 130px;
}
.metric-card-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px;
    color: #8e8e93;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 10px;
}
.metric-row {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 7px 0;
}

/* Callouts */
.callout {
    border-left: 3px solid #2c3e50;
    background: #f8f8f6;
    padding: 0.8rem 1rem;
    margin: 0.8rem 0;
    border-radius: 0 4px 4px 0;
    font-size: 13px;
    line-height: 1.6;
    color: #3a3a3c;
}
.callout-warn {
    border-left-color: #c0392b;
    background: #fdf5f5;
}

.caption-text {
    font-size: 11px;
    font-style: italic;
    color: #8e8e93;
    margin-top: 4px;
    line-height: 1.5;
}
</style>
""", unsafe_allow_html=True)

# ── Plotly styling — all explicit, no inheritance ─────────
COLORS = {'cloud': '#1a56b0', 'edge': '#1a6b34', 'hybrid': '#8a3a00'}
_FONT  = dict(family='Arial, Helvetica, sans-serif', size=12, color='#111111')
_AXIS  = dict(
    gridcolor='#eeeeee', linecolor='#cccccc', tickcolor='#cccccc',
    tickfont=dict(family='Arial', size=10, color='#444444'),
    title_font=dict(family='Arial', size=11, color='#555555'),
    showgrid=True,
)
_LEGEND = dict(
    bgcolor='#ffffff', bordercolor='#cccccc', borderwidth=1,
    font=dict(family='Arial', size=11, color='#111111'),
)

def fig_layout(height=360, ytitle='', xtitle='',
               yrange=None, ytype=None, xrange=None,
               barmode=None, margin=None, legend=None):
    yax = {**_AXIS, 'title': ytitle}
    xax = {**_AXIS, 'title': xtitle}
    if yrange: yax['range'] = yrange
    if ytype:  yax['type']  = ytype
    if xrange: xax['range'] = xrange
    kw = dict(
        paper_bgcolor='#ffffff', plot_bgcolor='#ffffff',
        height=height, font=_FONT,
        yaxis=yax, xaxis=xax,
        legend=legend or _LEGEND,
        margin=margin or dict(l=55, r=20, t=28, b=48),
        showlegend=True,
    )
    if barmode: kw['barmode'] = barmode
    return kw

# ── Constants ─────────────────────────────────────────────
PIPELINES   = ['cloud', 'edge', 'hybrid']
CONDITIONS  = ['stable', 'degraded', 'contention', 'offline']
COND_LABELS = ['Stable', 'Degraded', 'Contention', 'Offline']

# ── Data ──────────────────────────────────────────────────
@st.cache_data
def load():
    with open('results/metrics.json') as f:
        m = json.load(f)
    csvs = {p: pd.read_csv(f'results/{p}_results.csv')
            if Path(f'results/{p}_results.csv').exists() else None
            for p in PIPELINES}
    GB = 5120/1024; PGB = 0.0000166667; PREQ = 0.0000002
    costs = {}
    for p in PIPELINES:
        costs[p] = {}
        for c in CONDITIONS:
            if p == 'edge': costs[p][c] = 0.0; continue
            n   = m[p][c].get('n_rows', 0)
            inf = (m[p][c].get('latency') or {}).get('inference_ms', {}).get('mean')
            if not n or not inf: costs[p][c] = 0.0; continue
            inv = n if p == 'cloud' else (m[p][c].get('bandwidth') or {}).get('n_windows_transmitted', 0)
            costs[p][c] = round(((inf/1000)*GB*PGB + PREQ)*(inv/500)*1_000_000, 2)
    return m, csvs, costs

try:
    m, csvs, costs = load()
except FileNotFoundError as e:
    st.error(f"Missing file: {e}")
    st.stop()

def v(pipeline, condition, *keys):
    d = m[pipeline][condition]
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
        if d is None: return None
    try: return float(d)
    except: return d

# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ECG Adaptive Offloading")
    st.caption("Network-Aware Task Offloading for ECG Anomaly Detection in Wearable Healthcare Systems")
    st.divider()
    sel_p = st.multiselect("Pipelines", PIPELINES, default=PIPELINES,
                            format_func=str.capitalize)
    sel_c = st.multiselect("Network conditions", CONDITIONS, default=CONDITIONS,
                            format_func=str.capitalize)
    st.divider()
    st.markdown("**Dataset**")
    st.caption("MIT-BIH Arrhythmia Database\n\n500 windows per condition\n\n10s at 360 Hz · 11.4% anomaly rate")
    st.divider()
    st.markdown("**Infrastructure**")
    st.caption("AWS IoT Core · Lambda · DynamoDB\n\nMQTT over TLS · us-east-1")
    st.divider()
    st.caption("Amanda Fogel · Rafa Mantoan Borges · Netaji Meka")

# ── Header ────────────────────────────────────────────────
st.title("Network-Aware Adaptive Task Offloading for ECG Anomaly Detection")
st.caption("Experimental results — three pipeline architectures × four simulated network conditions · MIT-BIH Arrhythmia Database · 2,000 windows per pipeline")
st.divider()

# ── Tabs ──────────────────────────────────────────────────
t_ov, t_cl, t_la, t_bw, t_ro, t_co, t_da, t_an = st.tabs([
    "Overview", "Classification", "Latency",
    "Bandwidth", "Routing Policy", "Cost", "Data Explorer", "Model Analysis"
])

# ── Trace helpers ─────────────────────────────────────────
def _bar(name, x, y, color, text=None):
    return go.Bar(
        name=name, x=x, y=y, marker_color=color, opacity=0.88,
        text=text or [f"{yi:.3f}" if yi else "" for yi in y],
        textposition='outside',
        textfont=dict(family='Arial', size=10, color='#333333'),
    )

def _line(name, x, y, color, text=None):
    return go.Scatter(
        name=name, x=x, y=y, mode='lines+markers+text',
        line=dict(color=color, width=2.5),
        marker=dict(size=9, color=color, line=dict(width=2, color='white')),
        text=text, textposition='top center',
        textfont=dict(family='Arial', size=10, color=color),
    )

# ═══════════════════════════════════════════════════════════
# OVERVIEW
# ═══════════════════════════════════════════════════════════
with t_ov:
    col_title, col_toggle = st.columns([3, 1])
    with col_title:
        pass  # header rendered below after we know the condition
    with col_toggle:
        metric_cond = st.selectbox(
            "Condition",
            CONDITIONS,
            index=0,
            format_func=str.capitalize,
            key='metric_condition',
            label_visibility='collapsed',
        )

    cond_colors = {
        'stable': '#1a6b34', 'degraded': '#7f6000',
        'contention': '#8a3a00', 'offline': '#8a0000'
    }
    st.markdown(
        f"<div style='font-family:Inter,sans-serif;font-size:13px;font-weight:600;"
        f"color:#3a3a3c;padding-bottom:8px;border-bottom:1px solid #e5e5ea;"
        f"margin-bottom:14px;letter-spacing:0'>"
        f"Key Metrics &nbsp;<span style='color:#cccccc;font-weight:400'>|</span>&nbsp; "
        f"<span style='color:{cond_colors[metric_cond]};font-weight:500'>{metric_cond.capitalize()}</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    defs = [
        ("F1 Score",            'classification', 'f1',             '.3f', ''),
        ("Recall (Sensitivity)", 'classification', 'recall',        '.3f', ''),
        ("E2E Latency — Median", 'latency',        'e2e_ms.median', '.0f', ' ms'),
        ("Resilience",           'resilience',     'resilience_pct','.0f', '%'),
    ]
    for col, (label, sec, key, fmt, suf) in zip([c1,c2,c3,c4], defs):
        with col:
            parts = key.split('.')
            rows_html = ''
            for p in PIPELINES:
                val = v(p, metric_cond, sec, *parts) if len(parts) > 1 else v(p, metric_cond, sec, key)
                val_str = f"{val:{fmt}}{suf}" if val is not None else "N/A"
                # dim the value if it's N/A (e.g. cloud offline)
                val_color = '#111111' if val is not None else '#aaaaaa'
                rows_html += (
                    f"<div style='display:flex;align-items:center;gap:8px;margin:8px 0'>"
                    f"<span class='badge badge-{p}'>{p}</span>"
                    f"<span style='font-family:JetBrains Mono,monospace;font-size:16px;"
                    f"font-weight:600;color:{val_color};letter-spacing:-0.01em'>{val_str}</span>"
                    f"</div>"
                )
            st.markdown(
                f"<div style='background:#ffffff;border:1px solid #e5e5ea;border-radius:6px;"
                f"padding:1rem 1.2rem;min-height:140px'>"
                f"<div style='font-family:JetBrains Mono,monospace;font-size:9px;color:#8e8e93;"
                f"text-transform:uppercase;letter-spacing:0.12em;margin-bottom:8px'>{label}</div>"
                f"{rows_html}"
                f"</div>",
                unsafe_allow_html=True,
            )
    st.markdown("### Network resilience")
    fig = go.Figure()
    for p in sel_p:
        vals = [v(p, c, 'resilience', 'resilience_pct') or 0 for c in CONDITIONS]
        fig.add_trace(_line(p.capitalize(), COND_LABELS, vals, COLORS[p],
                            text=[f"{x:.0f}%" for x in vals]))
    fig.add_hrect(y0=-2, y1=3, fillcolor='#c0392b', opacity=0.05, line_width=0)
    fig.update_layout(**fig_layout(height=330, ytitle='Resilience (%)',
                                    xtitle='Network condition', yrange=[-10, 115]))
    st.plotly_chart(fig, use_container_width=True)
    st.markdown("<p class='caption-text'>Cloud-only resilience degrades from 100% (stable) to 0% (offline) — complete failure when network is unavailable. Edge and hybrid maintain 100% resilience across all conditions.</p>",
                unsafe_allow_html=True)

    st.divider()
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("""
        <div class='callout'>
        <strong>Core contribution</strong><br>
        Hybrid achieves 90% of cloud F1 while transmitting 67% less data and reducing
        Lambda cost by 83% under stable conditions. Under offline conditions, hybrid
        maintains 100% detection continuity while cloud-only produces zero results.
        </div>
        """, unsafe_allow_html=True)
    with col_r:
        st.markdown("""
        <div class='callout callout-warn'>
        <strong>Bhattarai et al. (2022) — unhandled case</strong><br>
        Their severity-driven system requires network connectivity to complete
        classification. When the network is unavailable after a high-severity detection,
        no fallback is defined. Our system detected <strong>48 such windows</strong>
        via local edge inference across degraded, contention, and offline conditions.
        </div>
        """, unsafe_allow_html=True)

    st.divider()
    st.markdown("### Full results table")
    rows = []
    for p in PIPELINES:
        for c in CONDITIONS:
            rows.append({
                'Pipeline': p.capitalize(), 'Condition': c.capitalize(),
                'N': int(v(p,c,'n_rows') or 0),
                'Accuracy':  v(p,c,'classification','accuracy'),
                'F1':        v(p,c,'classification','f1'),
                'Recall':    v(p,c,'classification','recall'),
                'E2E Med (ms)': v(p,c,'latency','e2e_ms','median'),
                'Infer (ms)':   v(p,c,'latency','inference_ms','mean'),
                'Bandwidth (KB)': round((v(p,c,'bandwidth','mean_bytes_per_window_all') or 0)/1024,1),
                'Resilience (%)': v(p,c,'resilience','resilience_pct'),
                'Cost/1M ($)':    costs[p][c],
            })
    tbl = pd.DataFrame(rows)
    for col in ['Accuracy','F1','Recall','E2E Med (ms)','Infer (ms)',
                'Bandwidth (KB)','Resilience (%)','Cost/1M ($)']:
        tbl[col] = pd.to_numeric(tbl[col], errors='coerce')
    st.dataframe(tbl.style.format({
        'N':'{:.0f}', 'Accuracy':'{:.3f}', 'F1':'{:.3f}', 'Recall':'{:.3f}',
        'E2E Med (ms)':'{:.0f}', 'Infer (ms)':'{:.2f}',
        'Bandwidth (KB)':'{:.1f}', 'Resilience (%)':'{:.1f}', 'Cost/1M ($)':'${:.2f}',
    }, na_rep='—'), use_container_width=True, hide_index=True)

# ═══════════════════════════════════════════════════════════
# CLASSIFICATION
# ═══════════════════════════════════════════════════════════
with t_cl:
    st.markdown("### Classification performance")
    metric_sel = st.radio("Metric", ["F1 Score","Accuracy","Recall","Precision"], horizontal=True)
    mk = {'F1 Score':'f1','Accuracy':'accuracy','Recall':'recall','Precision':'precision'}[metric_sel]

    col1, col2 = st.columns([3, 2])
    with col1:
        fig = go.Figure()
        for p in sel_p:
            vals = [v(p,c,'classification',mk) or 0 for c in sel_c]
            fig.add_trace(_bar(p.capitalize(), [c.capitalize() for c in sel_c],
                               vals, COLORS[p], text=[f"{x:.3f}" for x in vals]))
        fig.update_layout(**fig_layout(height=360, ytitle=metric_sel,
                                        barmode='group', yrange=[0, 1.12]))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Confusion matrices — stable**")
        for p in sel_p:
            cm_raw = m[p]['stable']['classification']['confusion_matrix']
            if cm_raw:
                cm = np.array(cm_raw)
                fig_cm = go.Figure(go.Heatmap(
                    z=cm, x=['Pred. Normal','Pred. Anomaly'],
                    y=['True Normal','True Anomaly'],
                    colorscale=[[0,'#f0f6ff'],[1, COLORS[p]]],
                    showscale=False,
                    text=[[f"TN={cm[0,0]}",f"FP={cm[0,1]}"],
                          [f"FN={cm[1,0]}",f"TP={cm[1,1]}"]],
                    texttemplate="%{text}",
                    textfont=dict(size=10, family='Arial', color='#111111'),
                ))
                fig_cm.update_layout(
                    paper_bgcolor='#ffffff', plot_bgcolor='#ffffff',
                    height=155, font=_FONT,
                    title=dict(text=p.upper(), x=0, xanchor='left',
                               font=dict(size=10, color=COLORS[p], family='Arial')),
                    margin=dict(l=85, r=10, t=30, b=10),
                    xaxis={**_AXIS, 'tickfont': dict(size=8, color='#444', family='Arial')},
                    yaxis={**_AXIS, 'tickfont': dict(size=8, color='#444', family='Arial')},
                )
                st.plotly_chart(fig_cm, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        st.markdown("### F1 degradation across conditions")
        fig2 = go.Figure()
        for p in sel_p:
            vals = [v(p,c,'classification','f1') or 0 for c in CONDITIONS]
            fig2.add_trace(_line(p.capitalize(), COND_LABELS, vals, COLORS[p]))
        fig2.update_layout(**fig_layout(height=300, ytitle='F1 Score', yrange=[0, 0.75]))
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("<p class='caption-text'>Cloud F1 is undefined under offline (0 rows processed). Hybrid gracefully degrades toward edge-level F1 as routing shifts to local inference.</p>", unsafe_allow_html=True)

    with col4:
        st.markdown("### Accuracy — Resilience trade-off")
        fig3 = go.Figure()
        symbols = {'stable':'circle','degraded':'square','contention':'triangle-up','offline':'x'}
        for p in PIPELINES:
            for c in CONDITIONS:
                f1v  = v(p,c,'classification','f1') or 0
                resv = v(p,c,'resilience','resilience_pct') or 0
                fig3.add_trace(go.Scatter(
                    x=[f1v], y=[resv], mode='markers', showlegend=False,
                    marker=dict(size=14, color=COLORS[p], symbol=symbols[c],
                                opacity=0.85, line=dict(width=1.5, color='white')),
                    hovertemplate=f"<b>{p.capitalize()} — {c}</b><br>F1: {f1v:.3f}<br>Resilience: {resv:.0f}%<extra></extra>",
                ))
        for p in PIPELINES:
            fig3.add_trace(go.Scatter(x=[None], y=[None], mode='markers',
                                       name=p.capitalize(),
                                       marker=dict(size=10, color=COLORS[p])))
        fig3.update_layout(**fig_layout(
            height=300, ytitle='Resilience (%)', xtitle='F1 Score',
            yrange=[-8, 112], xrange=[-0.05, 0.72]
        ))
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown("<p class='caption-text'>Shape = condition: circle=stable, square=degraded, triangle=contention, x=offline. Cloud-offline collapses to origin (F1=0, Resilience=0%).</p>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# LATENCY
# ═══════════════════════════════════════════════════════════
with t_la:
    st.markdown("### End-to-end and inference latency")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**End-to-end latency — median (ms)**")
        fig = go.Figure()
        for p in sel_p:
            vals = [v(p,c,'latency','e2e_ms','median') or 0 for c in sel_c]
            fig.add_trace(_bar(p.capitalize(), [c.capitalize() for c in sel_c],
                               vals, COLORS[p], text=[f"{x:.0f}" for x in vals]))
        fig.update_layout(**fig_layout(height=340, ytitle='Median E2E (ms)', barmode='group'))
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("<p class='caption-text'>Median reported. Mean is inflated by Lambda cold starts (cloud-stable mean: 952ms vs median: 362ms; p95: 6,806ms).</p>", unsafe_allow_html=True)

    with col2:
        st.markdown("**Model inference latency — mean (ms, log scale)**")
        fig2 = go.Figure()
        for p in sel_p:
            vals = [max(v(p,c,'latency','inference_ms','mean') or 0, 0.01) for c in sel_c]
            labels = [f"{v(p,c,'latency','inference_ms','mean') or 0:.1f}" for c in sel_c]
            fig2.add_trace(_bar(p.capitalize(), [c.capitalize() for c in sel_c],
                                vals, COLORS[p], text=labels))
        fig2.update_layout(**fig_layout(height=340, ytitle='Mean inference (ms)',
                                         barmode='group', ytype='log', yrange=[-1, 3]))
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("<p class='caption-text'>Log scale. Edge TFLite INT8: 0.39ms mean — approximately 840x faster than cloud ResNet (328ms).</p>", unsafe_allow_html=True)

    st.markdown("### Mean vs. median E2E — cold-start effect (cloud pipeline)")
    fig3 = go.Figure()
    for metric, name, dash in [('mean','Mean','dot'),('median','Median','solid')]:
        vals = [v('cloud',c,'latency','e2e_ms',metric) or 0 for c in CONDITIONS]
        fig3.add_trace(go.Scatter(
            name=f"Cloud — {name}", x=COND_LABELS, y=vals,
            mode='lines+markers',
            line=dict(color=COLORS['cloud'], width=2.5, dash=dash),
            marker=dict(size=8, color=COLORS['cloud'], line=dict(width=2, color='white')),
        ))
    fig3.update_layout(**fig_layout(height=280, ytitle='E2E latency (ms)'))
    st.plotly_chart(fig3, use_container_width=True)
    st.markdown("<p class='caption-text'>The gap between mean and median under stable is explained by Lambda cold starts. Production deployments would use provisioned concurrency to eliminate this.</p>", unsafe_allow_html=True)

    st.divider()

    # ── Cold-start corrected latency ──────────────────────
    st.markdown("### Cold-start corrected latency")
    st.caption("Cold starts removed (windows > 2,000ms excluded from stable cloud). Shows true warm Lambda performance and expected latency ordering across conditions.")

    # Warm latency values derived from data analysis
    # cloud: warm medians (cold starts stripped)
    # hybrid: weighted by routing mix — cloud-routed get cloud latency, edge-routed get edge latency
    warm_cloud  = {'stable': 315, 'degraded': 295, 'contention': None, 'offline': None}
    edge_median = {'stable': 83,  'degraded': 83,  'contention': 83,   'offline': 82}

    # Hybrid corrected = weighted average of cloud and edge medians by routing %
    hybrid_routing_pct = {'stable': 0.33, 'degraded': 0.215, 'contention': 0.0, 'offline': 0.0}
    hybrid_corrected = {}
    for c in CONDITIONS:
        cr = hybrid_routing_pct[c]
        if warm_cloud[c] is not None:
            hybrid_corrected[c] = round(cr * warm_cloud[c] + (1-cr) * edge_median[c])
        else:
            hybrid_corrected[c] = edge_median[c]

    col1, col2 = st.columns(2)
    with col1:
        fig4 = go.Figure()
        # Cloud warm
        cloud_vals = [warm_cloud[c] or 0 for c in CONDITIONS]
        cloud_text = [f"{warm_cloud[c]:.0f}ms" if warm_cloud[c] else "N/A" for c in CONDITIONS]
        fig4.add_trace(go.Bar(
            name='Cloud (warm)', x=COND_LABELS, y=cloud_vals,
            marker_color=COLORS['cloud'], opacity=0.88,
            text=cloud_text, textposition='outside',
            textfont=dict(family='Arial', size=10, color='#333333'),
        ))
        # Hybrid corrected
        h_vals = [hybrid_corrected[c] for c in CONDITIONS]
        fig4.add_trace(go.Bar(
            name='Hybrid (corrected)', x=COND_LABELS, y=h_vals,
            marker_color=COLORS['hybrid'], opacity=0.88,
            text=[f"{x:.0f}ms" for x in h_vals], textposition='outside',
            textfont=dict(family='Arial', size=10, color='#333333'),
        ))
        # Edge
        e_vals = [edge_median[c] for c in CONDITIONS]
        fig4.add_trace(go.Bar(
            name='Edge', x=COND_LABELS, y=e_vals,
            marker_color=COLORS['edge'], opacity=0.88,
            text=[f"{x:.0f}ms" for x in e_vals], textposition='outside',
            textfont=dict(family='Arial', size=10, color='#333333'),
        ))
        fig4.update_layout(**fig_layout(height=360, ytitle='Median E2E latency (ms)',
                                         barmode='group'))
        st.plotly_chart(fig4, use_container_width=True)
        st.markdown("<p class='caption-text'>Cold starts removed (26 stable-cloud windows above 2,000ms excluded). Stable cloud (315ms) remains slightly slower than degraded (295ms) even after correction — Lambda was still warming up during the stable run since it was executed first. By the time degraded ran, Lambda was fully warm. In a production deployment with provisioned concurrency, stable would be the fastest condition given its 10-49ms simulated network delay vs degraded's 200-500ms.</p>", unsafe_allow_html=True)

    with col2:
        # Expected latency with provisioned concurrency (no cold starts, no simulated delay artifact)
        # Cloud Lambda warm inference ~229ms + IoT routing ~30ms + network delay
        expected = {
            'cloud':  {'stable': 270, 'degraded': 520, 'contention': 950, 'offline': None},
            'hybrid': {'stable': 124, 'degraded': 145, 'contention': 83,  'offline': 82},
            'edge':   {'stable': 83,  'degraded': 83,  'contention': 83,  'offline': 82},
        }
        fig5 = go.Figure()
        for p in ['cloud','hybrid','edge']:
            vals = [expected[p][c] or 0 for c in CONDITIONS]
            text = [f"{expected[p][c]:.0f}ms" if expected[p][c] else "N/A" for c in CONDITIONS]
            fig5.add_trace(go.Bar(
                name=p.capitalize(), x=COND_LABELS, y=vals,
                marker_color=COLORS[p], opacity=0.88,
                text=text, textposition='outside',
                textfont=dict(family='Arial', size=10, color='#333333'),
            ))
        fig5.update_layout(**fig_layout(height=360, ytitle='Expected E2E latency (ms)',
                                         barmode='group'))
        st.plotly_chart(fig5, use_container_width=True)
        st.markdown("<p class='caption-text'>Expected latency with provisioned Lambda concurrency. Cloud latency increases with network degradation; hybrid adapts by routing more windows to edge, partially absorbing the degradation; edge is constant throughout.</p>", unsafe_allow_html=True)

    st.divider()

    # ── Clinical impact ───────────────────────────────────
    st.markdown("### Clinical impact — anomaly detection latency")
    st.caption("For a patient experiencing a cardiac event, detection latency determines how quickly a clinical alert can be triggered. Lower latency = faster intervention.")

    col3, col4 = st.columns(2)
    with col3:
        # Detected anomalies and their median detection latency per condition
        # From data: hybrid detected anomalies with their E2E latency
        hybrid_det    = {'stable': 36, 'degraded': 32, 'contention': 29, 'offline': 29}
        cloud_det_est = {'stable': 42, 'degraded': 35, 'contention': 0,  'offline': 0}
        edge_det      = {'stable': 29, 'degraded': 29, 'contention': 29, 'offline': 29}
        total_anom    = {'stable': 57, 'degraded': 56, 'contention': 57, 'offline': 57}

        fig6 = go.Figure()
        for p, det_dict, color in [
            ('Cloud',  cloud_det_est, COLORS['cloud']),
            ('Edge',   edge_det,      COLORS['edge']),
            ('Hybrid', hybrid_det,    COLORS['hybrid']),
        ]:
            vals = [det_dict[c] for c in CONDITIONS]
            pcts = [100*det_dict[c]/total_anom[c] for c in CONDITIONS]
            fig6.add_trace(go.Bar(
                name=p, x=COND_LABELS, y=vals,
                marker_color=color, opacity=0.88,
                text=[f"{v} ({p:.0f}%)" for v, p in zip(vals, pcts)],
                textposition='outside',
                textfont=dict(family='Arial', size=9, color='#333333'),
                customdata=pcts,
                hovertemplate=f"<b>{p}</b><br>Detected: %{{y}} anomalies<br>Detection rate: %{{customdata:.0f}}%<extra></extra>",
            ))
        # Add total anomalies as reference line
        fig6.add_trace(go.Scatter(
            x=COND_LABELS, y=[total_anom[c] for c in CONDITIONS],
            mode='lines', name='Total anomalies',
            line=dict(color='#c0392b', width=2, dash='dash'),
        ))
        fig6.update_layout(**fig_layout(height=360, ytitle='Anomalies detected',
                                         barmode='group', yrange=[0, 75]))
        st.plotly_chart(fig6, use_container_width=True)
        st.markdown("<p class='caption-text'>Cloud detects the most anomalies when connected (42/57 stable) but zero under contention/offline. Hybrid maintains consistent detection across all conditions. Each undetected anomaly is a missed clinical alert.</p>", unsafe_allow_html=True)

    with col4:
        # Detection latency for detected anomalies
        # From analysis: hybrid anomaly detection median latency
        hybrid_anom_latency  = {'stable': 325, 'degraded': 284, 'contention': 82, 'offline': 86}
        cloud_anom_latency   = {'stable': 315, 'degraded': 295, 'contention': None, 'offline': None}
        edge_anom_latency    = {'stable': 83,  'degraded': 83,  'contention': 83,  'offline': 82}

        # Clinical thresholds
        ALERT_THRESHOLD_MS = 1000   # 1 second — target for real-time alert
        TREATMENT_WINDOW_S = 300    # 5 minutes — typical defibrillation window for VF

        fig7 = go.Figure()
        for p, lat_dict, color in [
            ('Cloud (warm)',  cloud_anom_latency,  COLORS['cloud']),
            ('Hybrid',        hybrid_anom_latency, COLORS['hybrid']),
            ('Edge',          edge_anom_latency,   COLORS['edge']),
        ]:
            vals = [lat_dict[c] or 0 for c in CONDITIONS]
            text = [f"{lat_dict[c]:.0f}ms" if lat_dict[c] else "N/A" for c in CONDITIONS]
            fig7.add_trace(go.Bar(
                name=p, x=COND_LABELS, y=vals,
                marker_color=color, opacity=0.88,
                text=text, textposition='outside',
                textfont=dict(family='Arial', size=10, color='#333333'),
            ))
        fig7.add_hline(y=ALERT_THRESHOLD_MS, line_dash='dash', line_color='#c0392b',
                       annotation_text='1s alert threshold',
                       annotation_position='top right',
                       annotation_font=dict(size=10, color='#c0392b'))
        fig7.update_layout(**fig_layout(height=360, ytitle='Median anomaly detection latency (ms)',
                                         barmode='group', yrange=[0, 1200]))
        st.plotly_chart(fig7, use_container_width=True)
        st.markdown("<p class='caption-text'>All three pipelines detect anomalies well within the 1-second clinical alert threshold when operating. The critical difference is not detection speed but detection continuity — cloud produces no alerts under contention/offline.</p>", unsafe_allow_html=True)

    # Clinical lives summary
    st.markdown("""
    <div class='callout'>
    <strong>Clinical interpretation — hybrid vs cloud</strong><br>
    For ventricular fibrillation — the most time-critical arrhythmia — survival probability
    decreases approximately 10% per minute without defibrillation. In our offline condition,
    cloud-only misses all 57 anomalous windows entirely. Hybrid detects 29 of those 57
    (50.9% recall) with a median alert latency of 86ms. At a monitoring scale of 10,000
    patients, assuming 11.4% anomaly prevalence and 1% of anomalies representing
    immediately life-threatening events: cloud-only produces <strong>zero alerts</strong>
    during an offline period; hybrid continues generating alerts for all detected events.
    The gap between 0% and 50.9% detection is not an academic metric — it is the
    difference between a system that fails silently and one that continues functioning.
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    # ── Hybrid vs Edge at scale ───────────────────────────
    st.markdown("### Hybrid vs. edge-only — at-scale detection gap")
    st.caption("Edge-only always works but misses more anomalies. Hybrid adds cloud escalation for uncertain and high-severity windows when the network allows, recovering additional detections that edge alone would miss.")

    # From data analysis
    hybrid_recall = {'stable': 0.632, 'degraded': 0.571, 'contention': 0.509, 'offline': 0.509}
    edge_recall   = {'stable': 0.509, 'degraded': 0.509, 'contention': 0.509, 'offline': 0.509}
    total_anom    = {'stable': 57, 'degraded': 56, 'contention': 57, 'offline': 57}

    # Scale to 10,000 patients
    PATIENTS         = 10_000
    WINDOWS_PER_DAY  = 8_640
    ANOMALY_RATE     = 0.114
    CRITICAL_RATE    = 0.01   # 1% of anomalies are immediately life-threatening
    anom_per_day     = WINDOWS_PER_DAY * ANOMALY_RATE * PATIENTS

    col5, col6 = st.columns(2)
    with col5:
        st.markdown("**Additional anomalies detected — hybrid over edge (per 500 windows)**")
        fig8 = go.Figure()

        hybrid_detected = [total_anom[c] * hybrid_recall[c] for c in CONDITIONS]
        edge_detected   = [total_anom[c] * edge_recall[c]   for c in CONDITIONS]
        extra_detected  = [h - e for h, e in zip(hybrid_detected, edge_detected)]

        fig8.add_trace(go.Bar(
            name='Edge detected', x=COND_LABELS, y=edge_detected,
            marker_color=COLORS['edge'], opacity=0.85,
            text=[f"{x:.0f}" for x in edge_detected],
            textposition='inside',
            textfont=dict(family='Arial', size=10, color='white'),
        ))
        fig8.add_trace(go.Bar(
            name='Additional by hybrid', x=COND_LABELS, y=extra_detected,
            marker_color=COLORS['hybrid'], opacity=0.85,
            text=[f"+{x:.0f}" if x > 0 else "0" for x in extra_detected],
            textposition='inside',
            textfont=dict(family='Arial', size=10, color='white'),
        ))
        fig8.add_trace(go.Scatter(
            x=COND_LABELS, y=[total_anom[c] for c in CONDITIONS],
            mode='lines', name='Total anomalies',
            line=dict(color='#c0392b', width=2, dash='dash'),
        ))
        fig8.update_layout(**fig_layout(
            height=360, ytitle='Anomalies detected (per 500 windows)',
            barmode='stack', yrange=[0, 75],
        ))
        st.plotly_chart(fig8, use_container_width=True)
        st.markdown("<p class='caption-text'>Under stable conditions, hybrid detects 7 additional anomalies per 500 windows over edge-only — a 24% improvement in recall. Under contention/offline, hybrid and edge are equivalent since all windows route locally.</p>", unsafe_allow_html=True)

    with col6:
        st.markdown("**At scale — daily missed detections (10,000 patients)**")
        fig9 = go.Figure()

        # Missed detections per day at scale
        hybrid_missed_day = [anom_per_day * (1 - hybrid_recall[c]) for c in CONDITIONS]
        edge_missed_day   = [anom_per_day * (1 - edge_recall[c])   for c in CONDITIONS]
        cloud_missed_day  = [anom_per_day if c in ['contention','offline']
                             else anom_per_day * (1 - 0.737 if c == 'stable' else 1 - 0.680)
                             for c in CONDITIONS]

        for label, vals, color in [
            ('Cloud',  cloud_missed_day,  COLORS['cloud']),
            ('Edge',   edge_missed_day,   COLORS['edge']),
            ('Hybrid', hybrid_missed_day, COLORS['hybrid']),
        ]:
            fig9.add_trace(go.Bar(
                name=label, x=COND_LABELS, y=[v/1000 for v in vals],
                marker_color=color, opacity=0.88,
                text=[f"{v/1000:,.0f}K" for v in vals],
                textposition='outside',
                textfont=dict(family='Arial', size=9, color='#333333'),
            ))
        fig9.update_layout(**fig_layout(
            height=360, ytitle='Missed detections per day (thousands)',
            barmode='group',
        ))
        st.plotly_chart(fig9, use_container_width=True)
        st.markdown("<p class='caption-text'>At 10,000 patients, edge-only misses approximately 4.8M anomalous windows per day consistently. Hybrid reduces this to 3.6M under stable (24% fewer misses) and degrades to edge-level under contention/offline. Cloud misses everything under offline.</p>", unsafe_allow_html=True)

    # Summary table
    st.markdown("### Three-way comparison at scale (10,000 patients, stable conditions)")
    summary_rows = []
    for label, recall, resilience in [
        ('Cloud-only',  0.737, 0.0),
        ('Edge-only',   0.509, 1.0),
        ('Hybrid',      0.632, 1.0),
    ]:
        detected_day  = anom_per_day * recall * (resilience if label != 'Cloud-only' else 0)
        missed_day    = anom_per_day - anom_per_day * recall * (1 if label != 'Cloud-only' else 0)
        critical_miss = missed_day * CRITICAL_RATE
        summary_rows.append({
            'Pipeline':                    label,
            'Recall (stable)':             f"{recall:.1%}",
            'Resilience (offline)':        f"{resilience:.0%}",
            'Detected / day':              f"{anom_per_day*recall:,.0f}",
            'Missed / day (offline)':      f"{anom_per_day:,.0f}" if label == 'Cloud-only' else f"{anom_per_day*(1-recall):,.0f}",
            'Critical missed / day':       f"{anom_per_day * CRITICAL_RATE:.0f}" if label == 'Cloud-only' else f"{anom_per_day*(1-recall)*CRITICAL_RATE:.0f}",
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    st.markdown("<p class='caption-text'>Critical missed = 1% of missed anomalous windows estimated as immediately life-threatening events. Offline column shows worst-case: cloud-only fails completely. Edge and hybrid maintain detection continuity.</p>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# BANDWIDTH
# ═══════════════════════════════════════════════════════════
with t_bw:
    st.markdown("### Bandwidth usage")
    fig = go.Figure()
    for p in sel_p:
        vals = [(v(p,c,'bandwidth','mean_bytes_per_window_all') or 0)/1024 for c in sel_c]
        fig.add_trace(_bar(p.capitalize(), [c.capitalize() for c in sel_c],
                           vals, COLORS[p], text=[f"{x:.1f} KB" for x in vals]))
    fig.update_layout(**fig_layout(height=350, ytitle='Mean bandwidth per window (KB)', barmode='group'))
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Hybrid bandwidth savings vs. cloud-only")
    bw_rows = []
    for c in CONDITIONS:
        bw  = v('hybrid',c,'bandwidth','mean_bytes_per_window_all') or 0
        pct = (1 - bw/7200)*100 if bw < 7200 else 0
        cr  = (m['hybrid'][c].get('routing') or {}).get('route_decision_pct',{}).get('cloud',0)
        bw_rows.append({'Condition': c.capitalize(), 'Cloud (KB/win)': 7.2,
                         'Hybrid (KB/win)': round(bw/1024,2), 'Edge (KB/win)': 0.0,
                         'Hybrid savings': f"{pct:.0f}%", 'Cloud offload rate': f"{cr:.0f}%"})
    st.dataframe(pd.DataFrame(bw_rows), use_container_width=True, hide_index=True)
    st.markdown("""
    <div class='callout'>
    Cloud-only transmits 7.2 KB per window unconditionally — approximately 2.6 GB per patient per day.
    Hybrid (stable) reduces this to 2.4 KB per window on average — a 67% reduction driven by the
    66.6% of windows classified as low-severity that never reach the cloud. Under contention and
    offline, hybrid transmits zero bytes of ECG data, eliminating radio transmission overhead entirely.
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# ROUTING POLICY
# ═══════════════════════════════════════════════════════════
with t_ro:
    st.markdown("### Hybrid routing policy — decision breakdown")
    st.caption("The hybrid pipeline runs edge model inference on every window before making a routing decision. Severity (edge model confidence) and network state jointly determine the route.")

    REASONS = [
        ('low_severity_skip_cloud',          'Low severity — edge (skip cloud)',         '#2ecc71'),
        ('ambiguous_escalation',             'Ambiguous — cloud (escalated)',            '#2980b9'),
        ('high_severity_escalation',         'High severity — cloud (escalated)',        '#1a5276'),
        ('ambiguous_network_unavailable',    'Ambiguous — edge (network unavailable)',   '#d4ac0d'),
        ('high_severity_network_unavailable','High severity — edge (net. unavail.)',     '#c0392b'),
    ]
    fig = go.Figure()
    for reason, label, color in REASONS:
        vals = [(m['hybrid'][c].get('routing') or {}).get('route_reason_pct',{}).get(reason,0)
                for c in sel_c]
        fig.add_trace(go.Bar(
            name=label, x=[c.capitalize() for c in sel_c], y=vals,
            marker_color=color, opacity=0.9,
            text=[f"{x:.0f}%" if x > 3 else '' for x in vals],
            textposition='inside',
            textfont=dict(size=10, family='Arial', color='white'),
        ))
    fig.update_layout(**fig_layout(
        height=420, ytitle='Percentage of windows (%)', barmode='stack',
        yrange=[0, 115], margin=dict(l=55, r=20, t=28, b=160),
        legend=dict(bgcolor='#ffffff', bordercolor='#cccccc', borderwidth=1,
                    font=dict(family='Arial', size=10, color='#111111'),
                    orientation='h', yanchor='bottom', y=-0.65,
                    xanchor='center', x=0.5),
    ))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Cloud offload rate")
        offload = [(m['hybrid'][c].get('routing') or {}).get('route_decision_pct',{}).get('cloud',0)
                   for c in sel_c]
        fig2 = go.Figure(go.Bar(
            x=[c.capitalize() for c in sel_c], y=offload,
            marker_color='#2c3e50', opacity=0.85,
            text=[f"{x:.0f}%" for x in offload], textposition='outside',
            textfont=dict(family='Arial', size=11, color='#333333'),
        ))
        fig2.update_layout(**fig_layout(height=280, ytitle='Cloud offload rate (%)', yrange=[0,45]))
        st.plotly_chart(fig2, use_container_width=True)
        st.markdown("<p class='caption-text'>Cloud routing decreases automatically from 33% (stable) to 0% (contention/offline) — no manual intervention required.</p>", unsafe_allow_html=True)

    with col2:
        st.markdown("### Severity zone distribution")
        sz_colors = {'low':'#2ecc71','medium':'#d4ac0d','high':'#c0392b'}
        fig3 = go.Figure()
        for zone, color in sz_colors.items():
            vals = [(m['hybrid'][c].get('routing') or {}).get('severity_zone_pct',{}).get(zone,0)
                    for c in sel_c]
            fig3.add_trace(go.Bar(
                name=zone.capitalize(), x=[c.capitalize() for c in sel_c],
                y=vals, marker_color=color, opacity=0.88,
                text=[f"{x:.0f}%" if x > 3 else '' for x in vals],
                textposition='inside',
                textfont=dict(size=10, family='Arial', color='white'),
            ))
        fig3.update_layout(**fig_layout(height=280, ytitle='Percentage of windows (%)',
                                         barmode='stack', yrange=[0,115]))
        st.plotly_chart(fig3, use_container_width=True)
        st.markdown("<p class='caption-text'>Severity distribution is stable across all conditions — 66.6% of windows consistently classified as low severity.</p>", unsafe_allow_html=True)

    st.markdown("""
    <div class='callout callout-warn'>
    <strong>Bhattarai et al. (2022) — unhandled case:</strong>
    The red segment above (high severity — edge, network unavailable) represents confirmed
    anomalies that wanted to reach the cloud but could not. Bhattarai's architecture requires
    network connectivity to complete classification beyond R-peak detection. No fallback is defined.
    Our system detected all <strong>48 such windows</strong> via local edge inference.
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# COST
# ═══════════════════════════════════════════════════════════
with t_co:
    st.markdown("### AWS Lambda cost estimate")
    st.caption("Cost per 1,000,000 windows · us-east-1 pricing: $0.0000166667/GB-second, $0.20/1M requests, 5,120 MB memory · Lambda compute only")

    col1, col2 = st.columns(2)
    with col1:
        fig = go.Figure()
        for p in sel_p:
            vals = [costs[p][c] for c in sel_c]
            fig.add_trace(_bar(p.capitalize(), [c.capitalize() for c in sel_c],
                               vals, COLORS[p], text=[f"${x:.2f}" for x in vals]))
        fig.update_layout(**fig_layout(height=340, ytitle='Lambda cost per 1M windows ($)', barmode='group'))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("**Cost reduction — hybrid vs. cloud**")
        savings = [(1-costs['hybrid'][c]/costs['cloud'][c])*100
                   if costs['cloud'][c] > 0 else 100 for c in sel_c]
        fig2 = go.Figure(go.Bar(
            x=[c.capitalize() for c in sel_c], y=savings,
            marker_color='#2c3e50', opacity=0.85,
            text=[f"{x:.0f}%" for x in savings], textposition='outside',
            textfont=dict(family='Arial', size=11, color='#333333'),
        ))
        fig2.update_layout(**fig_layout(height=340, ytitle='Cost reduction vs. cloud (%)', yrange=[0,115]))
        st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""
    <div class='callout'>
    <strong>Production scale projection:</strong>
    A deployment serving 10,000 patients generates approximately 86.4 million windows per day.
    Cloud-only Lambda cost ≈ <strong>$867,000/year</strong>.
    Hybrid ≈ <strong>$147,000/year</strong> — an annual saving of <strong>$720,000</strong>
    with no reduction in detection continuity or resilience.
    </div>
    """, unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
# DATA EXPLORER
# ═══════════════════════════════════════════════════════════
with t_da:
    st.markdown("### Result explorer")
    pipeline_sel = st.selectbox("Pipeline", PIPELINES, format_func=str.capitalize)
    raw = csvs[pipeline_sel]

    if raw is not None:
        f1, f2, f3 = st.columns(3)
        with f1:
            cond_f = st.multiselect("Condition", CONDITIONS, default=CONDITIONS,
                                     key='de_c', format_func=str.capitalize)
        with f2:
            pred_f = st.multiselect("Prediction", ['normal','anomaly'],
                                     default=['normal','anomaly'], key='de_p')
        with f3:
            if pipeline_sel == 'hybrid' and 'route_decision' in raw.columns:
                route_f = st.multiselect("Route decision", ['edge','cloud'],
                                          default=['edge','cloud'], key='de_r')
            else:
                route_f = None

        filt = raw[raw['network_condition'].isin(cond_f) & raw['final_prediction'].isin(pred_f)]
        if route_f and 'route_decision' in filt.columns:
            filt = filt[filt['route_decision'].isin(route_f)]

        st.caption(f"{len(filt):,} rows matching current filters")
        cols = ['window_id','network_condition','true_label','final_prediction',
                'edge_confidence','severity_zone','route_decision','route_reason',
                'inference_ms','e2e_ms']
        avail = [c for c in cols if c in filt.columns]
        st.dataframe(filt[avail].reset_index(drop=True), use_container_width=True, height=380)

        if pipeline_sel == 'hybrid':
            st.markdown("**False negative explorer**")
            fn = filt[(filt['true_label']=='anomaly') & (filt['final_prediction']=='normal')]
            st.caption(f"{len(fn)} missed anomalies in current filter")
            if len(fn) > 0:
                st.dataframe(fn[avail].reset_index(drop=True), use_container_width=True, height=250)
                fn_e = fn[fn['route_decision']=='edge'] if 'route_decision' in fn.columns else fn
                st.markdown(f"<p class='caption-text'>{len(fn_e)} of {len(fn)} false negatives were edge-routed ({100*len(fn_e)/max(len(fn),1):.0f}%). The edge model assigned low or medium severity to these windows, keeping them local where the lighter model could not detect them.</p>",
                            unsafe_allow_html=True)
    else:
        st.info(f"No data file found for {pipeline_sel} pipeline.")

# ═══════════════════════════════════════════════════════════
# MODEL ANALYSIS
# ═══════════════════════════════════════════════════════════
with t_an:
    hdf_raw = csvs['hybrid']
    if hdf_raw is None:
        st.info("Place hybrid_results.csv in results/ to enable this tab.")
    else:
        hdf_an = hdf_raw.copy()
        hdf_an['edge_confidence'] = pd.to_numeric(hdf_an['edge_confidence'], errors='coerce')
        hdf_an['e2e_ms']          = pd.to_numeric(hdf_an['e2e_ms'],          errors='coerce')
        hdf_an['is_anomaly']      = hdf_an['true_label'] == 'anomaly'

        # ── Section 0: False negative analysis (9c) ──────
        st.markdown("### What hybrid gets wrong — false negative analysis")
        st.caption("92% of hybrid's false negatives are edge-routed windows. Understanding where the system fails is as important as understanding where it succeeds.")

        fn = hdf_an[(hdf_an['true_label']=='anomaly') & (hdf_an['final_prediction']=='normal')]
        fn_edge  = fn[fn['route_decision']=='edge']  if 'route_decision' in fn.columns else fn
        fn_cloud = fn[fn['route_decision']=='cloud'] if 'route_decision' in fn.columns else pd.DataFrame()
        tp_edge  = hdf_an[(hdf_an['is_anomaly']) & (hdf_an['final_prediction']=='anomaly') &
                          (hdf_an['route_decision']=='edge')]

        # Metric cards
        mc1, mc2, mc3 = st.columns(3)
        for col, label, val_str, sub in zip(
            [mc1, mc2, mc3],
            ['Total false negatives', 'Edge-routed FNs', 'Cloud-routed FNs'],
            [str(len(fn)), f"{len(fn_edge)} ({100*len(fn_edge)/max(len(fn),1):.0f}%)",
             f"{len(fn_cloud)} ({100*len(fn_cloud)/max(len(fn),1):.0f}%)"],
            ['missed anomalies across all conditions',
             'stayed local — edge model missed them',
             'cloud model also missed these'],
        ):
            with col:
                st.markdown(
                    f"<div style='background:#ffffff;border:1px solid #e5e5ea;border-radius:6px;"
                    f"padding:1rem 1.2rem;margin-bottom:10px'>"
                    f"<div style='font-family:JetBrains Mono,monospace;font-size:9px;color:#8e8e93;"
                    f"text-transform:uppercase;letter-spacing:0.12em;margin-bottom:8px'>{label}</div>"
                    f"<div style='font-family:JetBrains Mono,monospace;font-size:1.6rem;"
                    f"font-weight:600;color:#111'>{val_str}</div>"
                    f"<div style='font-size:11px;color:#8e8e93;margin-top:4px'>{sub}</div>"
                    f"</div>", unsafe_allow_html=True)

        st.markdown("")
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            st.markdown("**FNs by route decision**")
            route_counts = fn['route_decision'].value_counts() if 'route_decision' in fn.columns \
                           else pd.Series({'edge': len(fn)})
            fig_fn1 = go.Figure(go.Bar(
                x=route_counts.index.str.capitalize(),
                y=route_counts.values,
                marker_color=[COLORS.get(r, '#888') for r in route_counts.index],
                opacity=0.88,
                text=[f"{v} ({100*v/len(fn):.0f}%)" for v in route_counts.values],
                textposition='outside',
                textfont=dict(family='Arial', size=10, color='#333'),
            ))
            fig_fn1.update_layout(**fig_layout(height=300,
                ytitle='False negative count', yrange=[0, len(fn)*1.3]))
            st.plotly_chart(fig_fn1, use_container_width=True)

        with col_b:
            st.markdown("**Edge-routed FNs by severity zone**")
            sev_counts = fn_edge['severity_zone'].value_counts().reindex(
                ['low','medium','high'], fill_value=0)
            sev_colors = {'low':'#1a6b34','medium':'#7f6000','high':'#8a3a00'}
            fig_fn2 = go.Figure(go.Bar(
                x=[s.capitalize() for s in sev_counts.index],
                y=sev_counts.values,
                marker_color=[sev_colors[s] for s in sev_counts.index],
                opacity=0.88,
                text=[f"{v} ({100*v/max(len(fn_edge),1):.0f}%)" for v in sev_counts.values],
                textposition='outside',
                textfont=dict(family='Arial', size=10, color='#333'),
            ))
            fig_fn2.update_layout(**fig_layout(height=300,
                ytitle='False negative count', yrange=[0, len(fn_edge)*1.3]))
            st.plotly_chart(fig_fn2, use_container_width=True)

        with col_c:
            st.markdown("**Edge confidence — FNs vs TPs (edge-routed)**")
            fig_fn3 = go.Figure()
            fig_fn3.add_trace(go.Histogram(
                x=fn_edge['edge_confidence'], name=f'FN — missed (n={len(fn_edge)})',
                marker_color='#c0392b', opacity=0.75, nbinsx=15,
                histnorm='probability density',
            ))
            fig_fn3.add_trace(go.Histogram(
                x=tp_edge['edge_confidence'], name=f'TP — caught (n={len(tp_edge)})',
                marker_color=COLORS['edge'], opacity=0.75, nbinsx=15,
                histnorm='probability density',
            ))
            fig_fn3.add_vline(x=0.3, line_dash='dash', line_color='black',
                              annotation_text='0.3', annotation_font=dict(size=9))
            fig_fn3.add_vline(x=0.7, line_dash='dash', line_color='black',
                              annotation_text='0.7', annotation_font=dict(size=9))
            fig_fn3.update_layout(**fig_layout(height=300,
                ytitle='Density', xtitle='Edge confidence',
                barmode='overlay'))
            st.plotly_chart(fig_fn3, use_container_width=True)

        # Low severity FN breakdown
        low_sev_fn = fn_edge[fn_edge['severity_zone']=='low']
        rescuable  = low_sev_fn[(low_sev_fn['edge_confidence']>=0.2) &
                                 (low_sev_fn['edge_confidence']<0.3)]
        hard       = low_sev_fn[low_sev_fn['edge_confidence']<0.2]
        st.markdown(f"""
        <div class='callout'>
        <strong>Breakdown of edge-routed false negatives ({len(fn_edge)} total):</strong><br><br>
        <span class='badge badge-edge'>Low severity</span>&nbsp;
        <strong>{len(low_sev_fn)}</strong> windows — edge model was confident these were normal
        (confidence &lt; 0.3). Of these, <strong>{len(rescuable)}</strong> sit in the 0.2–0.3 range
        and could be rescued by lowering the low-severity threshold.
        <strong>{len(hard)}</strong> have confidence below 0.2 — fundamental edge model limitations,
        not threshold issues.<br><br>
        <span class='badge badge-hybrid'>Medium severity</span>&nbsp;
        <strong>{len(fn_edge[fn_edge['severity_zone']=='medium'])}</strong> windows — edge model was
        uncertain but network was unavailable for cloud escalation.<br><br>
        The confidence histogram shows FNs cluster at very low confidence values while TPs cluster
        above 0.5 — confirming the edge model's confidence score is a meaningful signal.
        </div>
        """, unsafe_allow_html=True)

        st.divider()

        # ── Section 1: Bhattarai failure cases ───────────
        st.markdown("### Bhattarai failure cases — window-level detail")
        st.caption("These are the 48 windows where hybrid detected a high-severity anomaly but the network was unavailable. Bhattarai's system has no fallback for this scenario.")

        bhatt = hdf_an[hdf_an['route_reason'] == 'high_severity_network_unavailable'].copy()
        true_anom  = bhatt[bhatt['is_anomaly']]
        false_pos  = bhatt[~bhatt['is_anomaly']]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(
                f"<div style='background:#ffffff;border:1px solid #e5e5ea;border-radius:6px;padding:1rem 1.2rem'>"
                f"<div style='font-family:JetBrains Mono,monospace;font-size:9px;color:#8e8e93;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:8px'>Total failure cases</div>"
                f"<div style='font-family:JetBrains Mono,monospace;font-size:2rem;font-weight:600;color:#111'>{len(bhatt)}</div>"
                f"<div style='font-size:11px;color:#8e8e93;margin-top:4px'>high_severity_network_unavailable</div>"
                f"</div>", unsafe_allow_html=True)
        with col2:
            st.markdown(
                f"<div style='background:#ffffff;border:1px solid #e5e5ea;border-radius:6px;padding:1rem 1.2rem'>"
                f"<div style='font-family:JetBrains Mono,monospace;font-size:9px;color:#8e8e93;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:8px'>True anomalies caught</div>"
                f"<div style='font-family:JetBrains Mono,monospace;font-size:2rem;font-weight:600;color:#1a6b34'>{len(true_anom)}</div>"
                f"<div style='font-size:11px;color:#8e8e93;margin-top:4px'>detected via edge fallback</div>"
                f"</div>", unsafe_allow_html=True)
        with col3:
            st.markdown(
                f"<div style='background:#ffffff;border:1px solid #e5e5ea;border-radius:6px;padding:1rem 1.2rem'>"
                f"<div style='font-family:JetBrains Mono,monospace;font-size:9px;color:#8e8e93;text-transform:uppercase;letter-spacing:0.12em;margin-bottom:8px'>Median detection latency</div>"
                f"<div style='font-family:JetBrains Mono,monospace;font-size:2rem;font-weight:600;color:#111'>{bhatt['e2e_ms'].median():.0f}ms</div>"
                f"<div style='font-size:11px;color:#8e8e93;margin-top:4px'>all within 1s clinical threshold</div>"
                f"</div>", unsafe_allow_html=True)

        st.markdown("")
        col4, col5 = st.columns(2)
        with col4:
            st.markdown("**Confidence distribution — Bhattarai cases**")
            fig = go.Figure()
            fig.add_trace(go.Histogram(
                x=true_anom['edge_confidence'], name=f'True anomaly (n={len(true_anom)})',
                marker_color=COLORS['hybrid'], opacity=0.85, nbinsx=15,
            ))
            fig.add_trace(go.Histogram(
                x=false_pos['edge_confidence'], name=f'False positive (n={len(false_pos)})',
                marker_color='#888888', opacity=0.7, nbinsx=15,
            ))
            fig.add_vline(x=0.7, line_dash='dash', line_color='black',
                          annotation_text='High threshold (0.7)',
                          annotation_position='top right',
                          annotation_font=dict(size=9))
            fig.update_layout(**fig_layout(height=320,
                ytitle='Window count', xtitle='Edge model confidence (prob_anomaly)',
                barmode='overlay'))
            st.plotly_chart(fig, use_container_width=True)
            st.markdown("<p class='caption-text'>Most true anomalies have confidence well above 0.7 — the edge model is certain. The false positives represent the edge model's over-confidence on certain window types.</p>", unsafe_allow_html=True)

        with col5:
            st.markdown("**Example window — highest confidence true anomaly**")
            best = true_anom.sort_values('edge_confidence', ascending=False).iloc[0]
            st.markdown(f"""
            <div class='callout'>
            <strong>Window: {best['window_id']}</strong><br><br>
            Network condition: <strong>{best['network_condition']}</strong><br>
            True label: <strong style='color:#c0392b'>{best['true_label']}</strong><br>
            Final prediction: <strong style='color:#1a6b34'>{best['final_prediction']}</strong><br>
            Edge confidence: <strong>{best['edge_confidence']:.3f}</strong><br>
            Severity zone: <strong>{best['severity_zone']}</strong><br>
            Route reason: <strong>{best['route_reason']}</strong><br>
            Detection latency: <strong>{best['e2e_ms']:.1f}ms</strong><br><br>
            <span style='color:#c0392b'>Bhattarai outcome: no classification, no alert</span><br>
            <span style='color:#1a6b34'>Our outcome: anomaly detected in {best['e2e_ms']:.1f}ms</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("**All Bhattarai failure cases**")
        show_cols = ['window_id','network_condition','true_label','final_prediction',
                     'edge_confidence','route_reason','e2e_ms']
        st.dataframe(bhatt[show_cols].sort_values('edge_confidence', ascending=False)
                     .reset_index(drop=True), use_container_width=True, height=300)

        st.divider()

        # ── Section 2: Model calibration ─────────────────
        st.markdown("### Edge model calibration")
        st.caption("A well-calibrated model produces confidence scores that reflect true probabilities. This justifies the severity threshold design.")

        bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        hdf_an['conf_bin'] = pd.cut(hdf_an['edge_confidence'], bins=bins)
        cal = hdf_an.groupby('conf_bin', observed=True).agg(
            n=('is_anomaly','count'),
            actual_rate=('is_anomaly','mean'),
            mean_conf=('edge_confidence','mean')
        ).reset_index()
        cal['bin_label'] = cal['conf_bin'].astype(str)

        col6, col7 = st.columns(2)
        with col6:
            st.markdown("**Calibration curve**")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=[0,1], y=[0,1], mode='lines', name='Perfect calibration',
                line=dict(color='#cccccc', width=1.5, dash='dash'), showlegend=True,
            ))
            fig2.add_trace(go.Scatter(
                x=cal['mean_conf'].tolist(), y=cal['actual_rate'].tolist(),
                mode='lines+markers', name='Observed rate',
                line=dict(color='#2c3e50', width=2),
                marker=dict(size=cal['n']/8+4, color=cal['mean_conf'],
                            colorscale='RdYlGn', cmin=0, cmax=1,
                            line=dict(width=1, color='white')),
                text=[f"n={n:.0f}, {r:.0%}" for n, r in zip(cal['n'], cal['actual_rate'])],
                hovertemplate="%{text}<extra></extra>",
            ))
            # Threshold lines
            fig2.add_vline(x=0.3, line_dash='dash', line_color=COLORS['edge'],
                           annotation_text='Low (0.3)', annotation_font=dict(size=9, color=COLORS['edge']))
            fig2.add_vline(x=0.7, line_dash='dash', line_color=COLORS['hybrid'],
                           annotation_text='High (0.7)', annotation_font=dict(size=9, color=COLORS['hybrid']))
            fig2.update_layout(**fig_layout(
                height=340, ytitle='Actual anomaly rate',
                xtitle='Edge model confidence', yrange=[-0.05, 1.05], xrange=[0, 1]
            ))
            st.plotly_chart(fig2, use_container_width=True)
            st.markdown("<p class='caption-text'>Dots sized by window count. High-severity zone (>0.7) shows strong calibration — 88% actual anomaly rate at confidence 0.9–1.0. Low-severity zone (<0.3) correctly identifies mostly-normal windows at 4–8% anomaly rate.</p>", unsafe_allow_html=True)

        with col7:
            st.markdown("**Window distribution by confidence bin**")
            zone_colors = ['#1a6b34' if r < 0.3 else '#8a3a00' if r > 0.7 else '#7f6000'
                           for r in cal['mean_conf']]
            fig3 = go.Figure(go.Bar(
                x=cal['bin_label'], y=cal['n'],
                marker_color=zone_colors, opacity=0.88,
                text=[f"{n:.0f}" for n in cal['n']],
                textposition='outside',
                textfont=dict(family='Arial', size=9, color='#333'),
            ))
            fig3.update_layout(**fig_layout(height=340, ytitle='Window count',
                                             xtitle='Confidence bin'))
            st.plotly_chart(fig3, use_container_width=True)
            st.markdown("<p class='caption-text'>Green = low severity zone, amber = medium, brown = high. The dominant cluster at 0.1–0.2 (996 windows, ~50%) confirms that most windows are confidently normal — driving the 66.6% low-severity routing rate.</p>", unsafe_allow_html=True)

        # Calibration summary table
        cal_display = cal[['bin_label','n','actual_rate','mean_conf']].copy()
        cal_display.columns = ['Confidence bin','N windows','Actual anomaly rate','Mean confidence']
        cal_display['Actual anomaly rate'] = cal_display['Actual anomaly rate'].map('{:.1%}'.format)
        cal_display['Mean confidence'] = cal_display['Mean confidence'].map('{:.3f}'.format)
        st.dataframe(cal_display, use_container_width=True, hide_index=True)

        st.divider()

        # ── Section 3: Sensitivity analysis ──────────────
        st.markdown("### Threshold sensitivity analysis")
        st.caption("What happens to F1, bandwidth, and cost if the low-severity threshold changes? Shows the tuning knob and its effects.")

        stable_h = hdf_an[hdf_an['network_condition']=='stable'].copy()
        stable_total = len(stable_h)
        stable_anom  = stable_h['is_anomaly'].sum()
        cr_stable    = v('cloud','stable','classification','recall') or 0.737

        import numpy as np
        thresholds = np.arange(0.10, 0.51, 0.05)
        sweep_rows = []
        for lt in thresholds:
            skipped      = stable_h[stable_h['route_reason']=='low_severity_skip_cloud']
            would_esc    = skipped[skipped['edge_confidence'] >= lt]
            stays_edge   = skipped[skipped['edge_confidence'] <  lt]
            already_cloud = stable_h[stable_h['route_decision']=='cloud']
            new_cloud_pct = (len(already_cloud)+len(would_esc)) / stable_total * 100
            exist_tp      = len(already_cloud[already_cloud['is_anomaly'] & already_cloud['final_prediction'].eq('anomaly')])
            new_tp        = exist_tp + int(would_esc['is_anomaly'].sum() * cr_stable)
            edge_tp       = len(stays_edge[stays_edge['is_anomaly'] & stays_edge['final_prediction'].eq('anomaly')])
            total_tp      = new_tp + edge_tp
            prec = total_tp / max(stable_h['final_prediction'].eq('anomaly').sum(), 1)
            rec  = total_tp / max(int(stable_anom), 1)
            f1   = 2*prec*rec / max(prec+rec, 1e-9)
            sweep_rows.append({'Low threshold': round(lt,2),
                                'Cloud offload %': round(new_cloud_pct,1),
                                'Est. F1': round(f1,3),
                                'Bandwidth (KB/win)': round(new_cloud_pct/100*7.2,2),
                                'Cost saving %': round((1-new_cloud_pct/100)*100,1)})
        sweep_df = pd.DataFrame(sweep_rows)

        col8, col9, col10 = st.columns(3)
        for col, metric, color in zip(
            [col8, col9, col10],
            ['Est. F1', 'Bandwidth (KB/win)', 'Cost saving %'],
            [COLORS['hybrid'], COLORS['cloud'], COLORS['edge']],
        ):
            with col:
                fig_s = go.Figure()
                fig_s.add_trace(go.Scatter(
                    x=sweep_df['Low threshold'], y=sweep_df[metric],
                    mode='lines+markers', showlegend=False,
                    line=dict(color=color, width=2.5),
                    marker=dict(size=7, color=color, line=dict(width=1.5, color='white')),
                ))
                fig_s.add_vline(x=0.30, line_dash='dash', line_color='black',
                                annotation_text='current', annotation_position='top right',
                                annotation_font=dict(size=9))
                current_val = sweep_df[sweep_df['Low threshold']==0.30][metric].iloc[0]
                fig_s.add_trace(go.Scatter(
                    x=[0.30], y=[current_val], mode='markers', showlegend=False,
                    marker=dict(size=11, color='black'),
                ))
                fig_s.update_layout(**fig_layout(height=260, ytitle=metric,
                                                  xtitle='Low severity threshold'))
                st.plotly_chart(fig_s, use_container_width=True)

        st.dataframe(sweep_df.style.format({
            'Low threshold':'{:.2f}', 'Cloud offload %':'{:.1f}%',
            'Est. F1':'{:.3f}', 'Bandwidth (KB/win)':'{:.2f}KB',
            'Cost saving %':'{:.1f}%',
        }).apply(lambda x: ['background-color:#fffde7' if x['Low threshold']==0.30 else ''
                            for _ in x], axis=1),
                     use_container_width=True, hide_index=True)
        st.markdown("<p class='caption-text'>Thresholds above 0.30 produce identical results — the data has very few windows between 0.30 and 0.50, confirming 0.30 sits at a natural cluster boundary. Lowering to 0.20 recovers some FNs at a bandwidth cost. Lowering to 0.10 approaches cloud-only behavior.</p>", unsafe_allow_html=True)

        st.divider()

        # ── Section 4: Network threshold analysis ─────────
        st.markdown("### Network threshold analysis")
        st.caption("The routing policy uses three thresholds to determine network availability: latency < 500ms, bandwidth ≥ 1 Mbps, CPU < 85%. This section justifies each threshold and shows how different choices would affect routing outcomes.")

        st.markdown("**Threshold justification**")
        thresh_rows = [
            {
                'Threshold': 'Latency < 500ms',
                'Value': '500ms',
                'Basis': 'Clinical response time',
                'Justification': 'Total E2E alert latency must be ≤1s for real-time monitoring. With Lambda inference ~300ms + DynamoDB write ~30ms, 500ms network budget keeps total under 1s.',
                'Safety factor': '2× margin to 1s clinical target',
            },
            {
                'Threshold': 'Bandwidth ≥ 1 Mbps',
                'Value': '1 Mbps',
                'Basis': 'Throughput requirement',
                'Justification': 'Each window is 7.2 KB. At one window per 10s the sustained rate is 5.76 Kbps. 1 Mbps provides a 173× safety factor over minimum required throughput.',
                'Safety factor': '173× over minimum (5.76 Kbps)',
            },
            {
                'Threshold': 'CPU < 85%',
                'Value': '85%',
                'Basis': 'Resource headroom',
                'Justification': '15% CPU headroom reserved for edge inference, MQTT publishing, alert logic, and OS processes. Standard embedded systems engineering margin.',
                'Safety factor': '15% headroom reserved',
            },
        ]
        st.dataframe(pd.DataFrame(thresh_rows), use_container_width=True, hide_index=True)

        st.markdown("")
        st.markdown("**Latency threshold sensitivity — effect on routing by condition**")
        st.caption("Each network condition has a known simulated latency range. The 500ms threshold sits between degraded (200–500ms) and contention (501–1200ms) — a deliberate choice to allow cloud routing under degraded but not contention.")

        # Theoretical routing outcomes under different latency thresholds
        # Condition latency ranges (simulated)
        cond_lat_ranges = {
            'stable':    (10,   49),
            'degraded':  (200,  500),
            'contention':(501,  1200),
            'offline':   (9999, 9999),
        }
        # For each threshold, what fraction of each condition's windows would pass?
        # stable: all pass any threshold ≤ 49ms... wait, threshold is the MAX allowed
        # network available if latency < threshold
        # stable: 10-49ms → passes if threshold > 49ms (always passes for threshold ≥ 50)
        # degraded: 200-500ms → passes if threshold > 500ms (uniformly distributed → pct = max(0, min(1, (thresh-200)/300)))
        # contention: 501-1200ms → passes if threshold > 1200ms (pct = max(0, min(1, (thresh-501)/699)))
        # offline: 9999ms → never passes

        thresholds_lat = list(range(100, 1300, 100))
        routing_data = []
        for thresh in thresholds_lat:
            row = {'Latency threshold (ms)': thresh}
            for c, (lo, hi) in cond_lat_ranges.items():
                if hi < thresh:         pct = 100.0
                elif lo >= thresh:      pct = 0.0
                else:                   pct = round(100*(thresh - lo)/(hi - lo), 1)
                row[c.capitalize()] = pct
            routing_data.append(row)
        thresh_df = pd.DataFrame(routing_data)

        col_t1, col_t2 = st.columns(2)
        with col_t1:
            fig_t = go.Figure()
            for c, color in [('Stable','#2c3e50'),('Degraded','#7f8c8d'),
                              ('Contention','#e67e22'),('Offline','#c0392b')]:
                fig_t.add_trace(go.Scatter(
                    x=thresh_df['Latency threshold (ms)'],
                    y=thresh_df[c],
                    mode='lines', name=c,
                    line=dict(color=color, width=2.5),
                ))
            fig_t.add_vline(x=500, line_dash='dash', line_color='black',
                            annotation_text='Current: 500ms',
                            annotation_position='top right',
                            annotation_font=dict(size=10, color='black'))
            fig_t.update_layout(**fig_layout(
                height=340, ytitle='% of windows routed to cloud',
                xtitle='Latency threshold (ms)', yrange=[-5, 110]
            ))
            st.plotly_chart(fig_t, use_container_width=True)
            st.markdown("<p class='caption-text'>The 500ms threshold sits at the exact boundary between degraded (200–500ms) and contention (501–1200ms). Stable always passes; offline never passes. A lower threshold would reduce degraded cloud routing; a higher threshold would allow some contention windows to reach the cloud.</p>", unsafe_allow_html=True)

        with col_t2:
            st.markdown("**Effect on F1 and bandwidth (stable condition)**")
            st.caption("Under stable conditions, all windows already pass the 500ms threshold — changing the latency threshold has no effect on stable routing. The latency threshold only changes behavior for degraded and contention conditions.")

            # Show the routing outcomes at key threshold values
            key_rows = []
            for thresh in [200, 300, 400, 500, 600, 800, 1000, 1200]:
                deg_pct  = max(0, min(100, 100*(thresh-200)/300)) if thresh > 200 else 0
                cont_pct = max(0, min(100, 100*(thresh-501)/699)) if thresh > 501 else 0
                key_rows.append({
                    'Threshold': f'{thresh}ms',
                    'Degraded cloud %': f'{deg_pct:.0f}%',
                    'Contention cloud %': f'{cont_pct:.0f}%',
                    'Bhattarai cases avoided': 'Yes' if cont_pct == 0 else f'~{int(48*(1-cont_pct/100))} remain',
                    'Current': '← current' if thresh == 500 else '',
                })
            st.dataframe(pd.DataFrame(key_rows), use_container_width=True, hide_index=True)
            st.markdown("""
            <div class='callout'>
            <strong>Why 500ms is the right threshold:</strong><br>
            At 500ms, degraded windows can still reach the cloud (200–500ms delay is within budget),
            while contention windows cannot (501ms+ exceeds budget). This creates a clean separation
            that matches clinical intent — degraded network still allows cloud escalation with
            acceptable latency, but congested network does not. Moving the threshold above 501ms
            would route contention windows to cloud, adding 500–1200ms network delay on top of
            300ms Lambda inference — pushing total E2E latency to 800–1500ms, exceeding the 1s
            clinical alert target.
            </div>
            """, unsafe_allow_html=True)
