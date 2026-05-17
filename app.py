"""HealthGuard — Privacy-Aware Healthcare Analytics Platform."""

import sys
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import io
import tempfile
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data_loader import load_dataset, QUASI_IDENTIFIERS_DEFAULT
from k_anonymity import KAnonymityEngine
from policy_engine import PolicyEngine, ROLE_PERMISSIONS
from query_engine import QueryEngine
from logger import AuditLogger


st.set_page_config(
    page_title="HealthGuard | Privacy Analytics",
    page_icon="🔒",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0f1117; }
[data-testid="stSidebar"]          { background: #161b27; border-right: 1px solid #2a3042; }
.block-container                   { padding-top: 1.5rem; }

div[data-testid="metric-container"] {
    background: #1a1f2e;
    border: 1px solid #2a3042;
    border-radius: 10px;
    padding: 16px 20px;
}

.badge-allow {
    display:inline-block; background:#0d4f2e; color:#4ade80;
    border:1px solid #22c55e; border-radius:6px;
    padding:4px 12px; font-size:0.78rem; font-weight:600;
}
.badge-deny {
    display:inline-block; background:#4f0d0d; color:#f87171;
    border:1px solid #ef4444; border-radius:6px;
    padding:4px 12px; font-size:0.78rem; font-weight:600;
}
.badge-warn {
    display:inline-block; background:#4f3a0d; color:#fbbf24;
    border:1px solid #f59e0b; border-radius:6px;
    padding:4px 12px; font-size:0.78rem; font-weight:600;
}

.alert-deny {
    background:#1a0808; border:1px solid #b91c1c; border-radius:8px;
    padding:14px 18px; margin:10px 0;
}
.alert-allow {
    background:#081a0e; border:1px solid #15803d; border-radius:8px;
    padding:14px 18px; margin:10px 0;
}
.alert-warn {
    background:#1a1208; border:1px solid #b45309; border-radius:8px;
    padding:14px 18px; margin:10px 0;
}
.alert-info {
    background:#08101a; border:1px solid #1d4ed8; border-radius:8px;
    padding:14px 18px; margin:10px 0;
}

.policy-card {
    background:#12182b; border:1px solid #2a3042; border-radius:8px;
    padding:12px 16px; margin:6px 0;
}
.policy-id { color:#818cf8; font-weight:700; font-size:0.8rem; }
.policy-name { color:#e2e8f0; font-weight:600; }
.policy-desc { color:#94a3b8; font-size:0.82rem; margin-top:4px; }

.section-title {
    font-size:1.1rem; font-weight:700; color:#e2e8f0;
    border-bottom:2px solid #2a3042; padding-bottom:8px; margin-bottom:16px;
}

.stTabs [data-baseweb="tab-list"] { gap:8px; }
.stTabs [data-baseweb="tab"] {
    background:#1a1f2e; border-radius:8px 8px 0 0;
    padding:8px 20px; color:#94a3b8; font-weight:600;
}
.stTabs [aria-selected="true"] {
    background:#2a3554 !important; color:#818cf8 !important;
}
</style>
""", unsafe_allow_html=True)


def init_session():
    defaults = {
        "raw_df":         None,
        "anon_result":    None,
        "query_history":  [],
        "logger":         AuditLogger(),
        "k":              3,
        "role":           "analyst",
        "data_source":    "synthetic",
        "engine":         KAnonymityEngine(),
        "quasi_ids":      list(QUASI_IDENTIFIERS_DEFAULT),
        "bin_size":       10,
        "sweep_results":  None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

init_session()


with st.sidebar:
    st.markdown("## 🔒 HealthGuard")
    st.markdown("<p style='color:#64748b;font-size:0.8rem;margin-top:-10px;'>Privacy-Aware Analytics Platform</p>", unsafe_allow_html=True)
    st.divider()

    st.markdown("**👤 Active Role**")
    role = st.selectbox(
        "Select role",
        options=["analyst", "researcher", "auditor", "admin"],
        index=["analyst", "researcher", "auditor", "admin"].index(
            st.session_state.role),
        label_visibility="collapsed",
    )
    st.session_state.role = role
    role_perms = ROLE_PERMISSIONS.get(role, set())
    st.markdown(
        f"<small style='color:#64748b;'>Permissions: "
        f"{', '.join(sorted(role_perms))}</small>",
        unsafe_allow_html=True,
    )
    st.divider()

    st.markdown("k-Anonymity Level")
    k = st.slider("k value", min_value=2, max_value=25, value=st.session_state.k, step=1)
    if k != st.session_state.k:
        st.session_state.k = k
        st.session_state.anon_result = None   # force re-anonymisation
        st.session_state.logger.log_system("k_changed", f"k set to {k}")

    st.caption(f"Every patient must share their combination of quasi-identifiers with at least **{k-1}** others.")
    st.divider()

    st.markdown(" Quasi-Identifiers")
    available_qi = ["Age_Group", "Gender", "Blood_Type", "Admission_Type",
                    "Insurance_Provider"]
    selected_qi = st.multiselect(
        "Active quasi-identifiers",
        options=available_qi,
        default=st.session_state.quasi_ids,
        label_visibility="collapsed",
    )
    if selected_qi:
        st.session_state.quasi_ids = selected_qi

    bin_size = st.select_slider(
        "Age bin width (years)",
        options=[5, 10, 15, 20],
        value=st.session_state.bin_size,
    )
    st.session_state.bin_size = bin_size
    st.divider()

    logger: AuditLogger = st.session_state.logger
    st.markdown(" Session Audit")
    col_a, col_b = st.columns(2)
    col_a.metric(" Allowed", logger.allowed_count())
    col_b.metric(" Denied",  logger.denied_count())

    if st.button(" Clear Log", use_container_width=True):
        logger.clear()
        st.rerun()


st.markdown("""
<div style='background:linear-gradient(135deg,#1a1f2e,#12182b);
     border:1px solid #2a3042; border-radius:12px; padding:24px 28px; margin-bottom:24px;'>
  <h1 style='margin:0;font-size:1.8rem;color:#e2e8f0;'>
    🔒 HealthGuard
    <span style='font-size:1rem;color:#818cf8;font-weight:400;margin-left:12px;'>
      Privacy-Aware Healthcare Analytics
    </span>
  </h1>
  <p style='color:#64748b;margin:6px 0 0;font-size:0.88rem;'>
    MSc COMP6265 Data Economy · Team 9 ·
    K-Anonymity enforcement with policy-based governance
  </p>
</div>
""", unsafe_allow_html=True)


tab1, tab2, tab3, tab4, tab5 = st.tabs([
    " Dataset & Anonymisation",
    " Query Engine",
    " Privacy vs Utility",
    " Governance",
    " Audit Log",
])


with tab1:
    col_left, col_right = st.columns([1, 2], gap="large")

    with col_left:
        st.markdown('<div class="section-title"> Data Source</div>', unsafe_allow_html=True)

        source = st.radio(
            "Source",
            ["Generate synthetic dataset", "Upload Kaggle CSV"],
            label_visibility="collapsed",
        )

        if source == "Generate synthetic dataset":
            n_records = st.slider("Number of records", 500, 5000, 2000, 100)
            if st.button(" Generate Dataset", use_container_width=True, type="primary"):
                with st.spinner("Generating..."):
                    df = load_dataset(n_synthetic=n_records)
                    st.session_state.raw_df = df
                    st.session_state.anon_result = None
                    st.session_state.logger.log_system(
                        "dataset_loaded",
                        f"Synthetic dataset generated: {len(df)} records"
                    )
                st.success(f" {len(df):,} synthetic records generated.")
        else:
            uploaded = st.file_uploader("Upload healthcare_dataset.csv", type="csv")
            if uploaded:
                file_hash = getattr(uploaded, "file_id", f"{uploaded.name}_{uploaded.size}")
                if st.session_state.get("last_upload_hash") != file_hash:
                    with st.spinner("Loading..."):
                        tmp_path = os.path.join(tempfile.gettempdir(), "uploaded_healthcare.csv")
                        with open(tmp_path, "wb") as f:
                            f.write(uploaded.read())
                        df = load_dataset(tmp_path)
                        st.session_state.raw_df = df
                        st.session_state.anon_result = None
                        st.session_state.last_upload_hash = file_hash
                        st.session_state.logger.log_system(
                            "dataset_loaded",
                            f"CSV uploaded: {len(df)} records"
                        )
                if st.session_state.get("raw_df") is not None:
                    st.success(f" {len(st.session_state.raw_df):,} records loaded from CSV.")

        st.divider()
        st.markdown('<div class="section-title"> Apply K-Anonymity</div>', unsafe_allow_html=True)

        if st.session_state.raw_df is None:
            st.info("Load a dataset first.")
        else:
            st.markdown(
                f"**k = {st.session_state.k}** · "
                f"Bin size = {st.session_state.bin_size}yr · "
                f"QIs: {', '.join(st.session_state.quasi_ids)}"
            )
            if st.button("🔒 Apply K-Anonymity", use_container_width=True, type="primary"):
                with st.spinner("Anonymising..."):
                    engine: KAnonymityEngine = st.session_state.engine
                    result = engine.anonymise(
                        st.session_state.raw_df,
                        k=st.session_state.k,
                        quasi_ids=st.session_state.quasi_ids,
                        bin_size=st.session_state.bin_size,
                    )
                    st.session_state.anon_result = result
                    st.session_state.logger.log_system(
                        "anonymisation_applied",
                        f"k={st.session_state.k}, suppressed={result.suppressed_count}"
                    )

    with col_right:
        if st.session_state.raw_df is not None:
            raw = st.session_state.raw_df
            result = st.session_state.anon_result

            st.markdown('<div class="section-title"> Dataset Summary</div>', unsafe_allow_html=True)
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Raw Records", f"{len(raw):,}")
            if result:
                m2.metric("Retained", f"{result.retained_size:,}",
                          delta=f"-{result.suppressed_count:,}",
                          delta_color="inverse")
                m3.metric("Suppressed", f"{result.suppression_pct:.1f}%")
                m4.metric("Compliance", f"{100*result.compliance_rate:.0f}%")
            else:
                m2.metric("Retained", "—")
                m3.metric("Suppressed", "—")
                m4.metric("Compliance", "—")

            st.divider()

            view = st.radio("View", ["Raw dataset (with identifiers)",
                                     "Anonymised dataset"],
                            horizontal=True)

            if view.startswith("Raw"):
                st.dataframe(
                    raw.head(100),
                    use_container_width=True,
                    height=320,
                )
                st.caption(" Direct identifiers (Name, Doctor, Room Number) visible — not for sharing.")
            else:
                if result:
                    display_cols = [c for c in result.anon_df.columns
                                    if c not in ["Age"]]
                    st.dataframe(
                        result.anon_df[display_cols].head(100),
                        use_container_width=True,
                        height=320,
                    )
                    st.markdown(
                        '<div class="alert-allow">'
                        ' <strong>Direct identifiers removed.</strong> '
                        'Age generalised to Age_Group. '
                        f'All equivalence classes ≥ k={st.session_state.k}.'
                        '</div>',
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("Apply k-anonymity to see the anonymised dataset.")

            if result:
                st.divider()
                st.markdown('<div class="section-title"> Age Generalisation</div>', unsafe_allow_html=True)
                fig = make_subplots(rows=1, cols=2,
                                    subplot_titles=["Raw Age (exact)", "Anonymised Age_Group"])
                fig.add_trace(
                    go.Histogram(x=raw["Age"], nbinsx=20,
                                 marker_color="#818cf8", name="Raw Age"),
                    row=1, col=1,
                )
                ag_counts = result.anon_df["Age_Group"].value_counts().sort_index()
                fig.add_trace(
                    go.Bar(x=ag_counts.index.astype(str), y=ag_counts.values,
                           marker_color="#4ade80", name="Age Group"),
                    row=1, col=2,
                )
                fig.update_layout(
                    height=280, showlegend=False,
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#94a3b8",
                    margin=dict(t=40, b=20),
                )
                st.plotly_chart(fig, use_container_width=True)


with tab2:
    anon_result = st.session_state.anon_result
    anon_df = anon_result.anon_df if anon_result else None
    role    = st.session_state.role
    k_val   = st.session_state.k

    policy_engine = PolicyEngine(k=k_val)
    query_engine  = QueryEngine(k=k_val,
                                policy_engine=policy_engine,
                                logger=logger)

    col_q, col_r = st.columns([1, 2], gap="large")

    with col_q:
        st.markdown('<div class="section-title"> Query Builder</div>',
                    unsafe_allow_html=True)

        available_cols = list(anon_df.columns) if anon_df is not None else []
        qi_cols = [c for c in ["Age_Group", "Gender", "Blood_Type",
                                "Admission_Type", "Medical_Condition",
                                "Insurance_Provider", "Test_Results"]
                   if c in available_cols]
        numeric_cols = [c for c in ["Billing_Amount"] if c in available_cols]

        group_by = st.selectbox("Group by", qi_cols or ["—"])
        agg_func = st.selectbox("Metric", ["mean", "count", "sum", "median", "min", "max"])
        column   = st.selectbox("Column to aggregate",
                                (numeric_cols + qi_cols) or ["—"])

        st.markdown("**Optional filters**")
        filter_values = {}
        if anon_df is not None:
            for fi_col in ["Gender", "Admission_Type", "Blood_Type"]:
                if fi_col in anon_df.columns:
                    vals = ["All"] + sorted(anon_df[fi_col].dropna().unique().tolist())
                    chosen = st.selectbox(fi_col, vals, key=f"flt_{fi_col}")
                    if chosen != "All":
                        filter_values[fi_col] = chosen

        active_filters = list(filter_values.keys())

        st.divider()

        pre_params = {
            "group_by": group_by,
            "column": column,
            "agg_func": agg_func,
            "active_filters": active_filters,
            "total_records": len(anon_df) if anon_df is not None else None,
            "is_aggregate": True,
        }
        pre_decision = policy_engine.evaluate(
            "aggregate", role, pre_params,
            dataset_ready=anon_df is not None
        )
        if pre_decision.allowed:
            st.markdown(
                f'<div class="badge-allow"> Query Permitted</div> '
                f'<small style="color:#64748b;">Role: {role}</small>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="badge-deny"> {pre_decision.policy_id} Triggered</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="alert-deny">'
                f'<strong>{pre_decision.policy_name}</strong><br/>'
                f'<span style="color:#fca5a5;">{pre_decision.reason}</span><br/>'
                f'<span style="color:#64748b;font-size:0.82rem;">'
                f' {pre_decision.remediation}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        run_btn = st.button("▶ Run Query", use_container_width=True, type="primary")

        st.markdown("** Governance Demo**")
        st.caption("Click to demonstrate policy enforcement:")
        col_d1, col_d2 = st.columns(2)
        demo_row  = col_d1.button(" Row Access", use_container_width=True)
        demo_age  = col_d2.button(" Raw Age", use_container_width=True)

    with col_r:
        st.markdown('<div class="section-title"> Query Result</div>',
                    unsafe_allow_html=True)

        result_placeholder = st.empty()

        def show_result(qr):
            with result_placeholder.container():
                if qr.success:
                    st.markdown(
                        f'<div class="alert-allow"> {qr.message}</div>',
                        unsafe_allow_html=True,
                    )
                    if qr.suppressed_cells > 0:
                        st.markdown(
                            f'<div class="alert-warn">'
                            f' {qr.suppressed_cells} cell(s) suppressed '
                            f'(group size < k={k_val}).'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                    if qr.data is not None and not qr.data.empty:
                        st.dataframe(qr.data, use_container_width=True)
                        display_col = [c for c in qr.data.columns
                                       if c not in [group_by, "_count"]]
                        if display_col:
                            fig = px.bar(
                                qr.data, x=group_by, y=display_col[0],
                                color=group_by,
                                color_discrete_sequence=px.colors.qualitative.Vivid,
                                template="plotly_dark",
                                title=f"{agg_func}({column}) by {group_by}",
                            )
                            fig.update_layout(
                                paper_bgcolor="rgba(0,0,0,0)",
                                plot_bgcolor="rgba(0,0,0,0)",
                                showlegend=False,
                                height=300,
                                margin=dict(t=40, b=20),
                            )
                            st.plotly_chart(fig, use_container_width=True)
                else:
                    st.markdown(
                        f'<div class="alert-deny">'
                        f' <strong>[{qr.decision.policy_id}] '
                        f'{qr.decision.policy_name}</strong><br/>'
                        f'<span style="color:#fca5a5;">{qr.decision.reason}</span><br/>'
                        f'<hr style="border-color:#4f0d0d;margin:8px 0;"/>'
                        f'<span style="color:#94a3b8;font-size:0.82rem;">'
                        f' <em>Remediation:</em> {qr.decision.remediation}'
                        f'</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

        if run_btn:
            qr = query_engine.run(
                anon_df=anon_df,
                role=role,
                group_by=group_by,
                column=column,
                agg_func=agg_func,
                active_filters=active_filters,
                filter_values=filter_values,
            )
            st.session_state.query_history.append(qr)
            show_result(qr)

        if demo_row:
            qr = query_engine.try_row_access(role)
            show_result(qr)

        if demo_age:
            raw_age_params = {"group_by": "Age", "column": "Billing_Amount",
                              "agg_func": "mean", "active_filters": [],
                              "is_aggregate": True}
            dec = policy_engine.evaluate("aggregate", role, raw_age_params,
                                         dataset_ready=anon_df is not None)
            logger.log(role=role, operation="aggregate", params=raw_age_params,
                       allowed=dec.allowed, policy_id=dec.policy_id,
                       policy_name=dec.policy_name, reason=dec.reason)
            fake_qr = type("QR", (), {
                "success": False, "data": None,
                "decision": dec, "suppressed_cells": 0,
                "message": dec.reason
            })()
            show_result(fake_qr)


with tab3:
    st.markdown('<div class="section-title">⚖️ Privacy vs Utility Trade-off Analysis</div>',
                unsafe_allow_html=True)

    if st.session_state.raw_df is None:
        st.info("Load a dataset first (Dataset & Anonymisation tab).")
    else:
        raw = st.session_state.raw_df
        engine: KAnonymityEngine = st.session_state.engine

        c1, c2 = st.columns([1, 4])
        with c1:
            k_min = st.number_input("k min", 2, 10, 2)
            k_max = st.number_input("k max", 5, 30, 20)
            k_step = st.number_input("step", 1, 5, 2)
            run_sweep = st.button("▶ Run Sweep", type="primary", use_container_width=True)

        with c2:
            if run_sweep or st.session_state.sweep_results is not None:
                if run_sweep:
                    k_vals = list(range(int(k_min), int(k_max)+1, int(k_step)))
                    with st.spinner("Sweeping k values..."):
                        sweep = engine.sweep_k(
                            raw,
                            k_values=k_vals,
                            quasi_ids=st.session_state.quasi_ids,
                            bin_size=st.session_state.bin_size,
                        )
                        st.session_state.sweep_results = sweep
                        logger.log_system("sweep", f"Sweep k={k_min}–{k_max}")

                sweep = st.session_state.sweep_results
                if sweep is None or sweep.empty:
                    st.info("Click 'Run Sweep' to analyse.")
                else:
                    st.dataframe(sweep, use_container_width=True)

                    k_idx = sweep.index.tolist()

                    fig = make_subplots(
                        rows=2, cols=2,
                        subplot_titles=[
                            "Suppression % vs k",
                            "Records Retained vs k",
                            "Billing MAE (£) vs k",
                            "Distinct QI Combos vs k",
                        ],
                        horizontal_spacing=0.12,
                        vertical_spacing=0.18,
                    )

                    supp_col = "Suppression %"
                    ret_col  = "Records — Retained"
                    mae_col  = "Billing MAE (£)"
                    qi_col   = "Distinct QI Combos" if "Distinct QI Combos" in sweep.columns else None

                    if supp_col in sweep.columns:
                        fig.add_trace(go.Scatter(
                            x=k_idx, y=sweep[supp_col],
                            mode="lines+markers", name="Suppression %",
                            line=dict(color="#f87171", width=2),
                            fill="tozeroy", fillcolor="rgba(248,113,113,0.1)",
                        ), row=1, col=1)

                    if ret_col in sweep.columns:
                        fig.add_trace(go.Bar(
                            x=k_idx, y=sweep[ret_col],
                            name="Records Retained",
                            marker_color="#818cf8",
                        ), row=1, col=2)

                    if mae_col in sweep.columns:
                        fig.add_trace(go.Scatter(
                            x=k_idx, y=sweep[mae_col],
                            mode="lines+markers", name="Billing MAE",
                            line=dict(color="#fbbf24", width=2),
                        ), row=2, col=1)

                    if qi_col and qi_col in sweep.columns:
                        fig.add_trace(go.Scatter(
                            x=k_idx, y=sweep[qi_col],
                            mode="lines+markers", name="QI Combos",
                            line=dict(color="#4ade80", width=2),
                        ), row=2, col=2)

                    fig.update_layout(
                        height=520,
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#94a3b8",
                        showlegend=False,
                        margin=dict(t=60, b=20),
                    )
                    for ax in ["xaxis", "xaxis2", "xaxis3", "xaxis4"]:
                        fig.update_layout(**{ax: dict(gridcolor="#2a3042", title_text="k")})
                    for ax in ["yaxis", "yaxis2", "yaxis3", "yaxis4"]:
                        fig.update_layout(**{ax: dict(gridcolor="#2a3042")})

                    st.plotly_chart(fig, use_container_width=True)

                    st.markdown('<div class="section-title"> Interpretation</div>',
                                unsafe_allow_html=True)
                    st.markdown("""
| k | Privacy | Utility | Recommendation |
|---|---------|---------|----------------|
| **2–3** | Weak — small equivalence classes | High — few suppressions | Suitable only for internal analysis |
| **5–7** | Moderate — meaningful anonymisation | Good — most records retained | Balanced; suitable for research sharing |
| **10+** | Strong — large anonymous groups | Reduced — significant suppression | Use for public or high-risk data sharing |

**Key insight:** The suppression curve shows the fundamental privacy–utility trade-off.
As k increases, more rare combinations are suppressed, improving privacy guarantees
but reducing the analytical completeness of the dataset.
""")


with tab4:
    st.markdown('<div class="section-title">🏛 Governance & Policy Engine</div>',
                unsafe_allow_html=True)

    c_left, c_right = st.columns([1, 2], gap="large")

    with c_left:
        st.markdown("**Evaluate a query against the policy engine**")

        g_role = st.selectbox("Role", ["analyst","researcher","auditor","admin"],
                              key="gov_role")
        g_op   = st.selectbox("Operation",
                              ["aggregate","row_access","export","configure",
                               "view_audit","export_raw"], key="gov_op")
        g_col  = st.text_input("Column", "Billing_Amount", key="gov_col")
        g_grp  = st.text_input("Group By", "Age_Group", key="gov_grp")
        g_flt  = st.multiselect("Active QI filters",
                                ["Age_Group","Gender","Blood_Type","Admission_Type"],
                                key="gov_flt")
        g_size = st.number_input("Result group size (for P04 test)", 0, 1000, 10,
                                 key="gov_size")

        if st.button(" Evaluate Policy", type="primary", use_container_width=True):
            pe = PolicyEngine(k=st.session_state.k)
            params = {
                "column": g_col,
                "group_by": g_grp,
                "active_filters": g_flt,
                "result_group_size": g_size if g_size > 0 else None,
                "is_aggregate": True,
                "total_records": 1000,
            }
            dec = pe.evaluate(
                operation=g_op,
                role=g_role,
                params=params,
                dataset_ready=st.session_state.anon_result is not None,
            )
            logger.log(role=g_role, operation=g_op, params=params,
                       allowed=dec.allowed, policy_id=dec.policy_id,
                       policy_name=dec.policy_name, reason=dec.reason)

            badge = "badge-allow" if dec.allowed else "badge-deny"
            icon  = "✅" if dec.allowed else "🚫"
            st.markdown(
                f'<div class="alert-{"allow" if dec.allowed else "deny"}">'
                f'<span class="{badge}">{icon} {dec.policy_id}</span>&nbsp;'
                f'<strong>{dec.policy_name}</strong><br/><br/>'
                f'<span style="color:#e2e8f0;">{dec.reason}</span>'
                + (f'<hr style="border-color:#333;margin:8px 0;"/>'
                   f'<span style="color:#64748b;font-size:0.82rem;">'
                   f' {dec.remediation}</span>' if not dec.allowed else "")
                + '</div>',
                unsafe_allow_html=True,
            )

    with c_right:
        st.markdown("** Policy Reference**")

        policies = [
            ("P01", "Row-Level Access Prohibition",
             "Individual patient records may never be returned. All results must be aggregated.",
             "Always denied"),
            ("P02", "Direct Identifier Blocked",
             "Name, Doctor, Room Number, Hospital, Admission Date cannot appear in any query field.",
             "Always denied"),
            ("P03", "Raw Age Quasi-Identifier",
             "Grouping on exact Age creates unique classes. Age_Group must be used instead.",
             "All roles"),
            ("P04", "Small Cohort Threshold",
             f"Result cells with fewer than k={st.session_state.k} records are suppressed before release.",
             "All roles"),
            ("P05", "QI Combination Risk",
             "Applying ≥ 3 simultaneous quasi-identifier filters creates high re-identification risk.",
             "All roles"),
            ("P06", "Role Permission Enforcement",
             "Operations are gated by role. Auditors may only view logs; analysts cannot configure.",
             "Role-specific"),
            ("P07", "Unaggregated Export Prohibited",
             "Only aggregate summary tables may be exported. Raw record exports are never permitted.",
             "All roles"),
            ("P08", "Dataset Not Ready",
             "Queries cannot execute before k-anonymity has been applied to the source data.",
             "All roles"),
            ("P09", "Minimum Dataset Size",
             "Queries over datasets with fewer than 50 records post-anonymisation are blocked.",
             "All roles"),
        ]

        for pid, name, desc, scope in policies:
            st.markdown(
                f'<div class="policy-card">'
                f'<span class="policy-id">{pid}</span> '
                f'<span class="policy-name">{name}</span>'
                f'<div class="policy-desc">{desc}</div>'
                f'<div style="margin-top:4px;"><small style="color:#475569;">'
                f'Scope: {scope}</small></div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.markdown("**👥 Role Permissions Matrix**")
        role_matrix = pd.DataFrame(
            {
                "aggregate":  [True,  True,  False, True],
                "filter":     [True,  True,  False, True],
                "visualise":  [True,  True,  False, True],
                "compare":    [False, True,  False, True],
                "configure":  [False, False, False, True],
                "view_audit": [False, False, True,  True],
            },
            index=["analyst","researcher","auditor","admin"],
        )
        st.dataframe(
            role_matrix.replace({True: "✅", False: "🚫"}),
            use_container_width=True,
        )


with tab5:
    st.markdown('<div class="section-title">📋 Audit Log</div>', unsafe_allow_html=True)

    audit_df = logger.to_dataframe()

    if audit_df.empty:
        st.info("No audit events yet. Perform queries to generate entries.")
    else:
        a_count = logger.allowed_count()
        d_count = logger.denied_count()
        t_count = logger.count()

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Events",   t_count)
        m2.metric(" Allowed",     a_count)
        m3.metric(" Denied",      d_count)
        m4.metric("Deny Rate",
                  f"{100*d_count/t_count:.0f}%" if t_count else "0%")

        st.divider()

        def colour_rows(row):
            if row["allowed"] is True or str(row["allowed"]).lower() == "true":
                return ["background-color: rgba(74,222,128,0.05)"] * len(row)
            elif row["policy_id"] == "SYS":
                return ["background-color: rgba(129,140,248,0.05)"] * len(row)
            else:
                return ["background-color: rgba(248,113,113,0.05)"] * len(row)

        display_cols = ["timestamp","role","operation","group_by","column",
                        "allowed","policy_id","policy_name","reason"]
        disp = audit_df[[c for c in display_cols if c in audit_df.columns]]
        st.dataframe(
            disp.style.apply(colour_rows, axis=1),
            use_container_width=True,
            height=400,
        )

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Decisions by Policy**")
            if "policy_name" in audit_df.columns:
                pc = audit_df["policy_name"].value_counts().head(8)
                fig = px.bar(x=pc.values, y=pc.index, orientation="h",
                             template="plotly_dark",
                             color_discrete_sequence=["#818cf8"])
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                  plot_bgcolor="rgba(0,0,0,0)",
                                  height=240, margin=dict(t=10, b=10),
                                  yaxis=dict(title=""), xaxis=dict(title="Count"))
                st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("**Allow vs Deny Timeline**")
            if "timestamp" in audit_df.columns and "allowed" in audit_df.columns:
                timeline = audit_df.copy()
                timeline["time"] = pd.to_datetime(timeline["timestamp"])
                timeline["decision"] = timeline["allowed"].map(
                    lambda x: "Allowed" if str(x).lower() == "true" else "Denied"
                )
                tc = timeline.groupby(["time","decision"]).size().reset_index(name="n")
                fig2 = px.scatter(tc, x="time", y="n", color="decision",
                                  color_discrete_map={"Allowed":"#4ade80","Denied":"#f87171"},
                                  template="plotly_dark")
                fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)",
                                   plot_bgcolor="rgba(0,0,0,0)",
                                   height=240, margin=dict(t=10, b=10),
                                   xaxis_title="", yaxis_title="Count")
                st.plotly_chart(fig2, use_container_width=True)

        st.divider()
        csv_bytes = logger.to_csv().encode()
        st.download_button(
            "📥 Download Full Audit Log (CSV)",
            data=csv_bytes,
            file_name=f"healthguard_audit_{logger.session_id}.csv",
            mime="text/csv",
            use_container_width=True,
        )
