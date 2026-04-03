"""
dashboard/streamlit_app.py — Interactive Streamlit dashboard.
Pages: Overview | Live Detection | Analytics | Batch Upload | Alerts | User Management
Run: streamlit run dashboard/streamlit_app.py
"""
import sys, json, time
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use("Agg")
from pathlib import Path
from datetime import datetime
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    import streamlit as st
    import plotly.express as px
    import plotly.graph_objects as go
except ImportError:
    print("Run: pip install streamlit plotly"); sys.exit(1)

from config import OUTPUT_DIR, MODEL_DIR
from database.db_manager import get_db
from auth.auth_manager import get_auth

st.set_page_config(page_title="Fraud Detection System", page_icon="🛡",
                   layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
  .stMetric { background:#1A1D27;border-radius:8px;padding:12px;border:1px solid #333 }
  .fraud-card { background:linear-gradient(135deg,#2d0a0a,#1A1D27);
    border:1px solid #F44336;border-radius:10px;padding:16px;margin:6px 0 }
  .legit-card { background:linear-gradient(135deg,#0a2d0a,#1A1D27);
    border:1px solid #4CAF50;border-radius:10px;padding:16px;margin:6px 0 }
  h1,h2,h3 { color:#E0E0E0 !important }
</style>""", unsafe_allow_html=True)


def init_session():
    for k, v in [("authenticated",False),("token",None),("user",None),("page","Overview")]:
        if k not in st.session_state: st.session_state[k] = v


def login_page():
    st.title("🛡 Fraud Detection System"); st.markdown("#### Sign in to continue")
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        with st.form("login_form"):
            username = st.text_input("Username", placeholder="admin")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Sign In", use_container_width=True)
        if submitted:
            try:
                result = get_auth().login(username, password)
                st.session_state.authenticated = True
                st.session_state.token = result["access_token"]
                st.session_state.user  = result["user"]
                st.rerun()
            except ValueError as e: st.error(str(e))
        st.markdown("<p style='color:#666;font-size:12px;text-align:center'>Default: admin / admin123</p>",
                    unsafe_allow_html=True)


def sidebar():
    user = st.session_state.user
    with st.sidebar:
        st.markdown("### 🛡 Fraud Detection")
        st.markdown(f"**{user['username']}** `{user['role']}`"); st.divider()
        pages = ["🏠 Overview","🔍 Live Detection","📊 Analytics","📁 Batch Upload","⚠ Alerts"]
        if user["role"] == "admin": pages.append("👥 User Management")
        choice = st.radio("Navigation", pages, label_visibility="collapsed")
        st.session_state.page = choice.split(" ", 1)[1]
        st.divider()
        if st.button("Sign Out", use_container_width=True):
            st.session_state.authenticated = False
            st.session_state.token = st.session_state.user = None; st.rerun()


def page_overview():
    st.title("🏠 System Overview")
    db = get_db(); stats = db.get_fraud_stats()
    col1,col2,col3,col4 = st.columns(4)
    col1.metric("Total Predictions", f"{stats.get('total_predictions',0):,}")
    col2.metric("Fraud Detected",    f"{stats.get('total_fraud',0):,}",
                delta=f"{stats.get('fraud_rate',0):.1%}", delta_color="inverse")
    col3.metric("Avg Fraud Score",   f"{stats.get('avg_fraud_score',0):.3f}")
    col4.metric("Max Fraud Score",   f"{stats.get('max_fraud_score',0):.3f}")
    st.divider()
    col_left, col_right = st.columns([2,1])
    with col_left:
        st.subheader("Recent Predictions")
        preds = db.get_predictions(limit=20)
        if preds:
            df = pd.DataFrame(preds)[["transaction_id","model_name","fraud_score","prediction","risk_level","created_at"]]
            df["fraud_score"] = df["fraud_score"].round(4)
            def style_row(row):
                c = "#2d0a0a" if row["prediction"]==1 else "#0a1a0a"
                return [f"background-color:{c}"] * len(row)
            st.dataframe(df.style.apply(style_row, axis=1), use_container_width=True, height=380)
        else: st.info("No predictions yet. Use Live Detection to score transactions.")
    with col_right:
        st.subheader("⚠ Recent Alerts")
        alerts = db.get_recent_alerts(limit=10)
        if alerts:
            for a in alerts:
                cls = "fraud-card" if a["risk_level"] in ("CRITICAL","HIGH") else "legit-card"
                ack = "✓" if a["acknowledged"] else ""
                st.markdown(f"<div class='{cls}'><b>{a['risk_level']} {ack}</b><br>"
                            f"<small>Score: {a['fraud_score']:.3f} | {str(a['created_at'])[:16]}</small></div>",
                            unsafe_allow_html=True)
        else: st.info("No alerts yet")
    st.subheader("Fraud Score Distribution")
    all_preds = db.get_predictions(limit=500)
    if len(all_preds) >= 5:
        df_all = pd.DataFrame(all_preds)
        fig = px.histogram(df_all, x="fraud_score",
                           color=df_all["prediction"].map({0:"Legitimate",1:"Fraud"}),
                           barmode="overlay", nbins=50, template="plotly_dark",
                           color_discrete_map={"Legitimate":"#2196F3","Fraud":"#F44336"},
                           title="Distribution of Fraud Scores")
        st.plotly_chart(fig, use_container_width=True)


def page_live_detection():
    st.title("🔍 Real-Time Fraud Detection")
    from api.app import get_engine
    engine = get_engine()
    if not engine._loaded:
        st.warning("No trained models found. Run: python main.py"); return
    with st.form("predict_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("**Transaction Details**")
            amount   = st.number_input("Amount ($)", min_value=0.01, value=150.0, step=10.0)
            hour     = st.slider("Hour of Day", 0, 23, 14)
            day      = st.selectbox("Day", ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"])
            merchant = st.slider("Merchant Category", 1, 20, 5)
        with col2:
            st.markdown("**Card & Location**")
            card_present = st.radio("Card Present?", ["Yes","No"]) == "Yes"
            chip_used    = st.radio("Chip Used?",    ["Yes","No"]) == "Yes"
            online       = st.radio("Online Order?", ["No","Yes"])  == "Yes"
            foreign      = st.radio("Foreign?",      ["No","Yes"])  == "Yes"
        with col3:
            st.markdown("**Account & Velocity**")
            distance = st.number_input("Distance from Home (km)", 0.0, 5000.0, 15.0)
            velocity = st.slider("Transactions (1h)", 0, 20, 1)
            age      = st.slider("Customer Age", 18, 80, 35)
            acc_age  = st.number_input("Account Age (days)", 1, 3650, 365)
            avg_amt  = st.number_input("Avg Transaction ($)", 5.0, 500.0, 90.0)
            declines = st.slider("Declines (24h)", 0, 10, 0)
        model_choice = st.selectbox("Model", list(engine.models.keys()))
        submitted = st.form_submit_button("🔍 Analyse Transaction", use_container_width=True)
    if submitted:
        txn = {"transaction_amount": amount, "transaction_hour": hour,
               "transaction_day": ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"].index(day),
               "transaction_month": datetime.now().month, "merchant_category": merchant,
               "num_transactions_1h": velocity, "distance_from_home": distance,
               "card_present": int(card_present), "foreign_transaction": int(foreign),
               "chip_used": int(chip_used), "online_order": int(online),
               "customer_age": age, "account_age_days": int(acc_age),
               "avg_transaction_amount": avg_amt, "num_declined_last_24h": declines}
        with st.spinner("Analysing ..."):
            result = engine.predict_one(txn, model_choice)
        score    = result["fraud_score"]
        is_fraud = result["prediction"] == 1
        color    = "#F44336" if is_fraud else "#4CAF50"
        st.markdown(f"""
        <div style='background:#1A1D27;border-left:6px solid {color};border-radius:8px;padding:20px;margin:16px 0'>
          <h2 style='color:{color};margin:0'>{result["verdict"]}</h2>
          <h3 style='color:#E0E0E0'>Risk Level: {result["risk_level"]}</h3>
          <p style='color:#AAA'>{result["summary"]}</p>
        </div>""", unsafe_allow_html=True)
        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Fraud Score",  f"{score:.4f}")
        c2.metric("Confidence",   f"{result['confidence']:.1f}%")
        c3.metric("Threshold",    f"{result['threshold']:.4f}")
        c4.metric("Processing",   f"{result['processing_ms']:.1f} ms")
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=score*100,
            gauge={"axis":{"range":[0,100]},"bar":{"color":color},
                   "bgcolor":"#1A1D27",
                   "steps":[{"range":[0,45],"color":"#1B5E20"},
                             {"range":[45,65],"color":"#F57F17"},
                             {"range":[65,100],"color":"#B71C1C"}],
                   "threshold":{"line":{"color":"white","width":3},"thickness":0.75,
                                "value":result["threshold"]*100}},
            title={"text":"Fraud Score (%)","font":{"color":"#E0E0E0"}},
            number={"suffix":"%","font":{"color":color}}))
        fig.update_layout(paper_bgcolor="#0F1117", font_color="#E0E0E0", height=280,
                          margin=dict(l=20,r=20,t=40,b=20))
        st.plotly_chart(fig, use_container_width=True)
        if result["reasons"]:
            st.subheader("🔎 Risk Factors Detected")
            for i, r in enumerate(result["reasons"], 1):
                wc = "#F44336" if r["weight"] >= 3 else "#FF9800"
                st.markdown(f"**{i}.** {r['reason']}  "
                            f"<span style='color:{wc}'>(weight: {r['weight']})</span>",
                            unsafe_allow_html=True)


def page_analytics():
    st.title("📊 Model Analytics")
    output_dir = Path(OUTPUT_DIR)
    comp_path  = output_dir / "model_comparison.csv"
    if comp_path.exists():
        st.subheader("Model Comparison")
        df = pd.read_csv(comp_path)
        fig = px.bar(df.melt(id_vars="Model",var_name="Metric",value_name="Score"),
                     x="Model",y="Score",color="Metric",barmode="group",
                     template="plotly_dark",title="Model Performance Comparison",
                     color_discrete_sequence=px.colors.qualitative.Bold)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(df.set_index("Model").style.highlight_max(axis=0,color="#1B5E20"),
                     use_container_width=True)
    plot_dir = output_dir / "models"
    if plot_dir.exists():
        st.subheader("Performance Plots")
        plots = {"ROC Curves":"roc_curves.png","PR Curves":"pr_curves.png",
                 "Confusion Matrices":"confusion_matrices.png","Feature Importances":"feature_importances.png"}
        tabs = st.tabs(list(plots.keys()))
        for tab, fname in zip(tabs, plots.values()):
            path = plot_dir / fname
            with tab:
                if path.exists(): st.image(str(path), use_column_width=True)
                else: st.info(f"Run training pipeline to generate: {fname}")
    st.subheader("Model Metrics History")
    metrics = get_db().get_model_metrics_history()
    if metrics:
        df_m = pd.DataFrame(metrics)
        fig = px.scatter(df_m, x="created_at", y="roc_auc", color="model_name",
                         size="f1_score", template="plotly_dark",
                         title="ROC-AUC Over Training Runs")
        st.plotly_chart(fig, use_container_width=True)


def page_batch_upload():
    st.title("📁 Batch Transaction Scoring")
    from api.app import get_engine
    engine = get_engine()
    if not engine._loaded:
        st.warning("No trained models found. Run python main.py first."); return
    sample_df = pd.DataFrame({
        "transaction_amount":[120.5,4500.0,35.0],"transaction_hour":[14,2,10],
        "transaction_day":[1,6,3],"merchant_category":[5,1,8],
        "num_transactions_1h":[1,9,2],"distance_from_home":[5,450,12],
        "card_present":[1,0,1],"foreign_transaction":[0,1,0],
        "chip_used":[1,0,1],"online_order":[0,1,0],
        "customer_age":[35,28,52],"account_age_days":[730,15,1200],
        "avg_transaction_amount":[90,80,95],"num_declined_last_24h":[0,4,0]})
    with st.expander("Sample CSV Format"):
        st.dataframe(sample_df, use_container_width=True)
        st.download_button("Download Sample CSV", sample_df.to_csv(index=False),
                           "sample_transactions.csv","text/csv")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    if uploaded:
        df = pd.read_csv(uploaded)
        st.info(f"Loaded {len(df):,} transactions")
        st.dataframe(df.head(), use_container_width=True)
        model_choice = st.selectbox("Model", list(engine.models.keys()))
        if st.button("🚀 Score All Transactions", use_container_width=True):
            with st.spinner(f"Scoring {min(len(df),1000):,} transactions ..."):
                results = engine.predict_batch(df.head(1000).to_dict("records"), model_choice)
            df_res = pd.DataFrame(results)[["transaction_id","fraud_score","prediction","risk_level","summary"]]
            fraud_n = df_res["prediction"].sum()
            c1,c2,c3 = st.columns(3)
            c1.metric("Total Scored", len(df_res))
            c2.metric("Fraud Flagged", fraud_n, delta=f"{fraud_n/len(df_res):.1%}", delta_color="inverse")
            c3.metric("Avg Fraud Score", f"{df_res['fraud_score'].mean():.4f}")
            fig = px.histogram(df_res, x="fraud_score",
                               color=df_res["prediction"].map({0:"Legitimate",1:"Fraud"}),
                               barmode="overlay",nbins=50,template="plotly_dark",
                               color_discrete_map={"Legitimate":"#2196F3","Fraud":"#F44336"},
                               title="Fraud Score Distribution")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(df_res, use_container_width=True)
            st.download_button("Download Results", df_res.to_csv(index=False),
                               "fraud_predictions.csv","text/csv")


def page_alerts():
    st.title("⚠ Fraud Alerts")
    alerts = get_db().get_recent_alerts(limit=100)
    if not alerts: st.success("No fraud alerts at this time"); return
    df = pd.DataFrame(alerts)
    c1,c2,c3 = st.columns(3)
    c1.metric("Total Alerts",     len(df))
    c2.metric("Unacknowledged",   df["acknowledged"].eq(0).sum())
    c3.metric("Critical / High",  df["risk_level"].isin(["CRITICAL","HIGH"]).sum())
    fig = px.histogram(df, x="fraud_score", color="risk_level", template="plotly_dark",
                       title="Alert Fraud Score Distribution",
                       color_discrete_map={"CRITICAL":"#F44336","HIGH":"#FF9800",
                                           "MEDIUM":"#FFC107","LOW":"#4CAF50"})
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(df[["id","transaction_id","fraud_score","risk_level","acknowledged","created_at"]],
                 use_container_width=True)
    with st.expander("Acknowledge an Alert"):
        alert_id = st.number_input("Alert ID", min_value=1, step=1)
        if st.button("Acknowledge"):
            get_db().acknowledge_alert(int(alert_id))
            st.success(f"Alert {alert_id} acknowledged"); st.rerun()


def page_user_management():
    st.title("👥 User Management")
    if st.session_state.user["role"] != "admin":
        st.error("Admin access required"); return
    st.dataframe(pd.DataFrame(get_db().list_users()), use_container_width=True)
    st.subheader("Create New User")
    with st.form("create_user"):
        col1, col2 = st.columns(2)
        new_user  = col1.text_input("Username"); new_email = col2.text_input("Email")
        new_pass  = col1.text_input("Password", type="password")
        new_role  = col2.selectbox("Role", ["analyst","viewer","admin"])
        if st.form_submit_button("Create User"):
            try:
                get_auth().register(new_user, new_email, new_pass, new_role, requester_role="admin")
                st.success(f"User '{new_user}' created"); st.rerun()
            except ValueError as e: st.error(str(e))


def main():
    init_session()
    if not st.session_state.authenticated: login_page(); return
    sidebar()
    page = st.session_state.page
    if   "Overview"        in page: page_overview()
    elif "Live Detection"  in page: page_live_detection()
    elif "Analytics"       in page: page_analytics()
    elif "Batch Upload"    in page: page_batch_upload()
    elif "Alerts"          in page: page_alerts()
    elif "User Management" in page: page_user_management()

if __name__ == "__main__": main()
