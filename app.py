import streamlit as st
import pandas as pd
import json

from src.data_loader import load_data
from src.preprocessing import merge_data
from src.feature_engineering import create_features
from src.recommender import recommend
from src.clustering import cluster_data

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------
st.set_page_config(
    page_title="E-Commerce ML App",
    page_icon="🛍️",
    layout="wide"
)

# ---------------------------------------------------
# LOAD DATA (CACHED)
# ---------------------------------------------------
@st.cache_data
def load_full_data():
    orders, items, products, reviews = load_data()
    df = merge_data(orders, items, products, reviews)
    df = create_features(df)
    df = df.select_dtypes(include=["number"])
    return df

df = load_full_data()

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------
st.title("🛍️ Smart E-Commerce ML System")
st.caption("Prediction • Recommendation • Clustering • Insights")

# ---------------------------------------------------
# SIDEBAR CONTROLS
# ---------------------------------------------------
st.sidebar.header("⚙️ Controls")

sample_size = st.sidebar.slider("Sample Size", 100, min(5000, len(df)), 2000)
filtered_df = df.sample(sample_size, random_state=42)

st.sidebar.markdown("---")
show_data = st.sidebar.checkbox("Show Data Preview")

# ---------------------------------------------------
# LOAD RESULTS
# ---------------------------------------------------
try:
    with open("outputs/results.json") as f:
        results = json.load(f)
except:
    results = None

# ---------------------------------------------------
# TABS
# ---------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Dashboard",
    "🔮 Prediction",
    "🎯 Recommendation",
    "📉 Clustering"
])

# ===================================================
# 📊 DASHBOARD
# ===================================================
with tab1:
    st.subheader("📊 Model Performance")

    if results:
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", f"{results['classification']['accuracy']:.2f}")
        c2.metric("F1 Score", f"{results['classification']['f1_score']:.2f}")
        c3.metric("RMSE", f"{results['regression']['rmse']:.2f}")
        c4.metric("R² Score", f"{results['regression']['r2_score']:.2f}")
    else:
        st.warning("Run main.py first to generate results.")

    st.markdown("---")

    st.subheader("📈 Visual Insights")

    col1, col2 = st.columns(2)

    with col1:
        st.image("outputs/plots/confusion.png", caption="Confusion Matrix")
        st.image("outputs/plots/distribution.png", caption="Rating Distribution")

    with col2:
        st.image("outputs/plots/feature_importance.png", caption="Feature Importance")
        st.image("outputs/plots/model_comparison.png", caption="Model Comparison")

    if show_data:
        st.subheader("📄 Data Preview")
        st.dataframe(filtered_df.head())

# ===================================================
# 🔮 PREDICTION
# ===================================================
with tab2:
    st.subheader("🔮 Review Prediction")

    col1, col2 = st.columns(2)

    with col1:
        hour = st.slider("Order Hour", 0, 23, 12)
        price = st.number_input("Approx Price", 0.0, 1000.0, 50.0)

    with col2:
        st.info("This section can be connected to trained models.")

    if st.button("Predict"):
        st.success("Prediction module ready (connect model for real output)")
        st.write({
            "input_hour": hour,
            "input_price": price
        })

# ===================================================
# 🎯 RECOMMENDATION
# ===================================================
with tab3:
    st.subheader("🎯 Product Recommendation Engine")

    col1, col2 = st.columns([2, 1])

    with col1:
        index = st.slider("Select Product Index", 0, len(filtered_df)-1, 0)

    with col2:
        top_n = st.selectbox("Top N", [3, 5, 10], index=1)

    if st.button("Get Recommendations"):
        recs = recommend(
            filtered_df.drop(["review_score", "is_good_review"], axis=1),
            index
        )

        st.success("Top Recommendations")

        rec_df = pd.DataFrame(recs[:top_n], columns=["Index", "Similarity"])
        st.dataframe(rec_df)

# ===================================================
# 📉 CLUSTERING
# ===================================================
with tab4:
    st.subheader("📉 Clustering Analysis")

    clusters = cluster_data(
        filtered_df.drop(["review_score", "is_good_review"], axis=1)
    )

    st.write("Cluster Distribution:")
    st.bar_chart(pd.Series(clusters).value_counts())

    st.image("outputs/plots/clusters.png", caption="Cluster Visualization")

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit | ML System Demo")