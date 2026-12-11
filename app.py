import joblib
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="News Topic Clustering", page_icon="📰", layout="wide")

@st.cache_resource
def load_artifacts():
    return joblib.load("news_artifacts.joblib")

artifacts = load_artifacts()
vector = artifacts["vector"]
decompose = artifacts["decompose"]
normalizer = artifacts["normalizer"]
model = artifacts["model"]
truncated = artifacts["truncated"]
plot_data = artifacts["plot_data"]
clusters = artifacts["clusters"]
topics = artifacts["topics"]
top_words = artifacts["top_words"]

st.title("📰 Unsupervised News Topic Clustering & Analyzer")
st.caption("TF-IDF + TruncatedSVD (LSA) + L2 Normalization + K-Means (ARI: 0.9128 | NMI: 0.8837)")

samples = {
    "Custom Input": "",
    "Sample 1 (Tech)": "Apple and Google unveiled new artificial intelligence chips designed to run large language models directly on smartphones with lower battery consumption.",
    "Sample 2 (Sport)": "The striker scored two goals in the second half to secure a dramatic championship victory in front of a packed stadium.",
    "Sample 3 (Business)": "Central bank officials signaled that interest rates may remain steady as inflation slows and quarterly corporate earnings beat market forecasts.",
    "Sample 4 (Politics)": "Parliament debated the new economic reform bill today as opposition leaders demanded changes to the proposed tax policy before the final vote.",
    "Sample 5 (Entertainment)": "The director's latest sci-fi film topped the weekend box office charts and earned multiple nominations ahead of the annual film awards."
}

col1, col2 = st.columns([1.1, 1])

with col1:
    choice = st.selectbox("Try a sample article or choose Custom Input:", list(samples.keys()))
    article_text = st.text_area(
        "Paste any news article or headline below:",
        value=samples[choice],
        height=200,
        placeholder="Enter news text here..."
    )
    predict_btn = st.button("Classify Topic", type="primary")

    if predict_btn:
        if not article_text.strip():
            st.warning("Please enter some news text first.")
        else:
            tfidf_vec = vector.transform([article_text])
            svd_vec = decompose.transform(tfidf_vec)
            norm_vec = normalizer.transform(svd_vec)

            pred_cluster = int(model.predict(norm_vec)[0])
            pred_topic = topics[pred_cluster]
            user_2d = truncated.transform(norm_vec)[0]

            st.success(f"**Predicted Topic:** {pred_topic} (Cluster {pred_cluster})")
            st.info(f"**Top Keywords in this Cluster:** {top_words[pred_cluster]}")
            st.session_state["user_2d"] = user_2d
            st.session_state["pred_topic"] = pred_topic

with col2:
    st.subheader("2D LSA Topic Space")
    fig, ax = plt.subplots(figsize=(7, 5))
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]

    for cid in range(5):
        mask = clusters == cid
        ax.scatter(
            plot_data[mask, 0],
            plot_data[mask, 1],
            s=18,
            alpha=0.55,
            color=colors[cid],
            label=topics[cid]
        )

    if "user_2d" in st.session_state:
        u_pt = st.session_state["user_2d"]
        ax.scatter(
            u_pt[0],
            u_pt[1],
            s=280,
            color="gold",
            edgecolors="black",
            linewidths=1.5,
            marker="*",
            zorder=10,
            label=f"Your Article ({st.session_state['pred_topic']})"
        )

    ax.set_xlabel("LSA Component 1")
    ax.set_ylabel("LSA Component 2")
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    st.pyplot(fig)
