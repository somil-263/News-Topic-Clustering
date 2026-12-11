# 📰 Unsupervised News Topic Clustering & Analyzer

An end-to-end **Unsupervised NLP & Machine Learning** pipeline and interactive **Streamlit** web application that discovers latent news topics from raw text without using labeled training data.

🔗 **Live Demo:** [Streamlit App](https://news-topic-clustering.streamlit.app/)

---

## 📌 Overview
Organizing large volumes of unstructured text manually does not scale. This project builds a true unsupervised clustering pipeline on the **BBC News dataset** (2,126 deduplicated articles across 5 domains: *Business, Entertainment, Politics, Sport,* and *Tech*). Category labels are completely hidden during feature extraction and clustering, and are used strictly for post-hoc evaluation.

---

## ⚙️ ML Pipeline & Architecture

1. **Data Deduplication & Cleaning:** Removed 99 duplicate articles (`2,225` → `2,126` unique documents) and normalized raw text.
2. **TF-IDF Vectorization:** Converted articles into a `(2126, 3000)` sparse matrix using unigrams & bigrams (`ngram_range=(1, 2)`), English stop-word removal, `min_df=3`, and `max_df=0.85`.
3. **Latent Semantic Analysis (`TruncatedSVD`):** Compressed the 3,000-dimensional sparse TF-IDF space into **100 dense semantic components** to capture synonym relationships without mean-centering memory overhead.
4. **L2 Normalization:** Normalized LSA vectors so Euclidean distance in K-Means aligns with **Cosine Similarity**.
5. **K-Means Clustering (`K=5`, `n_init=20`):** Grouped articles into 5 topic clusters and extracted top keywords per cluster by inverse-transforming cluster centroids back to TF-IDF vocabulary space.

---

## 📊 Evaluation Metrics

Evaluated against hidden ground-truth BBC categories:

| Metric | Score | What It Measures |
| :--- | :---: | :--- |
| **Adjusted Rand Index (ARI)** | **0.9128** | Cluster agreement with true categories adjusted for chance |
| **Normalized Mutual Info (NMI)** | **0.8837** | Mutual information shared between predicted clusters and true labels |
| **Silhouette Score (100D LSA)** | **0.0713** | Intra-cluster cohesion vs. separation in 100-dimensional semantic space |

---

## 🖥️ Streamlit App Features
* **Real-Time Topic Classification:** Paste any news headline or full article (or test built-in samples across all 5 domains) to assign its topic cluster instantly.
* **Automated Keyword Extraction:** Displays the top 10 defining TF-IDF keywords for the predicted cluster.
* **2D LSA Topic Map:** Projects the user's article onto a 2D `TruncatedSVD` scatter plot alongside all 2,126 BBC articles.

---

## 📂 Repository Structure

```text
News-Topic-Clustering/
├── app.py                        # Streamlit web application for live inference & 2D visualization
├── news-topic-clustering.ipynb   # End-to-end EDA, TF-IDF, TruncatedSVD, K-Means & evaluation notebook
├── news_artifacts.joblib         # Serialized TF-IDF vectorizer, SVD models, Normalizer & K-Means model
└── requirements.txt              # Python dependencies for deployment
