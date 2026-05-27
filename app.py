"""
Simple Streamlit app — Random Forest on Iris Dataset
Run: streamlit run app_iris.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="RF Iris Classifier", page_icon="🌿")
st.title("🌿 Random Forest — Iris Dataset")

# ── Load data ────────────────────────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target_species'] = iris.target
class_names = list(iris.target_names)

# ── Dataset Preview ──────────────────────────────────────────────────────────
st.subheader("Dataset Preview")
col1, col2, col3 = st.columns(3)
col1.metric("Rows", df.shape[0])
col2.metric("Columns", df.shape[1])
col3.metric("Classes", len(class_names))

st.dataframe(df.head(10), use_container_width=True)

st.write("**Missing Values:**", df.isnull().sum().sum())
st.write("**Class Distribution:**")
st.dataframe(
    df['target_species'].map({i: n for i, n in enumerate(class_names)})
    .value_counts().rename_axis("Species").reset_index(name="Count"),
    use_container_width=True,
    hide_index=True
)

# ── Sidebar — model settings ─────────────────────────────────────────────────
st.sidebar.header("Model Settings")
n_estimators = st.sidebar.slider("n_estimators", 10, 300, 100, 10)
max_depth     = st.sidebar.selectbox("max_depth", [None, 3, 5, 10, 20])
max_features  = st.sidebar.selectbox("max_features", ["sqrt", "log2", None])
test_size     = st.sidebar.slider("Test Size", 0.1, 0.4, 0.2, 0.05)
run           = st.sidebar.button("🚀 Train Model")

# ── Train & Evaluate ─────────────────────────────────────────────────────────
if run:
    x = df.drop(columns=['target_species'])
    y = df['target_species']

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=42, stratify=y
    )

    m = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=max_features,
        random_state=42
    )
    m.fit(x_train, y_train)
    y_pred = m.predict(x_test)

    # ── Metrics ───────────────────────────────────────────────────────────
    st.subheader("Results")
    c1, c2 = st.columns(2)
    c1.metric("Accuracy Score", f"{accuracy_score(y_test, y_pred)*100:.1f}%")
    c2.metric("Test Samples",   len(y_test))

    # ── Confusion Matrix ──────────────────────────────────────────────────
    st.subheader("Confusion Matrix")
    fig, ax = plt.subplots(figsize=(5, 3))
    sns.heatmap(
        confusion_matrix(y_test, y_pred), annot=True, fmt="d",
        xticklabels=class_names, yticklabels=class_names,
        cmap="Blues", ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig); plt.close()

    # ── Classification Report ─────────────────────────────────────────────
    st.subheader("Classification Report")
    report = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True
    )
    st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

    # ── Feature Importances ───────────────────────────────────────────────
    st.subheader("Feature Importances")
    fi = pd.Series(m.feature_importances_, index=iris.feature_names).sort_values()
    fig, ax = plt.subplots(figsize=(5, 3))
    fi.plot.barh(ax=ax, color="#2dd4bf")
    ax.set_xlabel("Importance")
    st.pyplot(fig); plt.close()

else:
    st.info("👈 Set parameters in the sidebar and click **Train Model**.")