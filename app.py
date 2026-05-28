"""
Streamlit app — RF Classifier (Iris) + RF Regressor (Salary) with GridSearchCV
Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, KFold
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    mean_absolute_error, mean_squared_error, r2_score
)

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(page_title="Random Forest App", page_icon="🌲", layout="wide")
st.title("🌲 Random Forest — Classifier & Regressor with Hyperparameter Tuning")

# ── Tab layout ────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["🌸 Classifier — Iris", "💰 Regressor — Salary"])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — CLASSIFIER
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.header("Random Forest Classifier — Iris Dataset")

    # Load data
    iris = load_iris()
    df_iris = pd.DataFrame(iris.data, columns=iris.feature_names)
    df_iris['target_species'] = iris.target
    class_names = list(iris.target_names)

    # Dataset preview
    with st.expander("📊 Dataset Preview"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", df_iris.shape[0])
        c2.metric("Columns", df_iris.shape[1])
        c3.metric("Missing Values", int(df_iris.isnull().sum().sum()))
        st.dataframe(df_iris.head(10), use_container_width=True)
        st.write("**Class Distribution:**")
        st.dataframe(
            df_iris['target_species']
            .map({i: n for i, n in enumerate(class_names)})
            .value_counts().rename_axis("Species").reset_index(name="Count"),
            hide_index=True, use_container_width=True
        )

    # Sidebar — classifier params
    st.sidebar.header("🌸 Classifier — Param Grid")
    n_est_c   = st.sidebar.multiselect("n_estimators",      [50, 100, 200], default=[50, 100])
    max_d_c   = st.sidebar.multiselect("max_depth",         ["None", 5, 10], default=["None", 5])
    mss_c     = st.sidebar.multiselect("min_samples_split", [2, 5, 10],     default=[2, 5])
    msl_c     = st.sidebar.multiselect("min_samples_leaf",  [1, 2, 4],      default=[1, 2])
    mf_c      = st.sidebar.multiselect("max_features",      ["sqrt", "log2"], default=["sqrt"])
    crit_c    = st.sidebar.multiselect("criterion",         ["gini", "entropy"], default=["gini"])
    test_sz_c = st.sidebar.slider("Test Size (Classifier)", 0.1, 0.4, 0.2, 0.05)
    run_c     = st.sidebar.button("🚀 Train Classifier")

    if run_c:
        if not all([n_est_c, max_d_c, mss_c, msl_c, mf_c, crit_c]):
            st.warning("Please select at least one value for each parameter.")
            st.stop()

        x = df_iris.drop(columns=['target_species'])
        y = df_iris['target_species']
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_sz_c, random_state=42, stratify=y
        )

        param_grid = {
            'n_estimators':      n_est_c,
            'max_depth':         [None if v == "None" else v for v in max_d_c],
            'min_samples_split': mss_c,
            'min_samples_leaf':  msl_c,
            'max_features':      mf_c,
            'criterion':         crit_c,
        }

        with st.spinner("Running GridSearchCV for Classifier…"):
            gs = GridSearchCV(
                RandomForestClassifier(random_state=42),
                param_grid,
                scoring='accuracy',
                cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
                n_jobs=-1
            )
            gs.fit(x_train, y_train)

        m = gs.best_estimator_
        y_pred = m.predict(x_test)

        # Metrics
        st.subheader("Results")
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Test Accuracy",  f"{accuracy_score(y_test, y_pred)*100:.1f}%")
        mc2.metric("Best CV Score",  f"{gs.best_score_*100:.1f}%")
        mc3.metric("Combinations Tried", len(gs.cv_results_['params']))

        # Best params
        st.subheader("Best Hyperparameters")
        st.json(gs.best_params_)

        col1, col2 = st.columns(2)

        # Confusion matrix
        with col1:
            st.subheader("Confusion Matrix")
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d",
                        xticklabels=class_names, yticklabels=class_names,
                        cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
            st.pyplot(fig); plt.close()

        # Feature importances
        with col2:
            st.subheader("Feature Importances")
            fi = pd.Series(m.feature_importances_, index=iris.feature_names).sort_values()
            fig, ax = plt.subplots(figsize=(5, 4))
            fi.plot.barh(ax=ax, color="#2dd4bf")
            ax.set_xlabel("Importance")
            st.pyplot(fig); plt.close()

        # Classification report
        st.subheader("Classification Report")
        report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
        st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

        # CV score distribution
        st.subheader("CV Score Distribution")
        scores = pd.DataFrame(gs.cv_results_)['mean_test_score'].sort_values(ascending=False).values
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(scores, color="#2dd4bf", linewidth=2)
        ax.fill_between(range(len(scores)), scores, alpha=0.15, color="#2dd4bf")
        ax.axhline(gs.best_score_, linestyle="--", color="#f59e0b",
                   linewidth=1.5, label=f"Best: {gs.best_score_:.4f}")
        ax.set_xlabel("Candidate"); ax.set_ylabel("Mean CV Accuracy")
        ax.legend(); st.pyplot(fig); plt.close()

        # Predict custom input
        st.subheader("🔮 Predict Species")
        cols = st.columns(4)
        vals = [cols[i].number_input(iris.feature_names[i], 0.0, 10.0,
                float(x.mean().iloc[i]), 0.1, key=f"c{i}") for i in range(4)]
        if st.button("Predict Species"):
            pred = m.predict(pd.DataFrame([vals], columns=iris.feature_names))[0]
            proba = m.predict_proba(pd.DataFrame([vals], columns=iris.feature_names))[0]
            st.success(f"Predicted: **{class_names[pred].upper()}**")
            st.dataframe(pd.DataFrame({"Species": class_names,
                         "Probability": [f"{p*100:.1f}%" for p in proba]}),
                         hide_index=True, use_container_width=True)
    else:
        st.info("👈 Set the parameter grid in the sidebar and click **Train Classifier**.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — REGRESSOR
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.header("Random Forest Regressor — Salary Dataset")

    @st.cache_data
    def load_salary():
        return pd.read_csv("Salary.csv")

    try:
        df_sal = load_salary()
    except FileNotFoundError:
        st.error("Salary.csv not found. Place it in the same folder as app.py.")
        st.stop()

    # Dataset preview
    with st.expander("📊 Dataset Preview"):
        c1, c2, c3 = st.columns(3)
        c1.metric("Rows", df_sal.shape[0])
        c2.metric("Columns", df_sal.shape[1])
        c3.metric("Missing Values", int(df_sal.isnull().sum().sum()))
        st.dataframe(df_sal, use_container_width=True)
        st.dataframe(df_sal.describe().round(2), use_container_width=True)

    # Sidebar — regressor params
    st.sidebar.markdown("---")
    st.sidebar.header("💰 Regressor — Param Grid")
    n_est_r = st.sidebar.multiselect("n_estimators ",      [50, 100, 200], default=[50, 100])
    max_d_r = st.sidebar.multiselect("max_depth ",         ["None", 5, 10, 20], default=["None", 5])
    mss_r   = st.sidebar.multiselect("min_samples_split ", [2, 5, 10],     default=[2, 5])
    msl_r   = st.sidebar.multiselect("min_samples_leaf ",  [1, 2, 4],      default=[1, 2])
    mf_r    = st.sidebar.multiselect("max_features ",      ["sqrt", "log2", "None"], default=["sqrt"])
    test_sz_r = st.sidebar.slider("Test Size (Regressor)", 0.1, 0.4, 0.2, 0.05)
    run_r   = st.sidebar.button("🚀 Train Regressor")

    if run_r:
        if not all([n_est_r, max_d_r, mss_r, msl_r, mf_r]):
            st.warning("Please select at least one value for each parameter.")
            st.stop()

        x = df_sal.drop(columns=["Salary"])
        y = df_sal["Salary"]
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=test_sz_r, random_state=42
        )

        param_grid = {
            'n_estimators':      n_est_r,
            'max_depth':         [None if v == "None" else v for v in max_d_r],
            'min_samples_split': mss_r,
            'min_samples_leaf':  msl_r,
            'max_features':      [None if v == "None" else v for v in mf_r],
        }

        with st.spinner("Running GridSearchCV for Regressor…"):
            gs = GridSearchCV(
                RandomForestRegressor(random_state=42),
                param_grid,
                scoring='r2',
                cv=KFold(n_splits=5, shuffle=True, random_state=42),
                n_jobs=-1
            )
            gs.fit(x_train, y_train)

        m = gs.best_estimator_
        y_pred = m.predict(x_test)

        mae  = mean_absolute_error(y_test, y_pred)
        mse  = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_test, y_pred)

        # Metrics
        st.subheader("Results")
        mr1, mr2, mr3, mr4, mr5 = st.columns(5)
        mr1.metric("R² Score",  f"{r2:.4f}")
        mr2.metric("MAE",       f"${mae:,.0f}")
        mr3.metric("RMSE",      f"${rmse:,.0f}")
        mr4.metric("Best CV R²",f"{gs.best_score_:.4f}")
        mr5.metric("Combinations Tried", len(gs.cv_results_['params']))

        # Best params
        st.subheader("Best Hyperparameters")
        st.json(gs.best_params_)

        col1, col2 = st.columns(2)

        # Actual vs Predicted
        with col1:
            st.subheader("Actual vs Predicted")
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(y_test, y_pred, color="#2dd4bf", edgecolors="#0d9488", alpha=0.8, s=80)
            lims = [min(y_test.min(), y_pred.min()) - 5000,
                    max(y_test.max(), y_pred.max()) + 5000]
            ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
            ax.set_xlabel("Actual Salary ($)"); ax.set_ylabel("Predicted Salary ($)")
            ax.legend(); st.pyplot(fig); plt.close()

        # Residuals
        with col2:
            st.subheader("Residuals Plot")
            residuals = y_test.values - y_pred
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.scatter(y_pred, residuals, color="#f59e0b", edgecolors="#d97706", alpha=0.8, s=80)
            ax.axhline(0, linestyle="--", color="red", linewidth=1.5)
            ax.set_xlabel("Predicted Salary ($)"); ax.set_ylabel("Residual ($)")
            st.pyplot(fig); plt.close()

        # Salary vs Experience curve
        st.subheader("Salary vs Years of Experience")
        x_range = np.linspace(df_sal["YearsExperience"].min(),
                              df_sal["YearsExperience"].max(), 200).reshape(-1, 1)
        y_range = m.predict(pd.DataFrame(x_range, columns=x.columns))
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.scatter(df_sal["YearsExperience"], df_sal["Salary"],
                   color="#94a3b8", label="Actual Data", zorder=3)
        ax.plot(x_range, y_range, color="#2dd4bf", linewidth=2.5, label="RF Prediction")
        ax.set_xlabel("Years of Experience"); ax.set_ylabel("Salary ($)")
        ax.legend(); st.pyplot(fig); plt.close()

        # Predictions table
        st.subheader("Test Set Predictions")
        res_df = x_test.copy()
        res_df["Actual Salary"]    = y_test.values
        res_df["Predicted Salary"] = y_pred.round(0)
        res_df["Error ($)"]        = (y_test.values - y_pred).round(0)
        st.dataframe(res_df.reset_index(drop=True), use_container_width=True)

        # CV score distribution
        st.subheader("CV Score Distribution")
        scores = pd.DataFrame(gs.cv_results_)['mean_test_score'].sort_values(ascending=False).values
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(scores, color="#2dd4bf", linewidth=2)
        ax.fill_between(range(len(scores)), scores, alpha=0.15, color="#2dd4bf")
        ax.axhline(gs.best_score_, linestyle="--", color="#f59e0b",
                   linewidth=1.5, label=f"Best R²: {gs.best_score_:.4f}")
        ax.set_xlabel("Candidate"); ax.set_ylabel("Mean CV R²")
        ax.legend(); st.pyplot(fig); plt.close()

        # Predict custom input
        st.subheader("🔮 Predict Salary")
        years = st.number_input("Years of Experience", 0.0, 20.0, 5.0, 0.5)
        if st.button("Predict Salary"):
            pred = m.predict(pd.DataFrame([[years]], columns=x.columns))[0]
            st.success(f"Predicted Salary: **${pred:,.0f}**")
    else:
        st.info("👈 Set the parameter grid in the sidebar and click **Train Regressor**.")