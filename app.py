import json
from typing import Optional

import streamlit as st

from automl_app.data_io import read_csv_with_fallback
from automl_app.display import render_data_visualization, show_dataframe
from automl_app.pycaret_runner import MultiTrainResult, TrainResult, model_family_ids, run_multi_experiments, train_pycaret_automl
from automl_app.task import infer_task_type


st.set_page_config(page_title="Basic AutoML (Streamlit)", layout="wide")
st.title("AutoML App")
st.caption("Upload a CSV, pick a target, and run PyCaret AutoML.")


with st.sidebar:
    st.subheader("Data")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])
    sep = st.selectbox("CSV separator", options=[",", ";", "\t", "|"], index=0)
    encoding = st.selectbox("Encoding", options=["auto", "utf-8", "utf-8-sig", "cp1252", "latin-1"], index=0)

    st.divider()
    st.subheader("Training")
    test_size = st.slider("Holdout test size", min_value=0.1, max_value=0.4, value=0.2, step=0.05)
    cv_folds = st.slider("CV folds", min_value=3, max_value=10, value=5, step=1)
    random_state = st.number_input("Random seed", min_value=0, max_value=1_000_000, value=42, step=1)

    mode = st.radio("Mode", options=["Single experiment", "Multi experiments (A/B)"], index=0)

    fam_tree = True
    fam_linear = True
    fam_distance = True
    fam_svm = False
    fam_bayes = False
    auto_pre = True

    if mode == "Single experiment":
        st.divider()
        st.subheader("Model families")
        st.caption("Select which model families PyCaret is allowed to try (best-effort across versions).")
        fam_tree = st.checkbox("Tree models", value=True)
        fam_linear = st.checkbox("Linear models", value=True)
        fam_distance = st.checkbox("Distance models (KNN)", value=True)
        fam_svm = st.checkbox("SVM", value=False)
        fam_bayes = st.checkbox("Bayes (NB) [classification]", value=False)

        st.caption("Preprocessing")
        auto_pre = st.toggle("Auto preprocessing by family", value=True)

    with st.expander("Experiment / preprocessing settings", expanded=False):
        st.caption("These options are passed into PyCaret `setup()` when supported by your installed version.")

        suggested_normalize = fam_linear or fam_svm or fam_distance
        normalize = st.checkbox(
            "Normalize",
            value=bool(suggested_normalize) if auto_pre else False,
            disabled=bool(auto_pre),
            help="When Auto preprocessing is ON, this is set automatically based on selected model families.",
        )
        transformation = st.checkbox("Transformation", value=False)
        pca = st.checkbox("PCA", value=False)
        feature_selection = st.checkbox("Feature selection", value=False)
        remove_multicollinearity = st.checkbox("Remove multicollinearity", value=False)
        ignore_low_variance = st.checkbox("Ignore low variance", value=False)

        imputation_type = st.selectbox("Imputation type", options=["simple", "iterative"], index=0)

        setup_options = {
            "normalize": normalize,
            "transformation": transformation,
            "pca": pca,
            "feature_selection": feature_selection,
            "remove_multicollinearity": remove_multicollinearity,
            "ignore_low_variance": ignore_low_variance,
            "imputation_type": imputation_type,
        }


if not uploaded:
    st.info("Upload a CSV to get started.")
    st.stop()


try:
    df, used_encoding = read_csv_with_fallback(uploaded, sep=sep, encoding=encoding)
except Exception as e:
    st.error(f"Failed to read CSV: {e}")
    st.info("Try setting Encoding to `cp1252` or `latin-1` (common for Windows/Excel CSVs).")
    st.stop()

if encoding == "auto":
    st.caption(f"Loaded with encoding: **{used_encoding}**")

with st.expander("Data profiling (st_profile_report)", expanded=False):
    st.caption("Generate an EDA profile report for the uploaded dataset.")
    if st.button("Generate profile report"):
        try:
            from streamlit_pandas_profiling import st_profile_report
            from ydata_profiling import ProfileReport

            with st.spinner("Generating profile report..."):
                profile = ProfileReport(df, minimal=True, explorative=True)
                st.session_state["profile_report"] = profile
        except Exception as e:
            st.error(f"Profiling is not available: {e}")
            st.info("Install with: `pip install ydata-profiling streamlit-pandas-profiling`")

    profile = st.session_state.get("profile_report")
    if profile is not None:
        try:
            from streamlit_pandas_profiling import st_profile_report

            st_profile_report(profile)
        except Exception as e:
            st.error(f"Failed to render profile report: {e}")


left, right = st.columns([1.2, 1])
with left:
    st.subheader("Preview")
    st.write(f"Rows: **{len(df):,}** | Columns: **{df.shape[1]}**")
    show_dataframe(df.head(50))

with right:
    st.subheader("Target")
    target = st.selectbox("Select target column", options=list(df.columns), index=len(df.columns) - 1)

    y = df[target]
    inferred = infer_task_type(y.dropna())
    st.write(f"Inferred task: **{inferred}**")

    st.caption("Tip: for numeric targets with few unique values, this app will treat it as classification.")

st.divider()

render_data_visualization(df, target, inferred)

train_col, result_col = st.columns([0.9, 1.1])
with train_col:
    st.subheader("Train")
    min_rows = 30 if inferred == "regression" else 50
    if len(df.dropna(subset=[target])) < min_rows:
        st.warning(f"Not enough non-null target rows (need ~{min_rows}+).")
        st.stop()

    if st.button("Run AutoML", type="primary"):
        with st.spinner("Training models and selecting the best one..."):
            try:
                families = model_family_ids(inferred)
                selected_ids = []
                if fam_tree:
                    selected_ids += families.get("tree", [])
                if fam_linear:
                    selected_ids += families.get("linear", [])
                if fam_distance:
                    selected_ids += families.get("distance", [])
                if fam_svm:
                    selected_ids += families.get("svm", [])
                if fam_bayes:
                    selected_ids += families.get("bayes", [])

                selected_ids = sorted(set(selected_ids))
                include_models = selected_ids or None

                # Model-aware defaults (can be overridden by manual setup_options)
                model_aware = {}
                if auto_pre:
                    if fam_linear or fam_svm or fam_distance:
                        model_aware["normalize"] = True
                    if fam_tree and not (fam_linear or fam_svm or fam_distance):
                        model_aware["normalize"] = False

                merged_setup_options = {**model_aware, **setup_options}

                if mode == "Single experiment":
                    res = train_pycaret_automl(
                        df,
                        target=target,
                        test_size=float(test_size),
                        cv_folds=int(cv_folds),
                        random_state=int(random_state),
                        setup_options=merged_setup_options,
                        include_models=include_models,
                        experiment_name="Experiment",
                    )
                    st.session_state["train_result"] = res
                else:
                    exps = [
                        {
                            "name": "Experiment A (Tree pipeline)",
                            "include_models": sorted(set(families.get("tree", []))),
                            "setup_options": {**setup_options, "normalize": False},
                        },
                        {
                            "name": "Experiment B (Linear/Distance pipeline)",
                            "include_models": sorted(set(families.get("linear", []) + families.get("distance", []) + families.get("svm", []))),
                            "setup_options": {**setup_options, "normalize": True},
                        },
                    ]
                    res = run_multi_experiments(
                        df,
                        target=target,
                        test_size=float(test_size),
                        cv_folds=int(cv_folds),
                        random_state=int(random_state),
                        experiments=exps,
                    )
                    st.session_state["train_result"] = res
            except Exception as e:
                st.error(f"Training failed: {e}")

with result_col:
    st.subheader("Results")
    res = st.session_state.get("train_result")
    if not res:
        st.info("Run AutoML to see results.")
        st.stop()

    if type(res).__name__ == "MultiTrainResult":
        best = res.best_experiment
        st.write(f"Best experiment: **{best.experiment_name}**")
        st.write(f"Best model: **{best.best_name}**")

        tabs = st.tabs([e.experiment_name for e in res.experiments])
        for t, e in zip(tabs, res.experiments):
            with t:
                st.write(f"Best model: **{e.best_name}**")
                st.write("Holdout metrics")
                st.json(e.holdout_metrics)
                st.write("Experiment / preprocessing config")
                show_dataframe(e.setup_summary)
                st.write("Leaderboard")
                show_dataframe(e.leaderboard)

                st.divider()
                st.subheader("Download")
                st.download_button(
                    "Download trained PyCaret model (.pkl)",
                    data=e.model_bytes,
                    file_name=f"pycaret_model_{e.task_type}_{e.target}_{e.experiment_name}.pkl".replace(" ", "_"),
                    mime="application/octet-stream",
                    key=f"dl_model_{e.experiment_name}",
                )
    else:
        res_single: TrainResult = res
        if res_single.target != target:
            st.info("Run AutoML to see results.")
            st.stop()

        st.write(f"Best model: **{res_single.best_name}**")

        st.write("Holdout metrics")
        st.json(res_single.holdout_metrics)

        st.write("Experiment / preprocessing config")
        show_dataframe(res_single.setup_summary)

        st.write("Leaderboard")
        show_dataframe(res_single.leaderboard)

        st.divider()
        st.subheader("Download")
        st.download_button(
            "Download trained PyCaret model (.pkl)",
            data=res_single.model_bytes,
            file_name=f"pycaret_model_{res_single.task_type}_{res_single.target}.pkl",
            mime="application/octet-stream",
        )

        meta = {
            "task_type": res_single.task_type,
            "target": res_single.target,
            "best_model": res_single.best_name,
            "holdout_metrics": res_single.holdout_metrics,
        }
        st.download_button(
            "Download training summary (.json)",
            data=json.dumps(meta, indent=2).encode("utf-8"),
            file_name=f"automl_summary_{res_single.task_type}_{res_single.target}.json",
            mime="application/json",
        )