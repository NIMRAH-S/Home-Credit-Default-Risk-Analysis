import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
OUTPUTS = ROOT / "outputs"
FIGURES = ROOT / "reports" / "figures"


st.set_page_config(page_title="Home Credit Risk Dashboard", layout="wide")
st.title("Home Credit Default Risk Dashboard")

tab1, tab2, tab3 = st.tabs(["Model leaderboard", "Figures", "Notebook viewer"])

with tab1:
    leaderboard_path = OUTPUTS / "leaderboard.csv"
    if not leaderboard_path.exists():
        st.warning("Run `python -m src.run` first to generate model outputs.")
    else:
        board = pd.read_csv(leaderboard_path)
        best = board.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Winning model", str(best["model"]))
        c2.metric("Validation ROC-AUC", f"{best['val_auc']:.4f}")
        c3.metric("Held-out ROC-AUC", f"{best['test_auc']:.4f}")
        c4.metric("Tuned F1", f"{best['tuned_f1']:.4f}")
        st.subheader("Model comparison")
        display = board[
            [
                "model",
                "cv_mean",
                "cv_std",
                "val_auc",
                "test_auc",
                "default_precision",
                "default_recall",
                "default_f1",
                "tuned_precision",
                "tuned_recall",
                "tuned_f1",
                "log_loss",
                "brier",
                "threshold",
            ]
        ].copy()
        st.dataframe(display, width="stretch")
        st.caption("The first row is sorted by validation ROC-AUC. Held-out test data are not used for model selection.")

with tab2:
    figures = sorted(FIGURES.glob("*.png"))
    if not figures:
        st.warning("No figures found. Run `python -m src.run` first.")
    else:
        selected = st.selectbox("Choose figure", [p.stem for p in figures])
        st.image(FIGURES / f"{selected}.png", width="stretch")

with tab3:
    uploaded = st.file_uploader("Upload a Jupyter notebook (.ipynb)", type=["ipynb"])
    notebook_path = ROOT / "notebooks" / "Home_Credit_Workflow.ipynb"
    source_name = "Home_Credit_Workflow.ipynb"

    if uploaded is not None:
        notebook = json.loads(uploaded.getvalue().decode("utf-8"))
        source_name = uploaded.name
    elif notebook_path.exists():
        notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    else:
        notebook = None

    if notebook is not None:
        st.subheader(source_name)
        for index, cell in enumerate(notebook.get("cells", []), start=1):
            source = "".join(cell.get("source", []))
            if cell.get("cell_type") == "markdown":
                st.markdown(source)
            elif cell.get("cell_type") == "code":
                with st.expander(f"Code cell {index}", expanded=False):
                    st.code(source, language="python")
                outputs = cell.get("outputs", [])
                for output in outputs:
                    if "text" in output:
                        st.text("".join(output["text"]))
                    elif "data" in output:
                        data = output["data"]
                        if "text/plain" in data:
                            st.text("".join(data["text/plain"]))
                        if "image/png" in data:
                            st.image(__import__("base64").b64decode(data["image/png"]))
