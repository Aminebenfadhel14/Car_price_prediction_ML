import pickle
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import streamlit as st


MODEL_PATH = "model.pkl"


@st.cache_resource
def load_bundle(path: str) -> Dict[str, Any]:
    with open(path, "rb") as f:
        return pickle.load(f)


def pretty_label(col: str) -> str:
    return col.replace("_", " ").strip().title()


def main():
    st.set_page_config(page_title="Real Estate Price Predictor (TND)", layout="wide")

    st.markdown(
        """
        <style>
          .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
          .big-title { font-size: 2.0rem; font-weight: 700; margin-bottom: 0.25rem; }
          .subtle { color: rgba(49,51,63,.7); }
          .pill { display:inline-block; padding: .25rem .6rem; border-radius: 999px; background: rgba(0,0,0,.05); margin-right:.35rem; }
          .pred-box { padding: 1rem; border-radius: 14px; border: 1px solid rgba(49,51,63,.15); background: rgba(0,0,0,.02); }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="big-title">Real Estate Price Predictor (TND)</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtle">Predict property prices based on Area, Governorate, and Number of Pieces.</div>', unsafe_allow_html=True)
    st.write("")

    # Load model
    try:
        bundle = load_bundle(MODEL_PATH)
    except FileNotFoundError:
        st.error("model.pkl not found. Run `python train_model.py` first.")
        st.stop()

    pipe = bundle["pipeline"]
    meta = bundle["meta"]

    # Hard safety: never show/use price_eur even if old model
    selected_features = [f for f in meta["selected_features"] if f != "price_eur"]

    with st.sidebar:
        st.header("Model")
        st.markdown("**Task:** `regression`")
        st.markdown("**Target:** `price_tnd`")
        st.divider()

        st.subheader("Features used")
        for f in selected_features:
            st.markdown(f"- `{f}`")

        st.divider()
        if st.button("Reset inputs", use_container_width=True):
            st.session_state.clear()
            st.rerun()

    left, right = st.columns([1, 1], gap="large")

    with left:
        st.subheader("Property Details")

        with st.form("predict_form", clear_on_submit=False):
            inputs: Dict[str, Any] = {}

            for col in selected_features:
                label = pretty_label(col)
                help_txt = f"Feature: {col}"

                if col in meta["numeric_features"]:
                    if col.lower() == "area":
                        val = st.number_input(
                            label+" (m²)",
                            value=100.0,
                            step=10.0,
                            format="%.1f",
                            help=help_txt,
                            key=f"num_{col}",
                        )
                    elif col.lower() == "pieces":
                        val = st.number_input(
                            label,
                            value=3.0,
                            step=1.0,
                            format="%.0f",
                            help=help_txt,
                            key=f"num_{col}",
                        )
                    else:
                        val = st.number_input(
                            label,
                            value=0.0,
                            step=1.0,
                            format="%.6f",
                            help=help_txt,
                            key=f"num_{col}",
                        )
                    inputs[col] = float(val)
                else:
                    options = meta.get("categories_map", {}).get(col, [])
                    if options:
                        val = st.selectbox(
                            label,
                            options=options,
                            index=0,
                            help=help_txt,
                            key=f"cat_{col}",
                        )
                        inputs[col] = val
                    else:
                        val = st.text_input(
                            label,
                            value="",
                            help=help_txt,
                            key=f"txt_{col}",
                        )
                        inputs[col] = val

            st.write("")
            submitted = st.form_submit_button("Predict Price", use_container_width=True)

    with right:
        st.subheader("Result")

        if "last_pred" not in st.session_state:
            st.session_state["last_pred"] = None

        if submitted:
            X = pd.DataFrame([inputs])

            try:
                pred = float(pipe.predict(X)[0])
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.stop()

            st.session_state["last_pred"] = pred
            st.session_state["last_inputs"] = X

        # Display prediction box
        st.markdown('<div class="pred-box">', unsafe_allow_html=True)
        if st.session_state["last_pred"] is None:
            st.markdown("**Prediction will appear here.**")
            st.markdown(
                '<span class="pill">Uses top features</span><span class="pill">Price in TND</span><span class="pill">Robust preprocessing</span>',
                unsafe_allow_html=True,
            )
        else:
            st.success(f"Estimated **price_tnd**: **{st.session_state['last_pred']:,.2f}**")

        st.markdown("</div>", unsafe_allow_html=True)

        if st.session_state["last_pred"] is not None:
            with st.expander("Show input payload"):
                st.dataframe(st.session_state["last_inputs"], use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
