"""Sign-in and account creation."""

from __future__ import annotations

import streamlit as st

from frontend import ui
from frontend.api_client import ApiError


def render() -> None:
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        st.markdown(f'<div class="rf-hero"><h1>🧠 {ui.APP_NAME}</h1><p>{ui.esc(ui.TAGLINE)}</p></div>', unsafe_allow_html=True)
        st.markdown(
            "**Upload** PDF, Word, text and Markdown files, then **ask questions** in plain language. "
            "Every answer is written from your own documents and comes with **citations**: file name, page "
            "number and the exact passage it was based on.\n\n"
            "- Hybrid search: meaning (embeddings) plus exact words (BM25)\n"
            "- Runs locally with Ollama: your documents stay on your machine\n"
            "- A clear \"I couldn't find that\" instead of made-up answers\n"
            "- Retrieval debugging and analytics built in"
        )
    with right:
        try:
            ui.client().health()
        except ApiError as error:
            st.warning(error.message, icon="⚠️")
        tab_in, tab_up = st.tabs(["Sign in", "Create account"])
        with tab_in:
            with st.form("login_form"):
                email = st.text_input("E-mail", key="login_email")
                password = st.text_input("Password", type="password", key="login_password")
                submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
            if submitted:
                try:
                    ui.sign_in(ui.client().login(email, password))
                    st.rerun()
                except ApiError as error:
                    ui.show_error(error)
        with tab_up:
            with st.form("register_form"):
                name = st.text_input("Your name", key="reg_name")
                email_new = st.text_input("E-mail", key="reg_email")
                password_new = st.text_input("Password", type="password", key="reg_password", help="At least 8 characters, with letters and numbers.")
                submitted_up = st.form_submit_button("Create account", type="primary", width="stretch")
            st.caption("The first account created on a new installation becomes the administrator.")
            if submitted_up:
                try:
                    ui.sign_in(ui.client().register(email_new, name, password_new))
                    st.rerun()
                except ApiError as error:
                    ui.show_error(error)
