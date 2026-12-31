"""RAGFlow AI: Streamlit app entry point.

Start it with:  streamlit run frontend/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# `streamlit run frontend/streamlit_app.py` puts only frontend/ on the path; add the project root too.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from frontend import ui  # noqa: E402
from frontend.views import analytics, chat, dashboard, documents, login, retrieval_lab, settings  # noqa: E402

st.set_page_config(page_title=ui.APP_NAME, page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()
ui.restore_session()

if ui.current_user() is None:
    page = st.navigation([st.Page(login.render, title="Sign in", icon=":material/login:", url_path="login")], position="hidden")
else:
    page = st.navigation(
        {
            "Workspace": [
                st.Page(dashboard.render, title="Dashboard", icon=":material/dashboard:", url_path="dashboard", default=True),
                st.Page(documents.render, title="Documents", icon=":material/description:", url_path="documents"),
                st.Page(chat.render, title="Chat", icon=":material/chat:", url_path="chat"),
            ],
            "Insights": [
                st.Page(analytics.render, title="Analytics", icon=":material/monitoring:", url_path="analytics"),
                st.Page(retrieval_lab.render, title="Retrieval Lab", icon=":material/travel_explore:", url_path="retrieval-lab"),
            ],
            "Account": [st.Page(settings.render, title="Settings", icon=":material/settings:", url_path="settings")],
        }
    )
    with st.sidebar:
        st.markdown(f'<div class="rf-brand">🧠 {ui.APP_NAME}</div><div class="rf-muted">{ui.esc(ui.TAGLINE)}</div>', unsafe_allow_html=True)
        user = ui.current_user() or {}
        st.divider()
        st.markdown(f"**{ui.esc(user.get('name'))}**<br><span class='rf-muted'>{ui.email_text(user.get('email'))}</span>", unsafe_allow_html=True)

ui.flush_cookie()
page.run()
