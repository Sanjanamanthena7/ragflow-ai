"""Retrieval settings, appearance, account and system information."""

from __future__ import annotations

import streamlit as st

from frontend import ui

MODES = ["hybrid", "semantic", "keyword"]


def render() -> None:
    ui.page_header("Settings", "Tune how documents are processed and how answers are found.")
    api = ui.client()
    user = ui.current_user() or {}
    prefs = ui.call(api.get_settings)
    if prefs is None:
        return

    # ------------------------------------------------------------------ RAG settings
    st.markdown("### Retrieval")
    with st.form("settings_form"):
        c1, c2 = st.columns(2)
        chunk_size = c1.number_input("Chunk size (characters)", 200, 4000, int(prefs["chunk_size"]), step=50,
                                     help="Applies to documents uploaded or reprocessed after you save.")
        chunk_overlap = c2.number_input("Chunk overlap (characters)", 0, 1000, int(prefs["chunk_overlap"]), step=10,
                                        help="Text repeated between neighbouring chunks. At most half the chunk size.")
        c3, c4, c5 = st.columns(3)
        top_k = c3.slider("Passages to retrieve (top-k)", 1, 20, int(prefs["top_k"]))
        mode = c4.selectbox("Retrieval mode", MODES, index=MODES.index(prefs["retrieval_mode"]))
        rerank = c5.toggle("Rerank results", value=bool(prefs["use_reranker"]), help="Slower, but usually orders passages better.")
        save, reset = st.columns([1, 1])
        saved = save.form_submit_button("Save settings", type="primary")
        reset_clicked = reset.form_submit_button("Restore defaults")
    if saved:
        if ui.call(api.save_settings, {"chunk_size": int(chunk_size), "chunk_overlap": int(chunk_overlap), "top_k": top_k,
                                       "retrieval_mode": mode, "use_reranker": rerank}) is not None:
            ui.toast("Settings saved.")
    if reset_clicked and ui.call(api.reset_settings) is not None:
        ui.toast("Defaults restored.", "info")
        st.rerun()

    # ------------------------------------------------------------------- appearance
    st.markdown("### Appearance")
    theme = getattr(st.context, "theme", None)
    current = getattr(theme, "type", None) or "light"
    st.write(f"You are using the **{current}** theme. To switch between light and dark, open the "
             "**⋮ menu** at the top right of the page, choose **Settings**, then **Theme**.")

    # ---------------------------------------------------------------------- account
    st.markdown("### Account")
    role = ui.badge("Administrator", "ready") if user.get("is_admin") else ui.badge("Member", "neutral")
    st.markdown(f"**{ui.esc(user.get('name'))}** &nbsp; {role}<br><span class='rf-muted'>{ui.email_text(user.get('email'))}</span>", unsafe_allow_html=True)
    with st.popover("Delete all my chat history", icon=":material/delete_sweep:"):
        st.write("This removes every conversation. Your documents are not affected.")
        if st.button("Yes, delete my chat history", type="primary", key="settings_clear"):
            if ui.call(api.clear_conversations, default=False) is not False:
                st.session_state.chat_conversation, st.session_state.chat_messages = None, []
                ui.toast("Chat history deleted.")
    if st.button("Sign out", icon=":material/logout:"):
        ui.sign_out()
        st.rerun()

    # ----------------------------------------------------------------------- system
    st.markdown("### System")
    system = ui.call(api.system)
    if system:
        llm = system["llm"]
        rows = {
            "App version": system["version"], "Environment": system["environment"], "API address": api.base_url,
            "Embedding model": system["embedding_model"], "Vector store": f"ChromaDB · {system['vector_chunks_total']:,} chunks",
            "Language model": f"{llm.get('model')} via {llm.get('backend')} ({'ready' if llm.get('model_available') else 'not available'})",
            "Upload limit": f"{system['limits']['max_upload_mb']} MB per file · " + ", ".join(t.upper() for t in system["limits"]["allowed_types"]),
        }
        st.table({"Setting": list(rows), "Value": list(rows.values())})
        st.caption("These are set in the `.env` file. See the README for what each option does.")
