"""Home page: system status, key numbers and what to do next."""

from __future__ import annotations

import streamlit as st

from frontend import ui


def _status_dot(state: str, text: str) -> str:
    return f'<span class="rf-dot {state}"></span>{ui.esc(text)}'


def render() -> None:
    user = ui.current_user() or {}
    ui.page_header(f"Welcome back, {user.get('name', '')}", ui.TAGLINE)
    api = ui.client()

    summary = ui.call(api.analytics)
    system = ui.call(api.system)
    if summary is None:
        return

    # ----------------------------------------------------------- component status
    if system:
        llm = system["llm"]
        if llm.get("model_available"):
            llm_text = _status_dot("on", f"Language model ready ({llm['model']})")
        elif llm.get("reachable"):
            llm_text = _status_dot("warn", f"Ollama is running but '{llm['model']}' is not installed")
        else:
            llm_text = _status_dot("off", "Ollama is not running: answers will show passages only")
        cols = st.columns(3)
        cols[0].markdown(_status_dot("on", "API online"), unsafe_allow_html=True)
        cols[1].markdown(llm_text, unsafe_allow_html=True)
        cols[2].markdown(_status_dot("on", f"Embeddings: {system['embedding_model'].split('/')[-1]}"), unsafe_allow_html=True)
        if not llm.get("model_available"):
            hint = f"Start Ollama and run `ollama pull {llm['model']}`." if llm.get("backend") == "ollama" else ""
            if hint:
                st.info(hint, icon="💡")

    # --------------------------------------------------------------- key numbers
    st.markdown("&nbsp;", unsafe_allow_html=True)
    by_status = summary["documents_by_status"]
    ui.stat_row([
        ("Documents", summary["documents_total"], f"{by_status['ready']} ready · {by_status['failed']} failed"),
        ("Indexed chunks", f"{summary['chunks_total']:,}", ui.fmt_bytes(summary["storage_bytes"]) + " uploaded"),
        ("Questions asked", summary["queries_total"], "all time"),
        ("Avg. answer time", ui.fmt_ms(summary["avg_total_ms"]), f"retrieval {ui.fmt_ms(summary['avg_retrieval_ms'])}"),
    ])
    if summary["scope"] == "all_users":
        st.caption("You are the administrator, so these numbers cover all users.")

    # ------------------------------------------------------------ getting started
    st.markdown("### Get started")
    steps = [
        (summary["documents_total"] > 0, "Upload your documents", "Documents page: PDF, DOCX, TXT or MD."),
        (by_status["ready"] > 0, "Wait until they show Ready", "Processing extracts, chunks and indexes the text."),
        (summary["queries_total"] > 0, "Ask a question", "Chat page: you get an answer with sources."),
    ]
    for done, title, text in steps:
        st.markdown(f"{'✅' if done else '⬜'} **{title}** — {text}")
    if summary["documents_total"] == 0:
        st.info("No documents yet. The `sample_documents/` folder has five files you can upload to try the app.", icon="📁")

    # ------------------------------------------------------------------- recent
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### Recent documents")
        if not summary["recent_documents"]:
            st.caption("Nothing uploaded yet.")
        for doc in summary["recent_documents"][:5]:
            st.markdown(
                f"**{ui.esc(doc['filename'])}** &nbsp; {ui.badge(doc['status'], doc['status'])}<br>"
                f"<span class='rf-muted'>{doc['chunk_count']} chunks · {ui.esc(ui.fmt_time(doc['created_at']))}</span>",
                unsafe_allow_html=True,
            )
    with right:
        st.markdown("### Recent questions")
        if not summary["recent_queries"]:
            st.caption("No questions yet.")
        for query in summary["recent_queries"][:5]:
            st.markdown(
                f"**{ui.esc(query['question'][:90])}**<br>"
                f"{ui.confidence_badge(query['confidence'] or 'none')} "
                f"<span class='rf-muted'>{ui.esc(query['status'].replace('_', ' '))} · {ui.esc(ui.fmt_ms(query['total_ms']))}</span>",
                unsafe_allow_html=True,
            )
