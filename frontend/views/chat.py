"""AI chat with citations, conversation history and retrieval details."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from frontend import ui
from frontend.api_client import ApiError

SUGGESTIONS = [
    "How many days of annual leave do employees get?",
    "What is the notice period after confirmation?",
    "What does error code E2004 mean?",
    "Who founded the company and when?",
]


def render() -> None:
    ui.page_header("Chat", "Ask questions about your documents. Every answer shows where it came from.")
    api = ui.client()
    state = st.session_state
    state.setdefault("chat_conversation", None)
    state.setdefault("chat_messages", [])
    state.setdefault("chat_pending", None)

    documents = [d for d in ui.call(api.list_documents, default=[]) if d["status"] == "ready"]
    options = _search_options(documents)
    prompt = st.chat_input("Ask a question about your documents ...", disabled=not documents, key="chat_input")
    prompt = prompt or state.pop("chat_pending", None)

    history_col, chat_col = st.columns([1, 3], gap="large")
    with chat_col:
        if not documents:
            st.info("You have no processed documents yet. Upload some on the **Documents** page first.", icon="📄")
        elif not state.chat_messages and not prompt:
            st.markdown("**Try asking:**")
            for index, suggestion in enumerate(SUGGESTIONS):
                if st.button(suggestion, key=f"suggest_{index}"):
                    state.chat_pending = suggestion
                    st.rerun()
        for message in state.chat_messages:
            _render_message(message)
        if prompt:
            _answer(prompt, options)
    with history_col:
        _history_panel()


# ----------------------------------------------------------------- search options
def _search_options(documents: list[dict[str, Any]]) -> dict[str, Any]:
    prefs = ui.call(ui.client().get_settings, default={"top_k": 5, "retrieval_mode": "hybrid", "use_reranker": False})
    modes = ["hybrid", "semantic", "keyword"]
    with st.popover("Search options", icon=":material/tune:"):
        mode = st.selectbox("Retrieval mode", modes, index=modes.index(prefs["retrieval_mode"]), key="opt_mode",
                            help="Hybrid combines meaning-based and exact-word search.")
        top_k = st.slider("Passages to retrieve (top-k)", 1, 20, int(prefs["top_k"]), key="opt_topk")
        rerank = st.toggle("Rerank results (slower, more precise)", value=bool(prefs["use_reranker"]), key="opt_rerank")
        names = {d["id"]: d["filename"] for d in documents}
        selected = st.multiselect("Only search these documents", list(names), format_func=names.get, key="opt_docs",
                                  placeholder="All documents")
        types = st.multiselect("Only these file types", ["pdf", "docx", "txt", "md"], key="opt_types", placeholder="All types")
        debug = st.toggle("Include the full prompt in the details", value=False, key="opt_debug")
    return {"retrieval_mode": mode, "top_k": top_k, "use_reranker": rerank,
            "document_ids": selected or None, "file_types": types or None, "debug": debug or None}


# ------------------------------------------------------------------ answering
def _answer(question: str, options: dict[str, Any]) -> None:
    state = st.session_state
    user_message = {"role": "user", "content": question}
    state.chat_messages.append(user_message)
    _render_message(user_message)
    with st.chat_message("assistant", avatar="🧠"):
        with st.spinner("Searching your documents and writing an answer ..."):
            try:
                reply = ui.client().chat(question, state.chat_conversation, **options)
            except ApiError as error:
                state.chat_messages.pop()  # keep the transcript consistent with what the server stored
                ui.show_error(error)
                return
    state.chat_conversation = reply["conversation_id"]
    message = {"role": "assistant", "content": reply["answer"], "extra": {k: reply[k] for k in (
        "status", "citations", "confidence", "confidence_score", "standalone_question", "latency", "model", "retrieval", "notice", "prompt")}}
    state.chat_messages.append(message)
    st.rerun()  # redraw so the new answer is rendered by the same code as history


def _render_message(message: dict[str, Any]) -> None:
    role = message["role"]
    with st.chat_message(role, avatar="🧑" if role == "user" else "🧠"):
        st.markdown(message["content"])  # plain markdown: any HTML in model output stays escaped
        extra = message.get("extra")
        if role == "assistant" and extra:
            _render_details(extra)


def _render_details(extra: dict[str, Any]) -> None:
    if extra.get("status") == "llm_unavailable":
        st.warning(extra.get("notice") or "The language model is not reachable.", icon="⚠️")
    latency = extra.get("latency", {})
    badges = ui.confidence_badge(extra.get("confidence", "none"), extra.get("confidence_score"))
    st.markdown(
        f"{badges} &nbsp; <span class='rf-muted'>{ui.esc(extra.get('model', ''))} · "
        f"retrieval {ui.esc(ui.fmt_ms(latency.get('retrieval_ms')))} · answer {ui.esc(ui.fmt_ms(latency.get('llm_ms')))}</span>",
        unsafe_allow_html=True,
    )
    citations = extra.get("citations") or []
    if citations:
        cited = sum(1 for c in citations if c["cited"])
        with st.expander(f"Sources ({cited} cited, {len(citations) - cited} more retrieved)", expanded=cited > 0):
            st.markdown("".join(ui.source_card(c) for c in citations), unsafe_allow_html=True)
    retrieval = extra.get("retrieval") or {}
    if retrieval.get("chunks"):
        with st.expander("How this answer was found"):
            if extra.get("standalone_question"):
                st.caption(f"Search query used: “{extra['standalone_question']}” · mode: {retrieval.get('mode')}"
                           f"{' · reranked' if retrieval.get('reranked') else ''}")
            st.dataframe(_retrieval_frame(retrieval["chunks"]), hide_index=True, width="stretch")
            if extra.get("prompt"):
                st.markdown("**Prompt sent to the model**")
                st.code(extra["prompt"], language="text")


def _retrieval_frame(chunks: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"#": c["rank"], "Document": c["filename"], "Page": c["page"], "Section": c["section"] or "",
         "Semantic": c["semantic"], "Keyword": c["keyword"], "Relevance": c["relevance"],
         "Rerank": c["rerank"], "Found by": " + ".join(c["found_by"])}
        for c in chunks
    ])


# ----------------------------------------------------------------- conversations
def _history_panel() -> None:
    api, state = ui.client(), st.session_state
    if st.button("New chat", icon=":material/add:", width="stretch", type="primary", key="new_chat"):
        state.chat_conversation, state.chat_messages = None, []
        st.rerun()
    conversations = ui.call(api.list_conversations, default=[])
    st.markdown("<span class='rf-muted'>History</span>", unsafe_allow_html=True)
    if not conversations:
        st.caption("No conversations yet.")
    for conversation in conversations[:15]:
        active = conversation["id"] == state.chat_conversation
        title = conversation["title"] if len(conversation["title"]) <= 34 else conversation["title"][:33] + "…"
        if st.button(title, key=f"conv_{conversation['id']}", width="stretch", type="secondary" if not active else "primary"):
            messages = ui.call(api.conversation_messages, conversation["id"], default=[])
            state.chat_conversation = conversation["id"]
            state.chat_messages = [{"role": m["role"], "content": m["content"], "extra": m.get("extra")} for m in messages]
            st.rerun()
    if conversations:
        with st.popover("Clear history", icon=":material/delete_sweep:", width="stretch"):
            st.write("Delete all your conversations?")
            if st.button("Yes, clear everything", key="clear_all", type="primary"):
                if ui.call(api.clear_conversations, default=False) is not False:
                    state.chat_conversation, state.chat_messages = None, []
                    ui.toast("Chat history cleared.")
                    st.rerun()
