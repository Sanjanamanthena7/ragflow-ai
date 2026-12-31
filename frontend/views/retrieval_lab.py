"""Retrieval Lab: see exactly what the search step returns, with every score, and no model involved."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import ui

MODES = ["hybrid", "semantic", "keyword"]


def render() -> None:
    ui.page_header("Retrieval Lab", "Debug the search step: which passages are found, why, and how they are scored.")
    api = ui.client()
    prefs = ui.call(api.get_settings, default={"top_k": 5, "retrieval_mode": "hybrid", "use_reranker": False})
    documents = [d for d in ui.call(api.list_documents, default=[]) if d["status"] == "ready"]
    if not documents:
        st.info("Upload and process at least one document first.", icon="📄")
        return

    with st.form("lab_form"):
        query = st.text_area("Search query", placeholder="e.g. notice period after confirmation", height=80, key="lab_query")
        c1, c2, c3 = st.columns(3)
        mode = c1.selectbox("Mode", MODES, index=MODES.index(prefs["retrieval_mode"]), key="lab_mode")
        top_k = c2.slider("Top-k", 1, 20, int(prefs["top_k"]), key="lab_topk")
        rerank = c3.toggle("Rerank", value=bool(prefs["use_reranker"]), key="lab_rerank")
        names = {d["id"]: d["filename"] for d in documents}
        selected = st.multiselect("Only these documents", list(names), format_func=names.get, placeholder="All documents", key="lab_docs")
        compare = st.checkbox("Compare semantic, keyword and hybrid side by side", key="lab_compare")
        run = st.form_submit_button("Run retrieval", type="primary")

    if not run:
        st.caption("Scores: **semantic** = meaning similarity (0–1) · **keyword** = share of query words found · "
                   "**BM25** = keyword ranking score · **relevance** = blended score used for confidence.")
        return
    if not query.strip():
        st.warning("Enter a query first.")
        return

    common = {"top_k": top_k, "document_ids": selected or None, "use_reranker": rerank}
    if compare:
        columns = st.columns(3, gap="medium")
        for column, name in zip(columns, MODES):
            result = ui.call(api.debug_retrieval, query, retrieval_mode=name, **common)
            with column:
                st.markdown(f"#### {name.capitalize()}")
                if result:
                    _summary(result)
                    _ranking(result["retrieval"]["chunks"])
        return

    result = ui.call(api.debug_retrieval, query, retrieval_mode=mode, **common)
    if not result:
        return
    _summary(result)
    chunks = result["retrieval"]["chunks"]
    if not chunks:
        st.warning("Nothing matched this query.")
        return
    st.dataframe(
        pd.DataFrame([{"#": c["rank"], "Document": c["filename"], "Page": c["page"], "Section": c["section"] or "",
                       "Semantic": c["semantic"], "Keyword": c["keyword"], "BM25": c["bm25"], "Fused (RRF)": c["fused"],
                       "Relevance": c["relevance"], "Rerank": c["rerank"], "Found by": " + ".join(c["found_by"])} for c in chunks]),
        hide_index=True, width="stretch",
        column_config={"Relevance": st.column_config.ProgressColumn("Relevance", min_value=0.0, max_value=1.0, format="%.2f"),
                       "Semantic": st.column_config.NumberColumn(format="%.3f"), "Keyword": st.column_config.NumberColumn(format="%.2f")},
    )
    st.markdown("#### Passages")
    for c in chunks:
        where = f"{c['filename']}" + (f" · page {c['page']}" if c["page"] is not None else "") + (f" · {c['section']}" if c["section"] else "")
        with st.expander(f"#{c['rank']}  {where}  (relevance {c['relevance']:.2f})"):
            st.text(c["text"])


def _summary(result: dict) -> None:
    retrieval = result["retrieval"]
    st.markdown(
        f"{ui.confidence_badge(result['confidence'], result['confidence_score'])} &nbsp; "
        f"<span class='rf-muted'>{ui.esc(ui.fmt_ms(result['latency_ms']))} · {retrieval['semantic_candidates']} semantic + "
        f"{retrieval['keyword_candidates']} keyword candidates{' · reranked' if retrieval['reranked'] else ''}</span>",
        unsafe_allow_html=True,
    )


def _ranking(chunks: list[dict]) -> None:
    for c in chunks:
        page = f" p.{c['page']}" if c["page"] is not None else ""
        st.markdown(f"**{c['rank']}.** {ui.esc(c['filename'])}{ui.esc(page)} &nbsp;<span class='rf-muted'>{c['relevance']:.2f}</span>", unsafe_allow_html=True)
