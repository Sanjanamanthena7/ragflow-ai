"""Usage and performance analytics."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend import ui


def render() -> None:
    ui.page_header("Analytics", "How the assistant is used and how fast it responds.")
    summary = ui.call(ui.client().analytics)
    if summary is None:
        return
    if st.button("Refresh", icon=":material/refresh:"):
        st.rerun()
    if summary["scope"] == "all_users":
        st.caption("Administrator view: totals include every user.")

    by_doc = summary["documents_by_status"]
    ui.stat_row([
        ("Documents", summary["documents_total"], f"{by_doc['ready']} ready · {by_doc['processing'] + by_doc['queued']} in progress · {by_doc['failed']} failed"),
        ("Chunks indexed", f"{summary['chunks_total']:,}", ui.fmt_bytes(summary["storage_bytes"]) + " of files"),
        ("Queries", summary["queries_total"], ", ".join(f"{n} {k.replace('_', ' ')}" for k, n in summary["queries_by_status"].items()) or "none yet"),
    ])
    st.markdown("&nbsp;", unsafe_allow_html=True)
    ui.stat_row([
        ("Retrieval latency", ui.fmt_ms(summary["avg_retrieval_ms"]), "average"),
        ("LLM latency", ui.fmt_ms(summary["avg_llm_ms"]), "average, when the model was used"),
        ("End-to-end", ui.fmt_ms(summary["avg_total_ms"]), f"average · p95 {ui.fmt_ms(summary['p95_total_ms'])}"),
    ])

    st.markdown("### Questions per day (last 7 days)")
    per_day = pd.DataFrame(summary["queries_per_day"]).set_index("day")
    if per_day["queries"].sum() == 0:
        st.caption("No questions in the last 7 days.")
    else:
        st.bar_chart(per_day, y="queries", color="#7A5BE0")

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("### Recent questions")
        if summary["recent_queries"]:
            frame = pd.DataFrame(summary["recent_queries"])
            frame["when"] = frame["created_at"].map(ui.fmt_time)
            columns = ["when", "question", "status", "confidence", "chunks_used", "retrieval_ms", "llm_ms", "total_ms"]
            if summary["scope"] == "all_users":
                columns.insert(1, "user_name")
            st.dataframe(
                frame[columns], hide_index=True, width="stretch",
                column_config={
                    "retrieval_ms": st.column_config.NumberColumn("retrieval ms", format="%.0f"),
                    "llm_ms": st.column_config.NumberColumn("llm ms", format="%.0f"),
                    "total_ms": st.column_config.NumberColumn("total ms", format="%.0f"),
                    "chunks_used": st.column_config.NumberColumn("chunks"),
                },
            )
        else:
            st.caption("No questions yet.")
    with right:
        st.markdown("### Processing status")
        if summary["recent_documents"]:
            frame = pd.DataFrame(summary["recent_documents"])
            frame["processing"] = frame["processing_ms"].map(lambda v: ui.fmt_ms(v) if v else "–")
            st.dataframe(frame[["filename", "file_type", "status", "chunk_count", "processing"]], hide_index=True, width="stretch")
        else:
            st.caption("No documents yet.")
