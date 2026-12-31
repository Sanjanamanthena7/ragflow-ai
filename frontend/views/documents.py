"""Document upload and management."""

from __future__ import annotations

import streamlit as st

from frontend import ui
from frontend.api_client import ApiError

ACCEPTED = ["pdf", "docx", "txt", "md"]
BUSY = ("queued", "processing")


def render() -> None:
    ui.page_header("Documents", "Upload files, watch them being processed, and manage what the assistant can search.")
    api = ui.client()
    prefs = ui.call(api.get_settings, default={"chunk_size": 800, "chunk_overlap": 120})
    system = ui.call(api.system, default=None)
    max_mb = int(system["limits"]["max_upload_mb"]) if system else 25  # show the server's real limit
    st.session_state.setdefault("uploader_nonce", 0)

    # --------------------------------------------------------------------- upload
    with st.container(border=True):
        st.markdown("#### Upload")
        files = st.file_uploader(
            "Drop files here", type=ACCEPTED, accept_multiple_files=True,
            key=f"uploader_{st.session_state.uploader_nonce}", label_visibility="collapsed",
            help="PDF, DOCX, TXT or Markdown. Duplicates are detected automatically.",
            max_upload_size=max_mb,
        )
        with st.expander("Processing options"):
            c1, c2 = st.columns(2)
            chunk_size = c1.number_input("Chunk size (characters)", 200, 4000, int(prefs["chunk_size"]), step=50, key="up_chunk_size")
            chunk_overlap = c2.number_input("Chunk overlap (characters)", 0, 1000, int(prefs["chunk_overlap"]), step=10, key="up_chunk_overlap")
            st.caption("Smaller chunks give more precise sources; larger chunks give more context per passage.")
        if st.button("Upload and process", type="primary", disabled=not files, key="upload_btn"):
            _upload(files, int(chunk_size), int(chunk_overlap))

    # ----------------------------------------------------------------------- list
    st.markdown("#### Your documents")
    documents = ui.call(api.list_documents, default=[])
    busy = any(d["status"] in BUSY for d in documents)

    @st.fragment(run_every=3 if busy else None)
    def live_list() -> None:
        docs = ui.call(api.list_documents, default=[])
        if busy and not any(d["status"] in BUSY for d in docs):
            st.rerun()  # processing finished: leave auto-refresh mode
        _document_list(docs)

    live_list()


def _upload(files, chunk_size: int, chunk_overlap: int) -> None:
    api = ui.client()
    progress = st.progress(0.0, text="Uploading ...")
    queued, duplicates, rejected = 0, 0, []
    for index, uploaded in enumerate(files, start=1):
        progress.progress((index - 1) / len(files), text=f"Uploading {uploaded.name} ({index}/{len(files)}) ...")
        try:
            item = api.upload_document(uploaded.name, uploaded.getvalue(), chunk_size, chunk_overlap)
        except ApiError as error:
            rejected.append((uploaded.name, error.message))
            continue
        if item["outcome"] == "duplicate":
            duplicates += 1
        else:
            queued += 1
    progress.progress(1.0, text="Done")
    if queued:
        ui.toast(f"{queued} file(s) uploaded: processing has started.")
    if duplicates:
        ui.toast(f"{duplicates} file(s) were already uploaded and were skipped.", "info")
    for name, message in rejected:
        st.error(f"**{name}**: {message}", icon="🚫")
    if not rejected:
        st.session_state.uploader_nonce += 1  # clears the file picker
        st.rerun()


def _document_list(documents: list[dict]) -> None:
    if not documents:
        st.info("No documents yet. Upload a file above to get started.", icon="📄")
        return
    f1, f2 = st.columns([2, 1])
    query = f1.text_input("Filter by name", placeholder="Search documents ...", label_visibility="collapsed", key="doc_filter")
    status = f2.selectbox("Status", ["All", "ready", "processing", "queued", "failed"], label_visibility="collapsed", key="doc_status")
    shown = [d for d in documents if query.lower() in d["filename"].lower() and status in ("All", d["status"])]
    st.caption(f"{len(shown)} of {len(documents)} document(s)")
    for doc in shown:
        _document_row(doc)


def _document_row(doc: dict) -> None:
    api = ui.client()
    with st.container(border=True):
        info, actions = st.columns([5, 1.6], vertical_alignment="center")
        with info:
            st.markdown(
                f"**{ui.esc(doc['filename'])}** &nbsp; {ui.badge(doc['status'], doc['status'])} &nbsp; "
                f"{ui.badge(doc['file_type'].upper(), 'neutral')}",
                unsafe_allow_html=True,
            )
            details = [ui.fmt_bytes(doc["size_bytes"]), f"uploaded {ui.fmt_time(doc['created_at'])}"]
            if doc["status"] == "ready":
                if doc["page_count"]:
                    details.append(f"{doc['page_count']} page(s)")
                details += [f"{doc['chunk_count']} chunks", f"chunk {doc['chunk_size']}/{doc['chunk_overlap']}",
                            f"processed in {ui.fmt_ms(doc['processing_ms'])}"]
            st.markdown(f"<span class='rf-muted'>{ui.esc(' · '.join(details))}</span>", unsafe_allow_html=True)
            if doc["status"] == "failed" and doc.get("error"):
                st.markdown(f"<span style='color:#d64545'>⚠ {ui.esc(doc['error'])}</span>", unsafe_allow_html=True)
            elif doc["status"] in BUSY:
                st.progress(0.35 if doc["status"] == "queued" else 0.7, text="Extracting, chunking and embedding ...")
        with actions, st.container(horizontal=True):  # horizontal: the two buttons stay side by side on phones
            with st.popover("", icon=":material/refresh:", help="Reprocess with different chunk settings", disabled=doc["status"] == "processing"):
                size = st.number_input("Chunk size", 200, 4000, int(doc["chunk_size"]), step=50, key=f"rs_{doc['id']}")
                overlap = st.number_input("Overlap", 0, 1000, int(doc["chunk_overlap"]), step=10, key=f"ro_{doc['id']}")
                if st.button("Reprocess", key=f"rp_{doc['id']}", type="primary"):
                    if ui.call(api.reprocess_document, doc["id"], int(size), int(overlap)) is not None:
                        ui.toast("Reprocessing started.")
                        st.rerun()
            with st.popover("", icon=":material/delete:", help="Delete this document"):
                st.write("Delete this document and its search index? This cannot be undone.")
                if st.button("Yes, delete", key=f"del_{doc['id']}", type="primary"):
                    try:
                        api.delete_document(doc["id"])
                    except ApiError as error:
                        ui.show_error(error)
                    else:
                        ui.toast(f"Deleted {doc['filename']}.")
                        st.rerun()
