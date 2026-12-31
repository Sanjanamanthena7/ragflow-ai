"""Shared look-and-feel helpers: CSS, cards, badges, formatting and session handling.

Every piece of text that comes from a document or a user is passed through ``html.escape``
before it is placed in an HTML snippet, so a malicious file name or passage cannot inject markup.
"""

from __future__ import annotations

import html
import re
from datetime import datetime, timezone
from typing import Any

import streamlit as st

from frontend.api_client import ApiClient, ApiError

APP_NAME = "RAGFlow AI"
TAGLINE = "Turn Your Documents into Intelligent Conversations."

# Colours are semi-transparent so the same CSS works on the light and the dark theme.
CSS = """
<style>
.block-container {padding-top: 4.6rem; padding-bottom: 3rem; max-width: 1180px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.rf-hero {background: linear-gradient(120deg, #4B4BC8 0%, #7A5BE0 55%, #B05BD6 100%); color: #fff;
  border-radius: 1.1rem; padding: 1.4rem 1.6rem; margin-bottom: 1.2rem;}
.rf-hero h1 {margin: 0; font-size: 1.7rem; color: #fff;}
.rf-hero p {margin: .25rem 0 0 0; opacity: .92; font-size: .98rem;}
.rf-card {border: 1px solid rgba(128,128,170,.28); background: rgba(128,128,170,.08); border-radius: .9rem;
  padding: .9rem 1.05rem; height: 100%;}
.rf-card .rf-label {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; opacity: .7;}
.rf-card .rf-value {font-size: 1.65rem; font-weight: 650; line-height: 1.25; margin-top: .1rem;}
.rf-card .rf-hint {font-size: .8rem; opacity: .65; margin-top: .1rem;}
.rf-badge {display: inline-block; padding: .08rem .55rem; border-radius: 999px; font-size: .74rem; font-weight: 600;
  border: 1px solid transparent; white-space: nowrap;}
.rf-ready, .rf-high {background: rgba(34,170,94,.16); color: #1fa45a; border-color: rgba(34,170,94,.4);}
.rf-processing, .rf-queued, .rf-medium {background: rgba(235,160,20,.16); color: #c98a00; border-color: rgba(235,160,20,.45);}
.rf-failed, .rf-low {background: rgba(225,70,70,.14); color: #d64545; border-color: rgba(225,70,70,.4);}
.rf-none, .rf-neutral {background: rgba(128,128,170,.16); color: inherit; border-color: rgba(128,128,170,.35);}
.rf-source {border-left: 3px solid #7A5BE0; background: rgba(128,128,170,.08); border-radius: .5rem; padding: .55rem .8rem; margin: .4rem 0;}
.rf-source .rf-src-title {font-weight: 600; font-size: .9rem;}
.rf-source .rf-src-meta {font-size: .76rem; opacity: .7;}
.rf-source .rf-src-text {font-size: .86rem; margin-top: .25rem; opacity: .92;}
.rf-source.rf-uncited {border-left-color: rgba(128,128,170,.5); opacity: .85;}
.rf-muted {opacity: .68; font-size: .85rem;}
.rf-brand {font-weight: 700; font-size: 1.15rem; letter-spacing: -.01em;}
.rf-dot {display: inline-block; width: .6rem; height: .6rem; border-radius: 50%; margin-right: .4rem;}
.rf-dot.on {background: #1fa45a;} .rf-dot.off {background: #d64545;} .rf-dot.warn {background: #eba014;}
[data-testid="stSidebar"] .rf-brand {padding: .2rem 0 .6rem 0;}
@media (max-width: 720px) {.block-container {padding-left: 1rem; padding-right: 1rem;} .rf-card .rf-value {font-size: 1.35rem;}
  .rf-hero h1 {font-size: 1.35rem;}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def email_text(value: Any) -> str:
    """Escaped e-mail address that Markdown will not turn into a link."""
    return esc(value).replace("@", "&#64;")


# ----------------------------------------------------------------- building blocks
def page_header(title: str, subtitle: str = "") -> None:
    st.markdown(f'<div class="rf-hero"><h1>{esc(title)}</h1><p>{esc(subtitle)}</p></div>', unsafe_allow_html=True)


def stat_card(label: str, value: Any, hint: str = "") -> str:
    hint_html = f'<div class="rf-hint">{esc(hint)}</div>' if hint else ""
    return f'<div class="rf-card"><div class="rf-label">{esc(label)}</div><div class="rf-value">{esc(value)}</div>{hint_html}</div>'


def stat_row(cards: list[tuple[str, Any, str]]) -> None:
    for column, (label, value, hint) in zip(st.columns(len(cards)), cards):
        column.markdown(stat_card(label, value, hint), unsafe_allow_html=True)


def badge(text: str, kind: str = "neutral") -> str:
    return f'<span class="rf-badge rf-{esc(kind)}">{esc(text)}</span>'


def confidence_badge(label: str, score: float | None = None) -> str:
    names = {"high": "High confidence", "medium": "Medium confidence", "low": "Low confidence", "none": "No evidence"}
    suffix = f" · {score:.2f}" if score is not None and label != "none" else ""
    return badge(names.get(label, label) + suffix, label if label in names else "neutral")


def source_card(citation: dict[str, Any]) -> str:
    where = [esc(citation.get("filename"))]
    meta = []
    if citation.get("page") is not None:
        meta.append(f"page {esc(citation['page'])}")
    if citation.get("section"):
        meta.append(esc(citation["section"]))
    meta.append(f"relevance {citation.get('relevance', 0):.2f}")
    cited = citation.get("cited", False)
    marker = f"[{esc(citation.get('index'))}] " if cited else ""
    note = "" if cited else " · retrieved, not cited"
    return (
        f'<div class="rf-source {"" if cited else "rf-uncited"}">'
        f'<div class="rf-src-title">{marker}{where[0]}</div>'
        f'<div class="rf-src-meta">{" · ".join(meta)}{note}</div>'
        f'<div class="rf-src-text">{esc(citation.get("snippet"))}</div></div>'
    )


# -------------------------------------------------------------------- formatting
def fmt_bytes(n: int | float) -> str:
    n = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def fmt_ms(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value:.0f} ms"


def fmt_time(iso: str | None) -> str:
    """ISO timestamp (UTC) -> local, human friendly."""
    if not iso:
        return "–"
    try:
        moment = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return moment.astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return iso


# ----------------------------------------------------------------- session state
def client() -> ApiClient:
    """The API client for the current browser session (carries the sign-in token)."""
    if "api" not in st.session_state:
        st.session_state.api = ApiClient()
    return st.session_state.api


def current_user() -> dict[str, Any] | None:
    return st.session_state.get("user")


def _remaining_seconds(expires_at: str | None) -> int:
    default = 7 * 24 * 3600
    try:
        moment = datetime.fromisoformat((expires_at or "").replace("Z", "+00:00"))
        if moment.tzinfo is None:
            moment = moment.replace(tzinfo=timezone.utc)
        return max(60, int((moment - datetime.now(timezone.utc)).total_seconds()))
    except ValueError:
        return default


def sign_in(auth_response: dict[str, Any]) -> None:
    """Remember the user for this browser session and queue a cookie so a page refresh keeps them signed in."""
    api = client()
    api.token = auth_response["token"]
    st.session_state.user = auth_response["user"]
    st.session_state.cookie_action = ("set", auth_response["token"], _remaining_seconds(auth_response.get("expires_at")))


def reset_session() -> None:
    """Forget everything about the signed-in user, including the 'stay signed in' cookie."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    st.session_state.cookie_action = ("clear", "", 0)
    st.session_state.restore_tried = True  # the cookie we are clearing must not log the user straight back in


def sign_out() -> None:
    try:
        client().logout()
    except ApiError:
        pass  # the token may already be invalid; clearing local state is what matters
    reset_session()


# --------------------------------------------------------------- "stay signed in" cookie
SESSION_COOKIE = "rf_session"
_TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_\-]{20,200}")


def restore_session() -> None:
    """After a browser refresh, sign the user back in from the cookie (the token is checked with the API)."""
    if current_user() is not None or st.session_state.get("restore_tried"):
        return
    st.session_state.restore_tried = True
    try:
        token = st.context.cookies.get(SESSION_COOKIE)
    except Exception:  # noqa: BLE001 - cookies are unavailable in some embedding/test contexts
        return
    if not isinstance(token, str) or not _TOKEN_PATTERN.fullmatch(token):
        return  # no cookie, or something that is not one of our tokens
    api = client()
    api.token = token
    try:
        st.session_state.user = api.me()
    except ApiError:
        api.token = None
        st.session_state.cookie_action = ("clear", "", 0)


def flush_cookie() -> None:
    """Write or delete the cookie queued by sign-in / sign-out (runs once the page is being drawn)."""
    action = st.session_state.pop("cookie_action", None)
    if not action:
        return
    kind, token, max_age = action
    secure = "(location.protocol === 'https:' ? '; Secure' : '')"
    if kind == "set" and _TOKEN_PATTERN.fullmatch(token):
        script = f"document.cookie = '{SESSION_COOKIE}={token}; max-age={int(max_age)}; path=/; SameSite=Strict' + {secure};"
    else:
        script = f"document.cookie = '{SESSION_COOKIE}=; max-age=0; path=/; SameSite=Strict' + {secure};"
    st.html(f"<script>{script}</script>", unsafe_allow_javascript=True)


def show_error(error: ApiError | Exception) -> None:
    message = error.message if isinstance(error, ApiError) else str(error)
    st.error(message, icon="🚫")


def call(function, *args, default: Any = None, **kwargs):
    """Run an API call; show a friendly error and return ``default`` if it fails.

    A 401 means the session expired, so the user is sent back to the sign-in screen.
    """
    try:
        return function(*args, **kwargs)
    except ApiError as error:
        if error.status == 401 and current_user():
            reset_session()
            st.rerun()
        show_error(error)
        return default


def toast(message: str, kind: str = "success") -> None:
    st.toast(message, icon={"success": "✅", "error": "🚫", "info": "ℹ️", "warning": "⚠️"}.get(kind, "✅"))
