"""
app/streamlit_app.py — Friendly clinical chatbot UI for the Medical RAG Agent.

Run:
  streamlit run src/app/streamlit_app.py
"""
from __future__ import annotations

import html
import sys
import tempfile
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from src.agent.agent_loop import AgentLoop
from src.retrieval.hybrid_text import HybridTextRetriever
from src.retrieval.image_retriever import ImageRetriever


SAMPLE_QUERIES = [
    "What kind of problem with my body from the xray results image?",
    "Does this chest X-ray suggest pneumothorax?",
    "Phim X-quang ngực có tràn khí màng phổi không?",
    "Có tràn dịch màng phổi trên phim không?",
    "What is the weather in Tokyo tomorrow?",
]


def load_product_readiness() -> dict:
    """Load product readiness report if generated."""
    import json

    path = config.REPORTS_DIR / "product_readiness_report.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_resource(show_spinner="Đang khởi tạo hệ thống tra cứu y tế cục bộ...")
def load_agent() -> AgentLoop:
    text_retriever = HybridTextRetriever(use_faiss=True)
    image_retriever = ImageRetriever(use_faiss=True)
    return AgentLoop(text_retriever=text_retriever, image_retriever=image_retriever)


def _safe_html(text: str) -> str:
    return html.escape(text or "").replace("\n", "<br/>")


def confidence_label(confidence: str) -> tuple[str, str]:
    conf = (confidence or "low").lower()
    if conf == "high":
        return "Cao", "confidence-high"
    if conf == "medium":
        return "Vừa", "confidence-medium"
    return "Thấp", "confidence-low"


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --med-bg: #f6fbfc;
            --med-surface: #ffffff;
            --med-surface-soft: #edf8f7;
            --med-primary: #0f766e;
            --med-primary-dark: #115e59;
            --med-blue: #2563eb;
            --med-ink: #0f172a;
            --med-muted: #64748b;
            --med-border: #dbeafe;
            --med-warning: #b45309;
            --med-danger: #b91c1c;
            --med-radius: 24px;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background:
                radial-gradient(circle at 12% 8%, rgba(20, 184, 166, .13), transparent 28%),
                radial-gradient(circle at 88% 10%, rgba(96, 165, 250, .14), transparent 30%),
                linear-gradient(180deg, #f7fcfd 0%, #eef8f7 48%, #f8fafc 100%);
            color: var(--med-ink);
        }

        .main .block-container {
            max-width: 1220px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #ffffff 0%, #f0fdfa 100%);
            border-right: 1px solid rgba(15, 118, 110, .12);
        }

        [data-testid="stSidebar"] * {
            color: #0f172a;
        }

        .clinic-hero {
            position: relative;
            padding: 2rem 2.2rem;
            border-radius: 32px;
            background:
                linear-gradient(135deg, rgba(255,255,255,.96), rgba(236,253,245,.92)),
                radial-gradient(circle at 80% 20%, rgba(37, 99, 235, .12), transparent 30%);
            border: 1px solid rgba(15, 118, 110, .14);
            box-shadow: 0 22px 70px rgba(15, 118, 110, .11);
            margin-bottom: 1.2rem;
            overflow: hidden;
        }

        .clinic-hero::after {
            content: "";
            position: absolute;
            right: -70px;
            top: -70px;
            width: 220px;
            height: 220px;
            border-radius: 999px;
            background: rgba(20, 184, 166, .10);
        }

        .eyebrow {
            display: inline-flex;
            align-items: center;
            gap: .45rem;
            padding: .45rem .75rem;
            border-radius: 999px;
            background: #ccfbf1;
            color: #115e59;
            border: 1px solid rgba(15, 118, 110, .16);
            font-size: .86rem;
            font-weight: 800;
            margin-bottom: .9rem;
        }

        .hero-title {
            font-size: clamp(2rem, 3.5vw, 3.35rem);
            line-height: 1.05;
            font-weight: 850;
            letter-spacing: -.045em;
            color: #0f172a;
            margin: 0 0 .75rem 0;
            max-width: 860px;
        }

        .hero-subtitle {
            color: #475569;
            font-size: 1.05rem;
            line-height: 1.7;
            max-width: 860px;
        }

        .trust-row {
            display: flex;
            flex-wrap: wrap;
            gap: .55rem;
            margin-top: 1.2rem;
        }

        .trust-pill {
            padding: .52rem .78rem;
            border-radius: 999px;
            color: #0f766e;
            background: rgba(240, 253, 250, .88);
            border: 1px solid rgba(20, 184, 166, .25);
            font-size: .86rem;
            font-weight: 750;
        }

        .soft-card {
            padding: 1.25rem;
            border-radius: var(--med-radius);
            background: rgba(255, 255, 255, .94);
            border: 1px solid rgba(15, 118, 110, .12);
            box-shadow: 0 16px 42px rgba(15, 23, 42, .06);
            margin-bottom: 1rem;
        }

        .chat-panel {
            padding: 1.4rem;
            border-radius: 30px;
            background: rgba(255,255,255,.94);
            border: 1px solid rgba(15, 118, 110, .12);
            box-shadow: 0 20px 60px rgba(15, 118, 110, .08);
        }

        .section-title {
            display: flex;
            align-items: center;
            gap: .55rem;
            font-size: 1.08rem;
            font-weight: 820;
            color: #0f172a;
            margin: .1rem 0 .75rem 0;
        }

        .hint-text, .muted {
            color: var(--med-muted);
            font-size: .92rem;
            line-height: 1.55;
        }

        .safety-note {
            padding: .85rem 1rem;
            border-radius: 18px;
            background: #fffbeb;
            border: 1px solid #fde68a;
            color: #92400e;
            font-size: .92rem;
            line-height: 1.55;
        }

        .assistant-card {
            padding: 1.25rem 1.35rem;
            border-radius: 26px 26px 26px 8px;
            background: linear-gradient(180deg, #ffffff, #f8fffe);
            border: 1px solid rgba(15, 118, 110, .16);
            box-shadow: 0 16px 46px rgba(15, 118, 110, .08);
            margin: 1rem 0 .8rem 0;
        }

        .user-bubble-wrap {
            display: flex;
            justify-content: flex-end;
            margin: .6rem 0 1rem 0;
        }

        .user-bubble {
            padding: 1rem 1.15rem;
            border-radius: 24px 24px 8px 24px;
            background: #e0f2fe;
            border: 1px solid #bae6fd;
            color: #0c4a6e;
            max-width: 86%;
            text-align: left;
        }

        .answer-heading {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: .75rem;
            margin-bottom: .75rem;
        }

        .answer-title {
            font-weight: 850;
            color: #0f172a;
            font-size: 1.06rem;
        }

        .confidence-badge {
            display: inline-flex;
            align-items: center;
            border-radius: 999px;
            padding: .36rem .7rem;
            font-size: .82rem;
            font-weight: 850;
        }

        .confidence-high { background: #dcfce7; color: #166534; }
        .confidence-medium { background: #fef3c7; color: #92400e; }
        .confidence-low { background: #fee2e2; color: #991b1b; }

        .answer-body {
            color: #1e293b;
            line-height: 1.72;
            font-size: .98rem;
        }

        .evidence-card {
            padding: 1rem 1.05rem;
            border-radius: 20px;
            background: #ffffff;
            border: 1px solid #dbeafe;
            box-shadow: 0 10px 28px rgba(37, 99, 235, .05);
            margin-bottom: .75rem;
        }

        .ref-badge {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            min-width: 2.2rem;
            height: 2.2rem;
            border-radius: 999px;
            background: #dbeafe;
            color: #1d4ed8;
            font-weight: 900;
            margin-right: .55rem;
        }

        .evidence-text {
            margin-top: .7rem;
            color: #1e293b;
            line-height: 1.6;
        }

        .technical-box {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            padding: .85rem 1rem;
            border-radius: 16px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            color: #334155;
            overflow-wrap: anywhere;
            font-size: .86rem;
        }

        div.stButton > button {
            border-radius: 999px;
            border: 0;
            padding: .78rem 1.2rem;
            font-weight: 850;
            color: white;
            background: linear-gradient(135deg, #0f766e, #2563eb);
            box-shadow: 0 14px 32px rgba(15, 118, 110, .24);
            transition: transform .18s ease, box-shadow .18s ease, filter .18s ease;
        }

        div.stButton > button:hover {
            transform: translateY(-1px);
            filter: brightness(1.03);
            box-shadow: 0 18px 42px rgba(37, 99, 235, .25);
        }

        textarea, input, [data-baseweb="select"] {
            border-radius: 16px !important;
        }

        [data-testid="stMetric"] {
            background: rgba(255,255,255,.88);
            border: 1px solid #e2e8f0;
            border-radius: 18px;
            padding: .7rem .8rem;
        }

        /* Style the left input column as chat panel */
        [data-testid="stHorizontalBlock"] > div:first-child {
            background: rgba(255,255,255,.92);
            border: 1px solid rgba(15, 118, 110, .14);
            border-radius: 28px;
            box-shadow: 0 20px 60px rgba(15, 118, 110, .09);
            padding: 1.5rem !important;
        }

        /* Style the right upload column */
        [data-testid="stHorizontalBlock"] > div:last-child {
            background: rgba(248, 255, 254, .85);
            border: 1px solid rgba(15, 118, 110, .10);
            border-radius: 28px;
            box-shadow: 0 16px 42px rgba(15, 118, 110, .06);
            padding: 1.5rem !important;
        }

        /* File uploader polish */
        [data-testid="stFileUploaderDropzone"] {
            border-radius: 18px !important;
            border-color: rgba(15, 118, 110, .3) !important;
        }

        /* Selectbox */
        [data-baseweb="select"] > div {
            border-radius: 16px !important;
            border-color: rgba(15, 118, 110, .25) !important;
        }

        /* Spinner text */
        .stSpinner p {
            color: #0f766e !important;
        }

        /* Section divider */
        hr {
            border-color: rgba(15, 118, 110, .12) !important;
            margin: 1.5rem 0 !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="clinic-hero">
          <div class="eyebrow">🩺 Trợ lý y tế có trích dẫn</div>
          <h1 class="hero-title">Tra cứu hình ảnh & tài liệu y tế theo bằng chứng</h1>
          <div class="hero-subtitle">
            Đặt câu hỏi về kết quả X-quang, báo cáo y khoa hoặc kiến thức y tế.
            Hệ thống trả lời dựa trên tài liệu/ảnh đã truy xuất, kèm trích dẫn và mức độ tin cậy —
            không thay thế chẩn đoán của bác sĩ.
          </div>
          <div class="trust-row">
            <span class="trust-pill">✓ Có trích dẫn nguồn</span>
            <span class="trust-pill">✓ Kiểm tra anatomy/finding</span>
            <span class="trust-pill">✓ Chặn câu hỏi ngoài miền y tế</span>
            <span class="trust-pill">✓ Cảnh báo khi bằng chứng yếu/xung đột</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    st.sidebar.markdown("## 🏥 Trạng thái hệ thống")
    st.sidebar.caption("Demo chạy trên dữ liệu/index cục bộ của project.")
    st.sidebar.success("Text retrieval sẵn sàng")
    st.sidebar.success("Image retrieval sẵn sàng")
    st.sidebar.info("BM25 fallback sẵn sàng")

    readiness = load_product_readiness()
    st.sidebar.divider()
    st.sidebar.markdown("### Quality gates")
    if readiness:
        overall = readiness.get("overall_status", "UNKNOWN")
        if overall == "PASS":
            st.sidebar.success(f"Overall: {overall}")
        else:
            st.sidebar.warning(f"Overall: {overall}")
        gates = readiness.get("gates", {})
        important = [
            "answer_level_accuracy",
            "citation_safety",
            "out_of_domain_safety",
            "finding_level_image_eval",
            "confidence_calibration",
            "demo_readiness",
        ]
        for key in important:
            g = gates.get(key, {})
            icon = "✅" if g.get("status") == "PASS" else "⚠️" if g.get("status") == "PARTIAL" else "❌"
            label = key.replace("_", " ").title()
            st.sidebar.caption(f"{icon} {label}: {g.get('status', 'N/A')}")
    else:
        st.sidebar.warning("Chưa có product readiness report")
        st.sidebar.code("python scripts/run_product_readiness_check.py", language="bash")

    st.sidebar.divider()
    with st.sidebar.expander("Chi tiết index kỹ thuật"):
        index_dir = config.PIPELINE_OUTPUT_DIR / "indexes"
        for name in ["text_faiss.index", "text_meta.jsonl", "bm25.pkl", "image_faiss.index", "image_meta.jsonl"]:
            path = index_dir / name
            status = "✅" if path.exists() else "❌"
            st.write(f"{status} `{name}`")

    st.sidebar.divider()
    st.sidebar.markdown("### Lưu ý an toàn")
    st.sidebar.caption(
        "Câu trả lời chỉ hỗ trợ tham khảo dựa trên bằng chứng truy xuất. "
        "Nếu có triệu chứng thật, hãy hỏi bác sĩ/radiologist."
    )


def render_input_panel() -> tuple[str, object, bool]:
    st.markdown('<div class="section-title">💬 Bạn muốn hỏi gì?</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hint-text" style="margin-bottom:.75rem;">Có thể hỏi bằng tiếng Việt hoặc tiếng Anh. '
        'Nếu câu hỏi liên quan ảnh, bạn có thể upload ảnh X-quang bên cạnh.</div>',
        unsafe_allow_html=True,
    )
    selected = st.selectbox("Gợi ý câu hỏi demo", [""] + SAMPLE_QUERIES)
    default_query = selected or SAMPLE_QUERIES[0]
    query = st.text_area(
        "Nội dung câu hỏi",
        value=default_query,
        height=128,
        placeholder="Ví dụ: Phim X-quang ngực có tràn khí màng phổi không?",
        label_visibility="visible",
    )
    run = st.button("🩺 Gửi câu hỏi", use_container_width=True)
    return query, None, run


def render_upload_panel():
    st.markdown('<div class="section-title">📎 Ảnh y tế (nếu có)</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hint-text" style="margin-bottom:.75rem;">Upload ảnh X-quang/ảnh y tế '
        'để hệ thống tìm bằng chứng tương tự.</div>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Tải ảnh lên",
        type=["png", "jpg", "jpeg"],
        label_visibility="collapsed",
    )
    if uploaded is not None:
        st.image(uploaded, caption="Ảnh đã tải lên", use_container_width=True)
        st.success("Ảnh sẽ được dùng để tìm bằng chứng tương tự trong index cục bộ.")
    return uploaded


def render_safety_panel() -> None:
    st.markdown(
        """
        <div class="safety-note">
          <b>Quan trọng:</b> Đây là hệ thống hỗ trợ truy xuất thông tin y tế, không phải công cụ chẩn đoán.
          Nếu bạn có triệu chứng cấp tính như đau ngực, khó thở, sốt cao hoặc chấn thương, hãy liên hệ cơ sở y tế.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_answer(answer, query: str, agent: AgentLoop) -> None:
    label, cls = confidence_label(answer.confidence)
    st.markdown("---")
    st.markdown(f'<div class="user-bubble-wrap"><div class="user-bubble">{_safe_html(query)}</div></div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="assistant-card">
          <div class="answer-heading">
            <div class="answer-title">Câu trả lời tham khảo</div>
            <span class="confidence-badge {cls}">Tin cậy: {label}</span>
          </div>
          <div class="answer-body">{_safe_html(answer.answer)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metric_cols = st.columns(3)
    metric_cols[0].metric("Trích dẫn", len(answer.citations))
    metric_cols[1].metric("Mức tin cậy", label)
    metric_cols[2].metric("Lượt công cụ", answer.tool_calls_used)

    st.markdown("### Bằng chứng truy xuất")
    render_citations(answer)

    with st.expander("Chi tiết kỹ thuật cho demo/bảo vệ"):
        st.markdown("**Route log**")
        route = " → ".join(answer.route_log) if answer.route_log else "Không có route log"
        st.markdown(f"<div class='technical-box'>{_safe_html(route)}</div>", unsafe_allow_html=True)
        telemetry_summary = agent.telemetry.summary() if hasattr(agent, "telemetry") else {}
        if telemetry_summary:
            st.json(telemetry_summary)


def render_citations(answer) -> None:
    if not answer.citations:
        st.warning("Chưa có trích dẫn phù hợp từ corpus đã index.")
        return

    for citation in answer.citations:
        image_html = ""
        if citation.image_path:
            image_html = f"<div class='muted'>Ảnh liên quan: {_safe_html(str(citation.image_path))}</div>"
        span_html = ""
        if citation.text_span:
            span_html = f"<div class='evidence-text'>{_safe_html(citation.text_span)}</div>"
        st.markdown(
            f"""
            <div class="evidence-card">
              <div><span class="ref-badge">[{citation.ref}]</span><b>Nguồn bằng chứng</b></div>
              {span_html}
              <div class="muted" style="margin-top:.65rem;">
                Dataset: {_safe_html(citation.dataset)} · ID: {_safe_html(citation.global_id)} · Record: {_safe_html(citation.record_id or 'n/a')}
              </div>
              {image_html}
            </div>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="Trợ lý y tế có trích dẫn",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    render_sidebar()
    render_header()

    left, right = st.columns([1.18, .82], gap="large")
    with left:
        st.markdown("&nbsp;", unsafe_allow_html=True)  # top padding inside panel
        query, _, run = render_input_panel()
    with right:
        st.markdown("&nbsp;", unsafe_allow_html=True)  # top padding inside panel
        uploaded = render_upload_panel()
        st.markdown("<div style='margin-top:1rem;'></div>", unsafe_allow_html=True)
        render_safety_panel()

    if run:
        if not query.strip():
            st.error("Vui lòng nhập câu hỏi trước khi gửi.")
            return

        image_path = None
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".png"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                image_path = tmp.name

        with st.spinner("Đang truy xuất bằng chứng và kiểm tra độ phù hợp..."):
            agent = load_agent()
            answer = agent.run(query.strip(), image_path=image_path)

        render_answer(answer, query.strip(), agent)


if __name__ == "__main__":
    main()
