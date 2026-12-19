"""
International PakAngels Institute of AI
AI Question Paper Generator

One codebase, two interfaces:
  Colab / Gradio:  !python app.py --gradio
  Streamlit:       streamlit run app.py

Configure GROQ_API_KEY (and optionally GROQ_MODEL) in your environment
or Streamlit secrets.
"""

import os
import sys
import base64
import json
import re
import tempfile
from pathlib import Path
from typing import Optional

import gradio as gr
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader
from docx import Document as DocxDocument
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether
)
from xml.sax.saxutils import escape


INSTITUTE = "International PakAngels Institute of AI"
ADDRESS = "Islamabad, Pakistan"
DEFAULT_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# Embedded vector logo: a small neural-network / AI-inspired emblem.
LOGO_SVG = """
<svg xmlns="http://www.w3.org/2000/svg" width="150" height="150" viewBox="0 0 150 150">
 <defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">
 <stop offset="0" stop-color="#18a6a6"/><stop offset="1" stop-color="#3156a6"/></linearGradient></defs>
 <circle cx="75" cy="75" r="68" fill="#eef7ff" stroke="url(#g)" stroke-width="7"/>
 <path d="M48 105V48l27-15 27 15v57M48 67h54M48 86h54" fill="none" stroke="url(#g)" stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
 <circle cx="48" cy="48" r="7" fill="#18a6a6"/><circle cx="102" cy="48" r="7" fill="#3156a6"/>
 <circle cx="48" cy="105" r="7" fill="#3156a6"/><circle cx="102" cy="105" r="7" fill="#18a6a6"/>
 <circle cx="75" cy="67" r="8" fill="#3156a6"/><circle cx="75" cy="86" r="8" fill="#18a6a6"/>
</svg>
"""


def read_uploaded_file(file_obj) -> str:
    """Extract readable text from a PDF or DOCX upload."""
    if file_obj is None:
        raise ValueError("Please upload a PDF or Word (.docx) source file.")

    path = getattr(file_obj, "name", None) or str(file_obj)
    suffix = Path(path).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(path)
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    elif suffix == ".docx":
        doc = DocxDocument(path)
        chunks = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                chunks.append(" | ".join(cell.text for cell in row.cells))
        text = "\n".join(chunks)
    elif suffix == ".doc":
        raise ValueError("Legacy .doc files are not supported. Please save the file as .docx or PDF.")
    else:
        raise ValueError("Unsupported file type. Upload a PDF or .docx file.")

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 80:
        raise ValueError("Very little text could be extracted. The PDF may be scanned/image-only; use a text-based PDF or OCR it first.")
    # Keep the request small enough for Groq on-demand token-per-minute limits.
    # Approx. 4,000–5,000 input tokens for typical English source text.
    max_chars = 16000
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[NOTE: Source text shortened to fit model request limits.]"
    return text


def get_api_key(user_key: str = "") -> str:
    key = (user_key or "").strip()
    if not key:
        key = os.getenv("GROQ_API_KEY", "").strip()
    if not key:
        try:
            key = str(st.secrets.get("GROQ_API_KEY", "")).strip()
        except Exception:
            pass
    if not key:
        raise ValueError("API key not found. Enter your Groq API key, set GROQ_API_KEY, or add it to Streamlit secrets.")
    return key


def build_prompt(source_text: str, mcq_count: int, mcq_marks: float,
                 short_count: int, short_marks: float,
                 long_count: int, long_marks: float,
                 extra_instructions: str = "") -> str:
    return f"""
You are an experienced examination paper setter. Create a balanced, accurate question paper
using ONLY the supplied study material. Do not invent facts outside the material.

INSTITUTE: {INSTITUTE}
LOCATION: {ADDRESS}

REQUIRED STRUCTURE:
SECTION A — MULTIPLE CHOICE QUESTIONS
- Exactly {mcq_count} MCQs.
- Each MCQ carries {mcq_marks:g} mark(s).
- Each MCQ must have four options labelled A, B, C, D.
- Provide one correct answer per MCQ in a separate answer key at the very end.
- Avoid duplicate questions and avoid giving away answers in the question wording.

SECTION B — SHORT QUESTIONS
- Exactly {short_count} short questions.
- Each short question carries {short_marks:g} mark(s).
- Number them sequentially.

SECTION C — LONG QUESTIONS
- Exactly {long_count} long questions.
- Each long question carries {long_marks:g} mark(s).
- Number them sequentially.

OUTPUT:
Return valid JSON only, with this exact structure:
{{
 "title": "Question Paper",
 "subject": "Infer a suitable subject from the material",
 "instructions": ["..."],
 "section_a": [{{"question":"...", "options":{{"A":"...","B":"...","C":"...","D":"..."}},"answer":"A"}}],
 "section_b": ["..."],
 "section_c": ["..."]
}}
Do not include markdown fences or commentary. The answer key must not be placed beside MCQs.
Use clear, age-appropriate language. Questions should cover different parts of the material.
If the source material does not support the requested number of distinct questions, make the best possible set without fabricating facts and mention this limitation in instructions.

Additional instructions from user: {extra_instructions or "None"}

SOURCE MATERIAL:
{source_text}
"""


def extract_json(raw: str) -> dict:
    """Extract a JSON object from model output, including fenced or wrapped output."""
    raw = (raw or "").strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.I)
    raw = re.sub(r"\s*```$", "", raw)

    # First try the entire response.
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    # Then locate the outermost JSON object in any surrounding commentary.
    start = raw.find("{")
    if start >= 0:
        depth = 0
        in_string = False
        escaped = False
        for i in range(start, len(raw)):
            ch = raw[i]
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
            else:
                if ch == '"':
                    in_string = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = raw[start:i + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break

    raise ValueError(
        "The AI returned malformed JSON. Please click Generate again. "
        "If the error repeats, try a smaller question count or another supported model."
    )


def generate_question_paper(file_obj, mcq_count, mcq_marks, short_count,
                            short_marks, long_count, long_marks,
                            api_key="", model=DEFAULT_MODEL, extra_instructions=""):
    source = read_uploaded_file(file_obj)
    counts = [int(mcq_count), int(short_count), int(long_count)]
    if any(n < 0 for n in counts) or sum(counts) == 0:
        raise ValueError("Enter non-negative question counts, with at least one question overall.")
    if any(float(x) < 0 for x in [mcq_marks, short_marks, long_marks]):
        raise ValueError("Marks cannot be negative.")

    client = OpenAI(api_key=get_api_key(api_key),
                    base_url="https://api.groq.com/openai/v1")
    prompt = build_prompt(source, *counts[:1], float(mcq_marks),
                          counts[1], float(short_marks), counts[2],
                          float(long_marks), extra_instructions)
    response = client.chat.completions.create(
        model=(model or DEFAULT_MODEL).strip(),
        messages=[
            {"role": "system", "content": "You create reliable examination papers and return strict JSON."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.25,
        max_tokens=2500,
    )
    paper = extract_json(response.choices[0].message.content or "")
    required = ["section_a", "section_b", "section_c"]
    if any(k not in paper for k in required):
        raise ValueError("The AI response is missing one or more question sections. Please generate again.")
    if not all(isinstance(paper[k], list) for k in required):
        raise ValueError("The AI returned an unexpected question-section format. Please generate again.")
    for item in paper["section_a"]:
        if not isinstance(item, dict) or "question" not in item or not isinstance(item.get("options"), dict):
            raise ValueError("The AI returned an invalid MCQ format. Please generate again.")
    paper["_config"] = {
        "mcq_count": int(mcq_count), "mcq_marks": float(mcq_marks),
        "short_count": int(short_count), "short_marks": float(short_marks),
        "long_count": int(long_count), "long_marks": float(long_marks),
    }
    return paper


def paper_to_text(paper: dict) -> str:
    cfg = paper["_config"]
    lines = [INSTITUTE, ADDRESS, "", paper.get("title", "QUESTION PAPER"),
             f"Subject: {paper.get('subject', '________________')}", "",
             f"SECTION A — MCQs ({cfg['mcq_count']} × {cfg['mcq_marks']:g} = {cfg['mcq_count']*cfg['mcq_marks']:g} marks)"]
    for i, q in enumerate(paper.get("section_a", []), 1):
        lines.append(f"{i}. {q.get('question','')}")
        for k in ["A", "B", "C", "D"]:
            lines.append(f"   {k}) {q.get('options', {}).get(k, '')}")
    lines += ["", f"SECTION B — SHORT QUESTIONS ({cfg['short_count']} × {cfg['short_marks']:g} = {cfg['short_count']*cfg['short_marks']:g} marks)"]
    for i, q in enumerate(paper.get("section_b", []), 1):
        lines.append(f"{i}. {q}")
    lines += ["", f"SECTION C — LONG QUESTIONS ({cfg['long_count']} × {cfg['long_marks']:g} = {cfg['long_count']*cfg['long_marks']:g} marks)"]
    for i, q in enumerate(paper.get("section_c", []), 1):
        lines.append(f"{i}. {q}")
    lines += ["", "ANSWER KEY — SECTION A"]
    for i, q in enumerate(paper.get("section_a", []), 1):
        lines.append(f"{i}. {q.get('answer', 'Not provided')}")
    return "\n".join(lines)


def create_pdf(paper: dict) -> str:
    cfg = paper["_config"]
    fd, out_path = tempfile.mkstemp(prefix="pakangels_question_paper_", suffix=".pdf")
    os.close(fd)
    doc = SimpleDocTemplate(out_path, pagesize=A4, rightMargin=19*mm,
                            leftMargin=19*mm, topMargin=17*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="Institute", parent=styles["Title"], fontName="Helvetica-Bold",
                              fontSize=16, leading=20, alignment=TA_CENTER, textColor=colors.HexColor("#174a78"), spaceAfter=3))
    styles.add(ParagraphStyle(name="Address", parent=styles["Normal"], fontSize=9, leading=12,
                              alignment=TA_CENTER, textColor=colors.HexColor("#536579"), spaceAfter=10))
    styles.add(ParagraphStyle(name="PaperTitle", parent=styles["Heading2"], alignment=TA_CENTER,
                              fontSize=13, leading=16, spaceAfter=9))
    styles.add(ParagraphStyle(name="Section", parent=styles["Heading2"], fontSize=11,
                              leading=14, textColor=colors.HexColor("#174a78"), spaceBefore=12, spaceAfter=7))
    styles.add(ParagraphStyle(name="Question", parent=styles["BodyText"], fontSize=9.5,
                              leading=14, spaceAfter=4))
    styles.add(ParagraphStyle(name="Option", parent=styles["BodyText"], fontSize=9,
                              leading=12, leftIndent=12, spaceAfter=2))
    story = [
        Paragraph(escape(INSTITUTE), styles["Institute"]),
        Paragraph(escape(ADDRESS), styles["Address"]),
        Paragraph(escape(paper.get("title", "QUESTION PAPER").upper()), styles["PaperTitle"]),
        Paragraph(f"<b>Subject:</b> {escape(str(paper.get('subject','________________')))}", styles["Question"]),
        Spacer(1, 5),
    ]
    instructions = paper.get("instructions", [])
    if instructions:
        story.append(Paragraph("<b>Instructions:</b>", styles["Question"]))
        for item in instructions:
            story.append(Paragraph("• " + escape(str(item)), styles["Question"]))

    a_total = cfg["mcq_count"] * cfg["mcq_marks"]
    b_total = cfg["short_count"] * cfg["short_marks"]
    c_total = cfg["long_count"] * cfg["long_marks"]
    story.append(Paragraph(f"SECTION A — MULTIPLE CHOICE QUESTIONS ({cfg['mcq_count']} × {cfg['mcq_marks']:g} = {a_total:g} marks)", styles["Section"]))
    for i, q in enumerate(paper.get("section_a", []), 1):
        group = [Paragraph(f"<b>{i}.</b> {escape(str(q.get('question','')))}", styles["Question"])]
        opts = q.get("options", {})
        for key in ["A", "B", "C", "D"]:
            group.append(Paragraph(f"{key}) {escape(str(opts.get(key,'')))}", styles["Option"]))
        group.append(Spacer(1, 4))
        story.append(KeepTogether(group))

    story.append(Paragraph(f"SECTION B — SHORT QUESTIONS ({cfg['short_count']} × {cfg['short_marks']:g} = {b_total:g} marks)", styles["Section"]))
    for i, q in enumerate(paper.get("section_b", []), 1):
        story.append(Paragraph(f"<b>{i}.</b> {escape(str(q))}", styles["Question"]))

    story.append(Paragraph(f"SECTION C — LONG QUESTIONS ({cfg['long_count']} × {cfg['long_marks']:g} = {c_total:g} marks)", styles["Section"]))
    for i, q in enumerate(paper.get("section_c", []), 1):
        story.append(Paragraph(f"<b>{i}.</b> {escape(str(q))}", styles["Question"]))

    story.append(PageBreak())
    story.append(Paragraph("TEACHER'S ANSWER KEY — SECTION A", styles["Section"]))
    for i, q in enumerate(paper.get("section_a", []), 1):
        story.append(Paragraph(f"{i}. {escape(str(q.get('answer','Not provided')))}", styles["Question"]))

    def footer(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawCentredString(A4[0] / 2, 10*mm, f"{INSTITUTE}  |  Page {document.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return out_path


def run_gradio():
    with gr.Blocks(title="AI Question Paper Generator", theme=gr.themes.Soft()) as demo:
        logo_uri = "data:image/svg+xml;base64," + base64.b64encode(LOGO_SVG.encode("utf-8")).decode("ascii")
        gr.HTML(f"""
        <div style="text-align:center;padding:10px">
          <img src="{logo_uri}" alt="PakAngels AI logo" style="width:88px;height:88px">
          <h1 style="margin:4px 0;color:#174a78">{INSTITUTE}</h1>
          <p style="margin:0;color:#64748b">{ADDRESS} · AI Question Paper Generator</p>
        </div>
        """)
        gr.Markdown("Upload a **PDF or Word (.docx)** chapter/notes, set the paper pattern, and generate a printable question paper. The app limits extracted source text to approximately 16,000 characters per request to avoid Groq rate-limit errors.")
        with gr.Row():
            source = gr.File(label="Study material (PDF or DOCX)", file_types=[".pdf", ".docx"], type="filepath")
            with gr.Column():
                api_key = gr.Textbox(label="Groq API key (optional if configured in environment)", type="password")
                model = gr.Textbox(label="Model", value=DEFAULT_MODEL)
                extra = gr.Textbox(label="Additional instructions (optional)", lines=3)
        gr.Markdown("### Paper pattern")
        with gr.Row():
            mcq_n = gr.Number(label="Section A: Number of MCQs", value=10, precision=0, minimum=0)
            mcq_m = gr.Number(label="Marks per MCQ", value=1, minimum=0)
        with gr.Row():
            short_n = gr.Number(label="Section B: Number of short questions", value=5, precision=0, minimum=0)
            short_m = gr.Number(label="Marks per short question", value=2, minimum=0)
        with gr.Row():
            long_n = gr.Number(label="Section C: Number of long questions", value=3, precision=0, minimum=0)
            long_m = gr.Number(label="Marks per long question", value=5, minimum=0)
        generate = gr.Button("Generate Question Paper", variant="primary")
        status = gr.Markdown()
        preview = gr.Textbox(label="Generated question paper (preview)", lines=24)
        pdf_file = gr.File(label="Download question paper PDF")
        def go(f, key, a, m, sn, sm, ln, lm, mod, ins):
            try:
                paper = generate_question_paper(f, int(a), float(m), int(sn), float(sm),
                                                int(ln), float(lm), key, mod, ins)
                pdf = create_pdf(paper)
                return "Question paper generated successfully.", paper_to_text(paper), pdf
            except Exception as e:
                return f"**Error:** {e}", "", None
        generate.click(go, [source, api_key, mcq_n, mcq_m, short_n, short_m, long_n, long_m, model, extra],
                       [status, preview, pdf_file])
    demo.launch(share=True)


def run_streamlit():
    st.set_page_config(page_title="AI Question Paper Generator", page_icon="🧠", layout="wide")
    logo_uri = "data:image/svg+xml;base64," + base64.b64encode(LOGO_SVG.encode("utf-8")).decode("ascii")
    st.markdown(f"""
    <style>
    .inst-title {{text-align:center;color:#174a78;font-size:2rem;font-weight:750;margin-bottom:0}}
    .inst-sub {{text-align:center;color:#64748b;margin-top:3px}}
    .logo {{text-align:center}}
    </style>
    <div class="logo"><img src="{logo_uri}" alt="PakAngels AI logo" width="88"></div>
    <div class="inst-title">{INSTITUTE}</div>
    <div class="inst-sub">{ADDRESS} · AI Question Paper Generator</div>
    <hr>
    """, unsafe_allow_html=True)
    st.write("Upload course material, define the paper pattern, and generate a downloadable PDF question paper. The app limits extracted source text to approximately 16,000 characters per request to avoid Groq rate-limit errors.")
    with st.sidebar:
        st.header("AI configuration")
        api_key = st.text_input("Groq API key", type="password", help="Alternatively configure GROQ_API_KEY in Streamlit secrets.")
        model = st.text_input("Model name", value=DEFAULT_MODEL)
        extra = st.text_area("Additional instructions", placeholder="e.g. Suitable for Grade 8; use simple language.")
        st.caption("Keep your API key private. Do not put it in public source code.")
    uploaded = st.file_uploader("Upload study material", type=["pdf", "docx"])
    st.subheader("Question paper pattern")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Section A — MCQs**")
        mcq_n = st.number_input("Number of MCQs", min_value=0, value=10, step=1)
        mcq_m = st.number_input("Marks per MCQ", min_value=0.0, value=1.0, step=0.5)
    with c2:
        st.markdown("**Section B — Short questions**")
        short_n = st.number_input("Number of short questions", min_value=0, value=5, step=1)
        short_m = st.number_input("Marks per short question", min_value=0.0, value=2.0, step=0.5)
    with c3:
        st.markdown("**Section C — Long questions**")
        long_n = st.number_input("Number of long questions", min_value=0, value=3, step=1)
        long_m = st.number_input("Marks per long question", min_value=0.0, value=5.0, step=0.5)

    total = mcq_n*mcq_m + short_n*short_m + long_n*long_m
    st.info(f"Total questions: {mcq_n + short_n + long_n}  |  Total marks: {total:g}")
    if st.button("Generate Question Paper", type="primary", disabled=uploaded is None):
        try:
            with st.spinner("Reading study material and generating questions..."):
                # Save Streamlit upload to a temporary file for shared parser.
                suffix = Path(uploaded.name).suffix.lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.getvalue())
                    temp_input = tmp.name
                try:
                    paper = generate_question_paper(temp_input, mcq_n, mcq_m, short_n,
                                                    short_m, long_n, long_m, api_key, model, extra)
                    pdf_path = create_pdf(paper)
                finally:
                    try:
                        os.unlink(temp_input)
                    except OSError:
                        pass
            st.session_state["paper_text"] = paper_to_text(paper)
            with open(pdf_path, "rb") as f:
                st.session_state["paper_pdf"] = f.read()
            st.success("Question paper generated.")
        except Exception as e:
            st.error(str(e))

    if "paper_text" in st.session_state:
        st.subheader("Question paper preview")
        st.text_area("Preview", st.session_state["paper_text"], height=520)
        st.download_button("Download question paper (PDF)", data=st.session_state["paper_pdf"],
                           file_name="PakAngels_AI_Question_Paper.pdf", mime="application/pdf")
        st.download_button("Download editable text copy", data=st.session_state["paper_text"],
                           file_name="PakAngels_AI_Question_Paper.txt", mime="text/plain")


if __name__ == "__main__":
    if "--gradio" in sys.argv:
        run_gradio()
    else:
        run_streamlit()
