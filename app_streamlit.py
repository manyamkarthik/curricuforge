import streamlit as st
import os
import re
import json
import base64
import datetime
import numpy as np
import fitz
import lancedb
from pathlib import Path
from dotenv import load_dotenv
from huggingface_hub import InferenceClient
from sentence_transformers import SentenceTransformer

load_dotenv()
HF_API_KEY = os.getenv("HF_API_KEY")

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

embedding_model = load_embedding_model()

st.set_page_config(
    page_title="CurricuForge | Bapatla Engineering College",
    page_icon="image.png",
    layout="wide",
    initial_sidebar_state="expanded",
)

def get_base64_image(path: str) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode()

LOGO_B64 = get_base64_image("image.png")
DIFFICULTY_LEVELS = ["Beginner", "Intermediate", "Advanced"]

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, p, h1, h2, h3, h4, h5, h6, span, div, li, a, label,
input, textarea, select {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
}

#MainMenu, footer { display: none; }
.stApp .main .block-container { padding-top: 1rem; }

section[data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #e8eaed; }
section[data-testid="stSidebar"] label { color: #5f6368 !important; font-weight: 500 !important; font-size: 0.85rem !important; }
section[data-testid="stSidebar"] hr { border-color: #e8eaed; margin: 0.75rem 0; }

.stApp button[kind="primary"] {
    background-color: #1a73e8 !important; color: white !important;
    border: none !important; border-radius: 8px !important;
    font-weight: 500 !important; height: 44px; transition: all 0.2s ease;
}
.stApp button[kind="primary"]:hover {
    background-color: #1557b0 !important;
    box-shadow: 0 1px 3px rgba(0,0,0,0.12), 0 2px 8px rgba(26,115,232,0.25);
}
.stApp button[kind="secondary"] {
    border: 1px solid #dadce0 !important; border-radius: 8px !important;
    color: #3c4043 !important; background: #fff !important;
    font-weight: 500 !important; transition: all 0.15s ease;
}
.stApp button[kind="secondary"]:hover {
    background-color: #f8f9fa !important; border-color: #1a73e8 !important; color: #1a73e8 !important;
}
.stApp [data-testid="stDownloadButton"] button {
    background: #f8f9fa !important; color: #3c4043 !important;
    border: 1px solid #dadce0 !important; border-radius: 8px !important; font-weight: 500 !important;
}
.stApp [data-testid="stTabs"] button[role="tab"] { font-weight: 500; color: #5f6368; }
.stApp [data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: #1a73e8; font-weight: 600; }
.stApp [data-testid="stTextInput"] input { border-radius: 8px; border: 1px solid #dadce0; font-size: 0.95rem; }
.stApp [data-testid="stTextInput"] input:focus { border-color: #1a73e8; box-shadow: 0 0 0 2px rgba(26,115,232,0.2); }

.app-footer {
    text-align: center; color: #9aa0a6; font-size: 0.78rem;
    padding: 2rem 0 0.5rem; border-top: 1px solid #e8eaed; margin-top: 2rem;
}
</style>
""", unsafe_allow_html=True)

# ── Session State ────────────────────────────────────────────────────────────
for key, default in [
    ("history", []), ("current_output", None), ("current_raw", None),
    ("topic_input", ""), ("generation_mode", "Topic-Based"),
]:
    if key not in st.session_state:
        st.session_state[key] = default

SYSTEM_MESSAGE = (
    "You are an expert curriculum designer assisting university professors. "
    "You create structured, industry-aligned course curricula that professors "
    "can directly adopt for their university courses. Provide actionable content "
    "with clear learning outcomes, assessments, and resources. "
    "Always respond with well-formatted markdown using the exact heading structure requested."
)

QUICK_TOPICS = [
    "Machine Learning", "Web Development", "Data Science", "Cybersecurity",
    "Cloud Computing", "Mobile App Dev", "Blockchain", "DevOps",
]

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        f'<div style="text-align:center;padding:0.25rem 0;">'
        f'<img src="data:image/png;base64,{LOGO_B64}" style="height:64px;width:auto;" />'
        f'</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "<p style='text-align:center;font-weight:600;color:#202124;font-size:0.85rem;margin:0;'>"
        "Bapatla Engineering College</p>"
        "<p style='text-align:center;color:#5f6368;font-size:0.75rem;margin:0;'>CurricuForge</p>",
        unsafe_allow_html=True,
    )
    st.divider()

    course_duration = st.select_slider(
        "Course Duration (weeks)", options=list(range(4, 19)), value=12,
    )
    detail_level = st.radio(
        "Detail Level",
        ["Standard", "Detailed (week-by-week)", "Comprehensive (full syllabus)"],
    )

    if st.session_state.history:
        st.divider()
        st.markdown("**History**")
        for i, entry in enumerate(reversed(st.session_state.history)):
            label = entry["topic"][:28] + ("..." if len(entry["topic"]) > 28 else "")
            if st.button(label, key=f"hist_{i}", use_container_width=True):
                st.session_state.current_output = entry["parsed"]
                st.session_state.current_raw = entry["raw"]
                st.session_state.topic_input = entry["topic"]
                st.rerun()

    st.divider()
    st.caption("v2.0 | Powered by Mistral AI")


# ── Shared Functions ─────────────────────────────────────────────────────────
def build_prompt(topic, duration, detail):
    level_str = ", ".join(DIFFICULTY_LEVELS)
    sections = (
        "For EACH level provide these sections with exact markdown headings:\n"
        "### Course Title\n### Prerequisites\n### Duration\n"
        "### Topics\n(numbered list with brief descriptions)\n"
        "### Learning Outcomes\n(bulleted list)\n"
        "### Assessment Methods\n(bulleted list)\n"
        "### Recommended Resources\n(bulleted list of textbooks, tools, references)\n"
        "### Relevant Job Roles\n(bulleted list)\n"
    )
    if "Detailed" in detail:
        sections += "### Week-by-Week Breakdown\n(numbered by week with topic and activities)\n"
    if "Comprehensive" in detail:
        sections += "### Certifications\n### Capstone Project\n"
    return (
        f"Create a professional university-level curriculum for '{topic}'.\n"
        f"For a professor to use directly. Duration: {duration} weeks.\n"
        f"Levels: {level_str}\n\n"
        f"Use EXACT format: ## LEVEL: <LevelName>\n\n{sections}\n"
        "Be specific, no repetitions across levels, progressively build.\n"
    )

def call_api(topic, duration, detail):
    if not HF_API_KEY:
        return {"success": False, "error": "HF_API_KEY not found. Set it in your .env file."}
    try:
        client = InferenceClient(token=HF_API_KEY)
        resp = client.chat_completion(
            model="mistralai/Mistral-7B-Instruct-v0.2",
            messages=[
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": build_prompt(topic, duration, detail)},
            ],
            max_tokens=2048, temperature=0.7,
        )
        return {"success": True, "content": resp.choices[0].message.content}
    except Exception as e:
        return {"success": False, "error": str(e)}

def call_rag_api(context, duration):
    if not HF_API_KEY:
        return {"success": False, "error": "HF_API_KEY not found. Set it in your .env file."}
    prompt = (
        f"You are an academic curriculum restructuring engine.\n\n"
        f"Use ONLY the following retrieved document sections:\n\n{context}\n\n"
        f"Restructure this into a structured {duration}-week academic course plan.\n"
        f"Include:\n- Course Overview\n- Weekly Breakdown (Week 1 to Week {duration})\n"
        f"- Learning Outcomes\n- Assessment Strategy\n- Recommended Resources\n\n"
        f"Do NOT add external information. Stay faithful to the document content."
    )
    try:
        client = InferenceClient(token=HF_API_KEY)
        resp = client.chat_completion(
            model="mistralai/Mistral-7B-Instruct-v0.2",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048, temperature=0.3,
        )
        return {"success": True, "content": resp.choices[0].message.content}
    except Exception as e:
        return {"success": False, "error": str(e)}

def clean_response(raw):
    text = raw.strip()
    text = re.sub(r"^```(?:markdown)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    text = text.replace("**##", "##").replace("## **", "## ").replace("### **", "### ")
    text = re.sub(r"(##[^#\n]+)\*\*", r"\1", text)
    return text.strip()

def parse_curriculum(raw):
    raw = clean_response(raw)
    levels = {}
    for part in re.split(r"##\s*\**\s*LEVEL:\s*", raw, flags=re.IGNORECASE)[1:]:
        lines = part.strip().split("\n", 1)
        name = lines[0].strip().rstrip("#").strip().strip("*").strip()
        body = lines[1] if len(lines) > 1 else ""
        secs = {}
        for sec in re.split(r"###\s*\**\s*", body)[1:]:
            sl = sec.strip().split("\n", 1)
            key = sl[0].strip().rstrip("#").strip().strip("*").strip()
            secs[key] = sl[1].strip() if len(sl) > 1 else ""
        for k in DIFFICULTY_LEVELS:
            if k.lower() in name.lower():
                levels[k] = secs; break
        else:
            levels[name] = secs
    return levels or None

def to_markdown(p, t):
    o = [f"# Curriculum: {t}\n"]
    for l, s in p.items():
        o.append(f"\n## {l}\n")
        for k, v in s.items(): o.append(f"### {k}\n{v}\n")
    return "\n".join(o)

def to_text(p, t):
    o = [f"CURRICULUM: {t}", "=" * 50]
    for l, s in p.items():
        o += [f"\n{'─'*50}", f"  {l.upper()}", f"{'─'*50}"]
        for k, v in s.items():
            o += [f"\n{k}:", v.replace("**","").replace("*","").replace("- ","  - ")]
    return "\n".join(o)

def to_json(p, t):
    return json.dumps({"topic": t, "levels": p}, indent=2)

def extract_text_from_pdf(file):
    text = ""
    with fitz.open(stream=file.read(), filetype="pdf") as doc:
        for page in doc:
            text += page.get_text()
    return text

def chunk_text(text, chunk_size=800):
    return [text[i:i+chunk_size] for i in range(0, len(text), chunk_size)]

def save_history(topic, parsed, raw):
    st.session_state.history.append({
        "topic": topic, "parsed": parsed, "raw": raw,
        "timestamp": datetime.datetime.now().isoformat(),
    })
    if len(st.session_state.history) > 10:
        st.session_state.history = st.session_state.history[-10:]


# ── Main Content ─────────────────────────────────────────────────────────────

st.markdown("## CurricuForge")
st.markdown("Generate structured, university-level curricula for any course topic "
            "or upload an existing document to restructure it.")

# Mode toggle
mode = st.radio(
    "Generation Mode",
    ["Topic-Based", "Document-Based (RAG)"],
    horizontal=True,
    key="mode_radio",
)

# ── Topic-Based Mode ─────────────────────────────────────────────────────────
if mode == "Topic-Based":
    st.markdown("**Popular course topics**")
    r1 = st.columns(4)
    for i, t in enumerate(QUICK_TOPICS[:4]):
        with r1[i]:
            if st.button(t, key=f"q_{i}", use_container_width=True):
                st.session_state.topic_input = t; st.rerun()
    r2 = st.columns(4)
    for i, t in enumerate(QUICK_TOPICS[4:]):
        with r2[i]:
            if st.button(t, key=f"q_{i+4}", use_container_width=True):
                st.session_state.topic_input = t; st.rerun()

    topic = st.text_input(
        "Course Topic", value=st.session_state.topic_input,
        placeholder="Enter the subject you want to create a curriculum for...",
    )
    generate = st.button("Generate Curriculum", type="primary", use_container_width=True)

    if generate:
        if not topic.strip():
            st.warning("Please enter a course topic.")
        else:
            with st.status("Generating curriculum...", expanded=True) as status:
                st.write(f"Duration: {course_duration}w | Levels: {', '.join(DIFFICULTY_LEVELS)}")
                st.write("Calling Mistral-7B...")
                result = call_api(topic, course_duration, detail_level)
                if result["success"]:
                    cleaned = clean_response(result["content"])
                    parsed = parse_curriculum(cleaned)
                    st.session_state.current_raw = cleaned
                    st.session_state.current_output = parsed
                    st.session_state.topic_input = topic
                    save_history(topic, parsed, cleaned)
                    status.update(label="Curriculum ready", state="complete", expanded=False)
                else:
                    status.update(label="Generation failed", state="error")
                    st.error(result["error"])

# ── Document-Based (RAG) Mode ────────────────────────────────────────────────
else:
    st.markdown("Upload a curriculum PDF and the AI will restructure it into a "
                f"structured {course_duration}-week course plan based on the document content.")
    uploaded_file = st.file_uploader("Upload Curriculum PDF", type=["pdf"])

    if uploaded_file:
        st.success(f"Uploaded: {uploaded_file.name}")
        generate_rag = st.button("Generate From Document", type="primary", use_container_width=True)

        if generate_rag:
            with st.status("Processing document...", expanded=True) as status:
                st.write("Extracting text from PDF...")
                text = extract_text_from_pdf(uploaded_file)

                if not text.strip():
                    status.update(label="Failed", state="error")
                    st.error("Could not extract text from the PDF. Make sure it contains selectable text.")
                else:
                    st.write(f"Extracted {len(text):,} characters. Chunking...")
                    chunks = chunk_text(text)
                    st.write(f"Created {len(chunks)} chunks. Computing embeddings...")

                    embeddings = embedding_model.encode(chunks)

                    st.write("Building vector index...")
                    db = lancedb.connect("lancedb")
                    table = db.create_table(
                        "curriculum",
                        data=[{"text": chunks[i], "vector": embeddings[i]} for i in range(len(chunks))],
                        mode="overwrite",
                    )

                    st.write("Retrieving relevant sections...")
                    query_embedding = embedding_model.encode(
                        [f"Create a structured {course_duration}-week academic curriculum"]
                    )[0]
                    results = table.search(query_embedding).limit(5).to_list()
                    context = "\n\n".join([r["text"] for r in results])

                    st.write("Generating curriculum from document...")
                    result = call_rag_api(context, course_duration)

                    if result["success"]:
                        cleaned = clean_response(result["content"])
                        st.session_state.current_raw = cleaned
                        st.session_state.current_output = None
                        st.session_state.topic_input = uploaded_file.name.replace(".pdf", "")
                        save_history(
                            f"[RAG] {uploaded_file.name}",
                            None,
                            cleaned,
                        )
                        status.update(label="Curriculum ready", state="complete", expanded=False)
                    else:
                        status.update(label="Generation failed", state="error")
                        st.error(result["error"])
    else:
        with st.container(border=True):
            st.markdown("**How Document-Based mode works**")
            st.markdown(
                "1. Upload a PDF containing course material, syllabus, or reference document\n"
                "2. The system extracts text and finds the most relevant sections\n"
                "3. AI restructures the content into a clean weekly course plan\n"
                "4. The output stays faithful to your document — no external info added"
            )

# ── Info section (shown when no output yet) ──────────────────────────────────
if not st.session_state.current_output and not st.session_state.current_raw:
    st.divider()
    st.markdown("#### How it works")
    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("**1. Choose a topic**")
            st.markdown("Pick from popular topics or upload a PDF document to restructure.")
    with c2:
        with st.container(border=True):
            st.markdown("**2. Configure settings**")
            st.markdown("Set course duration and detail level in the sidebar to match your needs.")
    with c3:
        with st.container(border=True):
            st.markdown("**3. Generate & export**")
            st.markdown("Get a structured curriculum with topics, outcomes, assessments, and resources.")

    st.markdown("#### What you get")
    w1, w2, w3, w4 = st.columns(4)
    with w1:
        with st.container(border=True):
            st.markdown("**Course Structure**")
            st.caption("Topics, prerequisites, and duration for 3 difficulty levels")
    with w2:
        with st.container(border=True):
            st.markdown("**Learning Outcomes**")
            st.caption("Clear, measurable outcomes aligned with industry standards")
    with w3:
        with st.container(border=True):
            st.markdown("**Assessments**")
            st.caption("Evaluation methods and recommended resources for each level")
    with w4:
        with st.container(border=True):
            st.markdown("**Job Roles**")
            st.caption("Industry roles that map to each curriculum level")

# ── Output ───────────────────────────────────────────────────────────────────
if st.session_state.current_output or st.session_state.current_raw:
    st.divider()
    parsed = st.session_state.current_output
    raw = st.session_state.current_raw or ""
    dtopic = st.session_state.topic_input or "Curriculum"

    if parsed:
        tabs = st.tabs(list(parsed.keys()))
        for tab, lname in zip(tabs, parsed.keys()):
            with tab:
                secs = parsed[lname]
                title = secs.get("Course Title", "").strip().strip("*")
                if title:
                    st.markdown(f"#### {title}")
                for k, v in secs.items():
                    if k == "Course Title":
                        continue
                    clean_v = v.strip().strip("*").strip()
                    st.markdown(f"**{k}**")
                    st.markdown(clean_v)
    else:
        st.markdown(clean_response(raw))

    # Downloads
    if parsed:
        md, txt, js = to_markdown(parsed, dtopic), to_text(parsed, dtopic), to_json(parsed, dtopic)
    else:
        md = raw
        txt = raw
        js = json.dumps({"topic": dtopic, "raw": raw}, indent=2)
    slug = dtopic.replace(" ", "_").lower()
    d1, d2, d3 = st.columns(3)
    with d1: st.download_button("Download .md", md, file_name=f"{slug}.md", mime="text/markdown", use_container_width=True)
    with d2: st.download_button("Download .txt", txt, file_name=f"{slug}.txt", mime="text/plain", use_container_width=True)
    with d3: st.download_button("Download .json", js, file_name=f"{slug}.json", mime="application/json", use_container_width=True)

# Footer
st.markdown('<div class="app-footer">CurricuForge v2.0 | Bapatla Engineering College</div>', unsafe_allow_html=True)
