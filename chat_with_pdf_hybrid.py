import os
import re
import time
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_google_genai._common import GoogleGenerativeAIError
import tempfile


# ---------------------------------------------------------------------------
# Visual theme: load external NotebookLM-inspired CSS (no logic changes)
# ---------------------------------------------------------------------------
CSS_PATH = os.path.join(os.path.dirname(__file__), "notebooklm_theme.css")
if os.path.exists(CSS_PATH):
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Model configuration – best available for Tier 1 / paid
# ---------------------------------------------------------------------------
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "llama3.1:8b")

# Gemini 2.5 models
# - GEMINI_MODEL: used for hybrid + judge (Pro by default)
# - GEMINI_FLASH_MODEL: used for "Gemini only" mode (Flash 2.5 by default)
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-pro")
GEMINI_JUDGE_MODEL = os.getenv("GEMINI_JUDGE_MODEL", "gemini-2.5-pro")
GEMINI_FLASH_MODEL = os.getenv("GEMINI_FLASH_MODEL", "gemini-2.5-flash")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

ollama_kwargs = {"base_url": OLLAMA_BASE_URL}
ollama_embeddings = OllamaEmbeddings(model=OLLAMA_EMBEDDING_MODEL, **ollama_kwargs)
ollama_llm = ChatOllama(model=OLLAMA_LLM_MODEL, temperature=0.35, **ollama_kwargs)

gemini_llm = None
gemini_judge_llm = None
gemini_embeddings = None
if GOOGLE_API_KEY:
    os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY
    try:
        gemini_llm = ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=0.2)
        gemini_judge_llm = ChatGoogleGenerativeAI(model=GEMINI_JUDGE_MODEL, temperature=0.15)
        gemini_embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    except Exception:
        gemini_llm = None
        gemini_judge_llm = None
        gemini_embeddings = None


def _invoke_gemini_with_retry(llm, prompt, max_retries=3):
    """Call Gemini with retry on 429 (rate limit)."""
    last_err = None
    for attempt in range(max_retries):
        try:
            res = llm.invoke(prompt)
            return getattr(res, "content", str(res))
        except GoogleGenerativeAIError as e:
            last_err = e
            msg = str(e)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                delay = 60
                m = re.search(r"retry in ([0-9]+(?:\.[0-9]+)?)s", msg, re.I)
                if m:
                    delay = min(int(float(m.group(1)) + 2), 120)
                if attempt < max_retries - 1:
                    time.sleep(delay)
                    continue
            raise
        except Exception as e:
            last_err = e
            raise
    if last_err:
        raise last_err
    return None


HYBRID_PERSONA = """
You are an advanced research assistant working over one or more PDF documents.

Overall goals:
- Give NotebookLM‑style answers: deep, structured, highly detailed, and easy to skim.
- Be strictly grounded in the retrieved PDF context and chat history. Do NOT use outside knowledge.
- Prefer saying “the documents do not state X” over guessing or hallucinating.

When you answer:
- Start with a very short **summary section** (2–3 sentences) answering the question directly.
- Then add **structured sections with headings**, for example:
  - **Key points / main findings**
  - **Step‑by‑step reasoning / explanation**
  - **Relevant definitions, numbers, or examples from the PDFs**
- Use bullet points and short paragraphs so the user can quickly scan.
- Explicitly reference PDF details when possible (e.g. “In the section that describes …”, “One part of the document explains that …”).
- If the PDFs are partially relevant, clearly separate:
  - what **is** supported by the PDFs, and
  - what **cannot** be answered from the PDFs.
"""


def build_rag_prompt(context: str, chat_history: str, question: str) -> str:
    return f"""
{HYBRID_PERSONA}

=== Retrieved PDF context ===
{context}

=== Chat history ===
{chat_history or "(no prior messages)"}

=== Task ===
Given ONLY the information in the PDF context above (and chat history when relevant),
answer the question in detail and as accurately as possible.

Question: {question}
"""


def build_judge_prompt(context: str, chat_history: str, question: str, gemini_answer: str | None, ollama_answer: str) -> str:
    return f"""
You are an expert judge and editor. Your task is to produce the single best answer to the user's question.

Inputs:
- The user's question.
- The exact retrieved excerpts from the PDFs (ground truth).
- Two candidate answers (from different models).

Instructions:
1. Read the PDF context carefully; it is the only source of truth.
2. Compare both answers for: factual accuracy vs context, completeness, clarity, and use of specific details (numbers, names, citations).
3. Produce ONE final answer that:
   - Is fully accurate according to the PDF context; correct or remove any wrong claims.
   - Merges the best parts of both answers where useful.
   - Is detailed, well-structured (sections, bullets), and easy to follow.
   - Does not mention "models", "Gemini", "Ollama", or that you are choosing between answers.

=== Question ===
{question}

=== Retrieved PDF context (ground truth) ===
{context}

=== Chat history ===
{chat_history or "(no prior messages)"}

=== Candidate A (Gemini) ===
{gemini_answer or "(Unavailable.)"}

=== Candidate B (Ollama) ===
{ollama_answer}

Produce the best possible final answer based on the PDF context and the two candidates above.
"""


st.set_page_config(page_title="RAG WORKFORCE", layout="wide")

# ---------------------------------------------------------------------------
# Top header (NotebookLM-style, visual only)
# ---------------------------------------------------------------------------
st.markdown(
    """
<div class="nlm-header">
  <div class="nlm-header-inner">
    <div class="nlm-header-left">
      <div class="nlm-logo">
        <div class="nlm-logo-inner">λ</div>
      </div>
      <div>
        <div class="nlm-title">RAG WORKFORCE</div>
        <div class="nlm-subtitle">
          Research assistant over your PDFs using Gemini &amp; Ollama.
        </div>
        <div class="nlm-pills">
          <span class="nlm-pill">RAG • PDFs</span>
          <span class="nlm-pill">Gemini 2.5 Pro &amp; Flash</span>
          <span class="nlm-pill">Local Ollama</span>
        </div>
      </div>
    </div>
    <div class="nlm-header-right">
      <div class="nlm-badge"><span class="key">Status</span>• Interactive research dashboard</div>
      <div class="nlm-badge"><span class="key">Mode control</span>• Hybrid / Gemini / Ollama</div>
    </div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Three-panel layout shell (Sources | Conversation | Studio)
# ---------------------------------------------------------------------------
col_sources, col_chat, col_studio = st.columns([1.1, 1.8, 1.1])

with col_sources:
    st.markdown(
        """
<div class="nlm-panel">
  <div class="nlm-panel-title">Sources</div>
  <div class="nlm-panel-heading">Sources &amp; mode</div>
  <div class="nlm-panel-description">
    Upload PDFs and choose how the assistant should reason over them.
  </div>
  <div class="nlm-upload-wrapper">
""",
        unsafe_allow_html=True,
    )

    # Empty label so we don't repeat text between cards; heading above acts as label
    uploaded_files = st.file_uploader("", accept_multiple_files=True, type=["pdf"])

    st.markdown("</div>", unsafe_allow_html=True)


if uploaded_files:
    st.markdown(
        '<div class="nlm-mode-label">CHOOSE HOW TO ANSWER FROM YOUR PDFS:</div>',
        unsafe_allow_html=True,
    )
    # Step 1: let user choose which RAG mode to use
    mode = st.radio(
        "Mode",
        [
            "Hybrid – Gemini + Ollama (judge)",
            "Gemini only (Gemini embeddings + Gemini LLM)",
            "Ollama only (local Ollama)",
        ],
        index=0,
        label_visibility="collapsed",
    )

    # Normalize mode to a simple key for session tracking
    if mode.startswith("Hybrid"):
        mode_key = "hybrid"
    elif mode.startswith("Gemini"):
        mode_key = "gemini"
    else:
        mode_key = "ollama"

    # Step 2: explicit Start button to begin processing
    start_pressed = st.button("🚀 Start analysis with selected mode", use_container_width=True)

    if start_pressed and (
        "hybrid_vector_store" not in st.session_state
        or st.session_state.get("hybrid_mode") != mode_key
    ):
        documents = []

        # Choose embeddings based on selected mode
        if mode_key == "ollama":
            embedding_model = ollama_embeddings
            embeddings_label = f"Ollama `{OLLAMA_EMBEDDING_MODEL}`"
        elif mode_key == "gemini":
            if not gemini_embeddings:
                st.error(
                    "Gemini embeddings are not available. Make sure GOOGLE_API_KEY is set "
                    "and that your project has access to the Gemini embedding model."
                )
                embedding_model = None
            else:
                embedding_model = gemini_embeddings
                embeddings_label = "Gemini (gemini-embedding-001)"
        else:  # hybrid: prefer Gemini embeddings when available, otherwise Ollama
            if gemini_embeddings:
                embedding_model = gemini_embeddings
                embeddings_label = "Gemini (gemini-embedding-001)"
            else:
                embedding_model = ollama_embeddings
                embeddings_label = f"Ollama `{OLLAMA_EMBEDDING_MODEL}`"

        if embedding_model is not None:
            with st.spinner("Processing your PDFs for RAG..."):
                with tempfile.TemporaryDirectory() as temp_dir:
                    for file in uploaded_files:
                        temp_file_path = os.path.join(temp_dir, file.name)
                        with open(temp_file_path, "wb") as f:
                            f.write(file.getbuffer())
                        loader = PyPDFLoader(temp_file_path)
                        documents.extend(loader.load())

                    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=200)
                    docs = splitter.split_documents(documents)
                    st.caption(
                        f"Indexing {len(docs)} chunks with {embeddings_label} embeddings..."
                    )
                    st.session_state.hybrid_vector_store = FAISS.from_documents(docs, embedding_model)
                    st.session_state.hybrid_mode = mode_key
                    st.session_state.hybrid_embeddings_label = embeddings_label

            st.success("✅ PDFs processed for RAG. You can now start chatting below.")

    # Only show chat interface after analysis has been started and vector store exists
    with col_chat:
        st.markdown(
            """
<div class="nlm-panel nlm-chat-container">
  <div class="nlm-panel-title">Conversation</div>
  <div class="nlm-panel-heading">Chat</div>
  <div class="nlm-panel-description">
    Ask questions once analysis has started. Responses are grounded strictly in your PDFs.
  </div>
</div>
""",
            unsafe_allow_html=True,
        )

        if "hybrid_vector_store" in st.session_state:
            if "hybrid_messages" not in st.session_state:
                st.session_state.hybrid_messages = []

            for message in st.session_state.hybrid_messages:
                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

            # Single chat input under the card (no extra label text argument)
            user_input = st.chat_input("")

            if user_input:
                st.session_state.hybrid_messages.append({"role": "user", "content": user_input})
                with st.chat_message("user"):
                    st.markdown(user_input)

                retriever = st.session_state.hybrid_vector_store.as_retriever(
                    search_type="mmr",
                    search_kwargs={"k": 14, "fetch_k": 60, "lambda_mult": 0.65},
                )

                chat_history = ""
                if len(st.session_state.hybrid_messages) > 1:
                    for msg in st.session_state.hybrid_messages[:-1]:
                        role = "User" if msg["role"] == "user" else "Assistant"
                        chat_history += f"{role}: {msg['content']}\n\n"

                with st.spinner("Retrieving context and generating the answer..."):
                    docs = retriever.invoke(user_input)
                    context_text = "\n\n---\n\n".join(
                        f"(page {doc.metadata.get('page', 'unknown')}): {doc.page_content}"
                        for doc in docs
                    )

                    rag_prompt = build_rag_prompt(context_text, chat_history, user_input)

                    final_answer = ""
                    provenance = ""
                    gemini_answer = None
                    ollama_answer = None

                    # Mode 1: Hybrid – Gemini + Ollama with Gemini judge
                    if mode.startswith("Hybrid"):
                        if gemini_llm:
                            try:
                                gemini_answer = _invoke_gemini_with_retry(gemini_llm, rag_prompt)
                            except Exception as e:
                                st.warning(f"Gemini error: {e}. Falling back to Ollama‑only.")
                                gemini_answer = None

                        o_res = ollama_llm.invoke(rag_prompt)
                        ollama_answer = getattr(o_res, "content", str(o_res))

                        final_answer = ollama_answer
                        provenance = "Ollama only"

                        if gemini_answer:
                            judge_llm = gemini_judge_llm or gemini_llm
                            if judge_llm:
                                try:
                                    judge_prompt = build_judge_prompt(
                                        context_text,
                                        chat_history,
                                        user_input,
                                        gemini_answer,
                                        ollama_answer,
                                    )
                                    final_answer = _invoke_gemini_with_retry(judge_llm, judge_prompt)
                                    provenance = "Hybrid (Gemini 2.5 Pro judge: Gemini + Ollama)"
                                except Exception as e:
                                    st.warning(f"Judge step failed ({e}); using best of two.")
                                    final_answer = (
                                        gemini_answer if len(gemini_answer) >= len(ollama_answer) else ollama_answer
                                    )
                                    provenance = "Hybrid (judge failed; used longer answer)"
                            else:
                                final_answer = (
                                    gemini_answer if len(gemini_answer) > len(ollama_answer) else ollama_answer
                                )
                                provenance = "Hybrid (length heuristic)"

                    # Mode 2: Gemini only – use Gemini LLM (Flash 2.5) directly on RAG prompt
                    elif mode.startswith("Gemini only"):
                        if not GOOGLE_API_KEY:
                            st.error("Gemini is not configured (missing or invalid GOOGLE_API_KEY).")
                        else:
                            try:
                                gemini_flash_llm = ChatGoogleGenerativeAI(
                                    model=GEMINI_FLASH_MODEL,
                                    temperature=0.25,
                                )
                                final_answer = _invoke_gemini_with_retry(gemini_flash_llm, rag_prompt)
                                provenance = f"Gemini only (RAG over PDFs, model={GEMINI_FLASH_MODEL})"
                            except Exception as e:
                                st.error(f"Gemini error while answering: {e}")
                                final_answer = ""

                    # Mode 3: Ollama only – pure local model
                    else:
                        o_res = ollama_llm.invoke(rag_prompt)
                        final_answer = getattr(o_res, "content", str(o_res))
                        provenance = "Ollama only (local)"

                if final_answer:
                    with st.chat_message("assistant"):
                        st.markdown(final_answer)
                        st.caption(f"_Answer source: {provenance}_")

                        if mode.startswith("Hybrid"):
                            with st.expander("View individual model answers"):
                                if ollama_answer is not None:
                                    st.markdown("**Ollama answer**")
                                    st.markdown(ollama_answer)
                                if gemini_answer:
                                    st.markdown("---")
                                    st.markdown("**Gemini answer**")
                                    st.markdown(gemini_answer)

                    st.session_state.hybrid_messages.append({"role": "assistant", "content": final_answer})
else:
    with col_chat:
        st.info("Please upload one or more PDFs in the Sources panel, then choose a mode and click Start analysis.")

with col_studio:
    st.markdown(
        """
<div class="nlm-panel">
  <div class="nlm-panel-title">History</div>
  <div class="nlm-panel-heading">Recent questions</div>
</div>
""",
        unsafe_allow_html=True,
    )

    # Build compact history cards from chat messages (user + assistant pairs)
    history = st.session_state.get("hybrid_messages", [])
    current_q = None
    qa_pairs = []
    for msg in history:
        if msg["role"] == "user":
            current_q = msg["content"]
        elif msg["role"] == "assistant" and current_q:
            qa_pairs.append((current_q, msg["content"]))
            current_q = None

    if not qa_pairs:
        st.caption("No questions yet. Ask something in the chat to see it appear here.")
    else:
        # Show last few pairs (most recent first)
        for q, a in reversed(qa_pairs[-4:]):
            st.markdown(
                f"""
<div class="nlm-studio-card">
  <div class="nlm-studio-card-title">Q</div>
  <div style="font-size:0.8rem; color:var(--text-primary); margin-bottom:0.3rem;">
    {q}
  </div>
</div>
""",
                unsafe_allow_html=True,
            )
            with st.expander("Read more"):
                st.markdown(a)

