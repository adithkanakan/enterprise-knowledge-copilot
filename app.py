
"""Enterprise Knowledge Copilot - Black, Neon Green & Neon Red UI."""

import time
from pathlib import Path

import streamlit as st

from src.config import FAISS_INDEX_DIR, INTERACTION_LOG_PATH
from src.retrieval import load_vector_store, retrieve_documents
from src.generation import generate_answer
from src.logging_utils import log_interaction


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Enterprise Knowledge Copilot",
    page_icon="🟢",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 2. CUSTOM CSS THEME
# ============================================================

st.markdown(
    """
    <style>

    /* ---------- COLOR PALETTE ---------- */

    :root {
        --background: #050705;
        --sidebar: #0B100C;
        --panel: #0D130E;
        --panel-light: #121A13;
        --green: #39FF14;
        --green-hover: #70FF52;
        --red: #FF304F;
        --text: #F2FFF2;
        --muted: #91A091;
        --border: #263B29;
    }
    /* Keep ASK COPILOT button text black */
.stFormSubmitButton button,
.stFormSubmitButton button p,
.stFormSubmitButton button span {
    color: #000000 !important;
}

    /* ---------- MAIN APPLICATION ---------- */

    .stApp,
    [data-testid="stAppViewContainer"] {
        background-color: var(--background);
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background-color: var(--background);
    }

    .block-container {
        max-width: 1450px;
        padding-top: 3rem !important;
        padding-bottom: 3rem !important;
        padding-left: 3rem;
        padding-right: 3rem;
    }


    /* ---------- TYPOGRAPHY ---------- */

    h1, h2, h3, h4 {
        color: var(--text) !important;
        letter-spacing: -0.4px;
    }

    h1 {
        font-weight: 800 !important;
    }

    p, label, li {
        color: #C3D2C3;
    }


    /* ---------- SECTION LABELS ---------- */

    .green-label {
        display: block;
        color: var(--green);
        font-size: 12px;
        font-weight: 800;
        letter-spacing: 2px;
        line-height: 1.8;
        padding: 5px 0;
        margin: 0 0 8px 0;
        text-transform: uppercase;
        overflow: visible;
    }

    .green-label::before {
        content: "";
        display: inline-block;
        width: 6px;
        height: 6px;
        background: var(--red);
        border-radius: 50%;
        margin-right: 9px;
        vertical-align: middle;
        box-shadow: 0 0 7px rgba(255, 48, 79, 0.5);
    }


    /* ---------- RED ACCENT ---------- */

    .red-accent {
        width: 48px;
        height: 3px;
        background: var(--red);
        border-radius: 5px;
        margin: 12px 0 16px 0;
        box-shadow: 0 0 8px rgba(255, 48, 79, 0.3);
    }


    /* ---------- SIDEBAR ---------- */

    [data-testid="stSidebar"] {
        background-color: var(--sidebar);
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: var(--green) !important;
    }

    [data-testid="stSidebar"] p {
        color: #B8C8B9;
    }


    /* ---------- INPUT FIELDS ---------- */

    .stTextInput input {
        background-color: var(--panel-light) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--border) !important;
        border-radius: 8px !important;
        min-height: 46px;
    }

    .stTextInput input:focus {
        border: 1px solid var(--green) !important;
        box-shadow: 0 0 0 1px var(--green) !important;
    }

    .stTextInput input::placeholder {
        color: #819082 !important;
    }


    /* ---------- BUTTONS ---------- */

    .stFormSubmitButton button,
    .stButton button {
        background-color: var(--green) !important;
        color: #071007 !important;
        border: 1px solid var(--green) !important;
        border-bottom: 3px solid var(--red) !important;
        border-radius: 7px !important;
        font-weight: 800 !important;
        min-height: 44px;
        transition: all 0.2s ease;
    }

    .stFormSubmitButton button:hover,
    .stButton button:hover {
        background-color: var(--red) !important;
        color: #FFFFFF !important;
        border-color: var(--red) !important;
        box-shadow: 0 0 14px rgba(255, 48, 79, 0.3);
        transform: translateY(-1px);
    }


    /* ---------- QUESTION FORM ---------- */

    [data-testid="stForm"] {
        background-color: var(--panel);
        border: 1px solid var(--border);
        border-radius: 10px;
        padding: 20px;
    }


    /* ---------- METRIC CARDS ---------- */

    [data-testid="stMetric"] {
        background-color: var(--panel);
        border: 1px solid var(--border);
        border-radius: 9px;
        padding: 18px;
        transition: border-color 0.2s ease;
    }

    [data-testid="stMetric"]:hover {
        border-color: var(--red);
    }

    [data-testid="stMetricValue"] {
        color: var(--green) !important;
    }

    [data-testid="stMetricLabel"] {
        color: var(--muted) !important;
    }


    /* ---------- SOURCE EXPANDERS ---------- */

    [data-testid="stExpander"] {
        background-color: var(--panel);
        border: 1px solid var(--border);
        border-radius: 9px;
        margin-bottom: 8px;
    }

    [data-testid="stExpander"] summary:hover {
        color: var(--green) !important;
    }


    /* ---------- ANSWER CONTAINER ---------- */

    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--panel);
        border-color: var(--border) !important;
        border-radius: 10px !important;
    }


    /* ---------- CODE BLOCKS ---------- */

    .stCodeBlock {
        border: 1px solid var(--border);
        border-radius: 8px;
    }


    /* ---------- DIVIDERS ---------- */

    hr {
        border-color: #203323 !important;
    }


    /* ---------- ALERTS ---------- */

    .stAlert {
        border-radius: 8px;
    }


    /* ---------- LOADING ---------- */

    [data-testid="stSpinner"] p {
        color: var(--green) !important;
    }


    /* ---------- LINKS ---------- */

    a {
        color: var(--green) !important;
    }


    /* ---------- FOCUS ---------- */

    *:focus-visible {
        outline-color: var(--green) !important;
    }


    /* ---------- FOOTER ---------- */

    footer {
        visibility: hidden;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 3. LOAD FAISS VECTOR STORE
# ============================================================

@st.cache_resource(show_spinner="Loading knowledge base...")
def get_vector_store():
    """Load and cache the existing FAISS index."""
    return load_vector_store(FAISS_INDEX_DIR)


# ============================================================
# 4. SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="green-label">SYSTEM OVERVIEW</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Knowledge Copilot")

    st.caption(
        "Evidence-based IT Helpdesk assistant."
    )

    st.divider()

    st.markdown(
        '<div class="green-label">TECHNOLOGY STACK</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        - **Knowledge base:** FAISS
        - **Embeddings:** MiniLM
        - **Retrieval:** MMR
        - **LLM:** Google Gemini
        - **Interface:** Streamlit
        - **Logging:** JSON
        """
    )

    st.divider()

    st.markdown(
        '<div class="green-label">HOW IT WORKS</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Your question is matched against the technical "
        "knowledge base. Gemini generates an answer using "
        "the retrieved evidence."
    )

    st.divider()

    st.caption(
        "Always verify critical technical changes "
        "against the cited documentation."
    )


# ============================================================
# 5. MAIN HEADER / BANNER
# ============================================================

st.markdown(
    '<div class="green-label">AI POWERED IT SUPPORT</div>',
    unsafe_allow_html=True,
)

st.title("Enterprise Knowledge Copilot")

st.markdown(
    '<div class="red-accent"></div>',
    unsafe_allow_html=True,
)

st.markdown(
    "Your technical documentation, accessible through "
    "an evidence-grounded AI assistant."
)

st.divider()


# ============================================================
# 6. QUESTION INPUT
# ============================================================

st.markdown(
    '<div class="green-label">KNOWLEDGE INTERFACE</div>',
    unsafe_allow_html=True,
)

st.subheader("What can I help you solve?")

with st.form("question_form"):

    question = st.text_input(
        "Your question",
        placeholder=(
            "e.g. How can I troubleshoot an SSH connection "
            "timeout in an Amazon EC2 instance?"
        ),
    )

    submitted = st.form_submit_button(
        "⚡  ASK COPILOT",
        type="primary",
        use_container_width=True,
    )


# ============================================================
# 7. PROCESS QUESTION
# ============================================================

if submitted and not question.strip():

    st.warning(
        "Please enter a question before submitting."
    )


if submitted and question.strip():

    # Clear the previous answer.
    st.session_state.pop("rag_result", None)

    try:

        start_time = time.perf_counter()

        with st.spinner("Searching the knowledge base..."):

            # Load the existing FAISS index.
            vector_store = get_vector_store()

            # Preserve the existing retrieval configuration.
            retrieved_documents = retrieve_documents(
                question=question,
                vector_store=vector_store,
                k=4,
                search_type="mmr",
                fetch_k=12,
                lambda_mult=0.7,
            )

        if not retrieved_documents:

            st.warning(
                "No relevant technical documents were found."
            )

        else:

            with st.spinner(
                "Generating an evidence-based answer..."
            ):

                # Generate answer using Gemini.
                result = generate_answer(
                    question=question,
                    retrieved_documents=retrieved_documents,
                )

            answer = result["answer"]

            latency = time.perf_counter() - start_time

            # Save interaction to JSON log.
            log_interaction(
                question=question,
                answer=answer,
                retrieved_contexts=retrieved_documents,
                latency_seconds=latency,
                log_path=INTERACTION_LOG_PATH,
            )

            # Save result in session state.
            st.session_state["rag_result"] = {
                "question": question,
                "answer": answer,
                "sources": result["sources"],
                "documents": retrieved_documents,
                "latency": latency,
            }

    except FileNotFoundError:

        st.error(
            "The FAISS knowledge base could not be found. "
            "Please build the vector index before using the application."
        )

    except ValueError as error:

        st.error(
            f"Configuration or input error: {error}"
        )

    except Exception:

        st.error(
            "Something went wrong while processing your question. "
            "Please check the Streamlit terminal for technical details."
        )


# ============================================================
# 8. DISPLAY ANSWER
# ============================================================

if "rag_result" in st.session_state:

    result = st.session_state["rag_result"]

    st.divider()

    # Display original question.
    st.markdown(
        '<div class="green-label">YOUR QUERY</div>',
        unsafe_allow_html=True,
    )

    st.write(result["question"])

    # Display generated answer.
    st.markdown(
        '<div class="green-label">AI GENERATED RESPONSE</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):

        st.markdown(result["answer"])

    # Response metrics.
    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "RESPONSE TIME",
            f"{result['latency']:.2f} seconds",
        )

    with col2:

        st.metric(
            "SOURCES RETRIEVED",
            len(result["documents"]),
        )

    st.divider()


    # ========================================================
    # 9. RETRIEVED SOURCE DOCUMENTATION
    # ========================================================

    st.markdown(
        '<div class="green-label">SOURCE DOCUMENTATION</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Retrieved evidence")

    st.caption(
        "The following document excerpts were provided "
        "to Gemini when generating the answer."
    )

    for index, document in enumerate(
        result["documents"],
        start=1,
    ):

        metadata = document.metadata

        source = metadata.get(
            "source",
            "Unknown source",
        )

        page_number = metadata.get(
            "page_number",
            "Unknown",
        )

        with st.expander(
            f"[{index}] {Path(str(source)).name} — Page {page_number}"
        ):

            st.markdown(
                f"**Source:** `{source}`"
            )

            st.markdown(
                f"**Page:** {page_number}"
            )

            st.markdown(
                "**Retrieved excerpt:**"
            )

            st.text(document.page_content)

    st.divider()

    st.caption(
        "✓ Interaction saved to the project JSON log."
    )


# ============================================================
# 10. FOOTER
# ============================================================

footer_left, footer_center, footer_right = st.columns([1, 2, 1])

with footer_center:

    st.markdown(
        '<div class="green-label" style="text-align:center;">'
        'ENTERPRISE KNOWLEDGE COPILOT'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="red-accent" style="margin:10px auto;"></div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Evidence-based IT Helpdesk Assistant"
    )

    st.caption(
        "Powered by RAG · FAISS · Gemini"
    )
