import os
import streamlit as st
from dotenv import load_dotenv
from google import genai

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# ==========================================
# Load Environment Variables
# ==========================================
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    st.error("❌ GEMINI_API_KEY not found in .env file")
    st.stop()

# ==========================================
# Gemini Client
# ==========================================
client = genai.Client(api_key=api_key)

# ==========================================
# Project Paths
# ==========================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_DB_PATH = os.path.join(BASE_DIR, "vectorstore_db")

# ==========================================
# Streamlit Page
# ==========================================
st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Enterprise Knowledge Assistant")
st.write("Ask questions from your uploaded PDF documents.")

# ==========================================
# Load Embedding Model
# ==========================================
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

embedding_model = load_embeddings()

# ==========================================
# Load Chroma Database
# ==========================================
@st.cache_resource
def load_vectordb():
    return Chroma(
        persist_directory=VECTOR_DB_PATH,
        embedding_function=embedding_model
    )

db = load_vectordb()

# ==========================================
# User Input
# ==========================================
question = st.text_input(
    "Ask your question",
    placeholder="Example: What is the leave policy?"
)

# ==========================================
# Answer Question
# ==========================================
if question:

    with st.spinner("Searching documents..."):

        results = db.similarity_search(
            question,
            k=3
        )

    if len(results) == 0:

        st.warning("No relevant information found.")

    else:

        context = "\n\n".join(
            [doc.page_content for doc in results]
        )

        prompt = f"""
You are an Enterprise Knowledge Assistant.

Answer ONLY using the context provided below.

If the answer is not available in the context, reply exactly:

"I couldn't find that information in the uploaded documents."

Context:
{context}

Question:
{question}
"""

        try:

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt
            )

            st.subheader("Answer")

            st.write(response.text)

            with st.expander("Retrieved Context"):

                st.write(context)

        except Exception as e:

            st.error(f"Gemini Error:\n\n{e}")