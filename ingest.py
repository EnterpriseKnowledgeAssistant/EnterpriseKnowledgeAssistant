import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

# -----------------------------
# Project Paths
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DOCUMENT_PATH = os.path.join(BASE_DIR, "..", "document")
VECTOR_DB_PATH = os.path.join(BASE_DIR, "vectorstore_db")

print("Document Folder :", DOCUMENT_PATH)
print("Vector DB Folder:", VECTOR_DB_PATH)

documents = []

# -----------------------------
# Check Document Folder
# -----------------------------
if not os.path.exists(DOCUMENT_PATH):
    print(f"ERROR: Folder not found -> {DOCUMENT_PATH}")
    exit()

# -----------------------------
# Load PDFs
# -----------------------------
for file in os.listdir(DOCUMENT_PATH):

    if file.lower().endswith(".pdf"):

        pdf_path = os.path.join(DOCUMENT_PATH, file)

        print(f"Loading PDF: {file}")

        loader = PyPDFLoader(pdf_path)

        documents.extend(loader.load())

print(f"\nTotal Pages Loaded: {len(documents)}")

if len(documents) == 0:
    print("No PDF files found!")
    exit()

# -----------------------------
# Split Documents
# -----------------------------
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)

chunks = text_splitter.split_documents(documents)

print(f"Total Chunks Created: {len(chunks)}")

# -----------------------------
# Embedding Model
# -----------------------------
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# -----------------------------
# Delete Old Database
# -----------------------------
if os.path.exists(VECTOR_DB_PATH):

    import shutil

    shutil.rmtree(VECTOR_DB_PATH)

# -----------------------------
# Create Chroma Database
# -----------------------------
vectordb = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory=VECTOR_DB_PATH
)

print("\nVector Database Created Successfully!")

print("Database Location:", VECTOR_DB_PATH)