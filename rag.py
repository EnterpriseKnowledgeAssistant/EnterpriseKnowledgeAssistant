from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings

VECTOR_DB_PATH = "vectorstore_db"

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = Chroma(
    persist_directory=VECTOR_DB_PATH,
    embedding_function=embedding_model
)

while True:
    question = input("\nAsk a question: ")

    if question.lower() == "exit":
        break

    results = db.similarity_search(question, k=1)

    print("\nAnswer:\n")
    print(results[0].page_content)