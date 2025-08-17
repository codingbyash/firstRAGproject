# src/build_index.py
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain.docstore.document import Document

# Sample docs
docs = [
    Document(page_content="Docker is a platform for developing, shipping, and running applications inside containers."),
    Document(page_content="Kubernetes is an open-source system for automating deployment, scaling, and management of containerized applications."),
]

splitter = CharacterTextSplitter(chunk_size=200, chunk_overlap=0)
docs = splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Save into a folder called "faiss_index"
vectorstore = FAISS.from_documents(docs, embeddings)
vectorstore.save_local("faiss_index")

print("✅ Saved FAISS index inside ./faiss_index")
