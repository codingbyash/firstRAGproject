# src/app.py
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

app = FastAPI()

# Load embeddings + FAISS index from folder
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 2

@app.post("/query")
async def query_index(request: QueryRequest):
    docs = db.similarity_search(request.query, k=request.top_k)
    return {"results": [doc.page_content for doc in docs]}
