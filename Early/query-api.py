from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import uvicorn

app = FastAPI()

# Initialize SentenceTransformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize ChromaDB client
client = chromadb.Client(Settings(
    chroma_db_impl="duckdb+parquet",
    persist_directory="./chroma_db"
))
collection = client.get_collection("pdf_embeddings")

class Query(BaseModel):
    text: str

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    # This is a placeholder. You'll need to implement PDF processing here.
    return {"filename": file.filename, "message": "File uploaded successfully"}

@app.post("/query")
async def query_documents(query: Query):
    # Generate embedding for the query
    query_embedding = model.encode(query.text).tolist()
    
    # Perform similarity search
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=5
    )
    
    # Format and return results
    formatted_results = [
        {"text": doc, "metadata": meta}
        for doc, meta in zip(results['documents'][0], results['metadatas'][0])
    ]
    
    return {"results": formatted_results}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
