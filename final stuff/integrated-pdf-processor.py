import os
from pypdf import PdfReader
import nltk
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
import uvicorn

# Download NLTK data
nltk.download("punkt", quiet=True)

app = FastAPI()

# Initialize SentenceTransformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

# Use SentenceTransformer for embeddings
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")

# Get or create collection
collection = client.get_or_create_collection(
    name="pdf_embeddings",
    embedding_function=sentence_transformer_ef
)

def ingest_pdf(file_path):
    """Extract text from PDF"""
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text

def process_text(text):
    """Process text into sentences"""
    sentences = nltk.sent_tokenize(text)
    return sentences

def store_in_chromadb(sentences, document_name):
    """Store sentences in ChromaDB"""
    collection.add(
        documents=sentences,
        metadatas=[{"source": document_name} for _ in sentences],
        ids=[f"{document_name}_{i}" for i in range(len(sentences))]
    )

class Query(BaseModel):
    text: str

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        file_path = f"temp_{file.filename}"
        with open(file_path, "wb") as f:
            f.write(contents)
        
        text = ingest_pdf(file_path)
        sentences = process_text(text)
        store_in_chromadb(sentences, file.filename)
        
        os.remove(file_path)  # Clean up temporary file
        return {"filename": file.filename, "message": "File processed and stored successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_documents(query: Query):
    results = collection.query(
        query_texts=[query.text],
        n_results=5
    )
    
    formatted_results = [
        {"text": doc, "metadata": meta}
        for doc, meta in zip(results['documents'][0], results['metadatas'][0])
    ]
    
    return {"results": formatted_results}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
