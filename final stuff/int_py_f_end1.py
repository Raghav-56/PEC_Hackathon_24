fast API:import os
from pypdf import PdfReader
import nltk
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
import uvicorn

# Initialize the AI and database
nltk.download('punkt', quiet=True)

app = FastAPI()

# SentenceTransformer model for embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')

# Initialize ChromaDB
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="pdf_embeddings",
    embedding_function=embedding_functions.SentenceTransformerEmbeddingFunction(model_name='all-MiniLM-L6-v2')
)

# API model setup
class QueryRequest(BaseModel):
    query: str

# Helper to extract text from PDF
def ingest_pdf(file_path: str):
    reader = PdfReader(file_path)
    text = ''
    for page in reader.pages:
        text += page.extract_text()
    return text

# Upload PDF and process
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if file.content_type != 'application/pdf':
        raise HTTPException(status_code=400, detail="File must be a PDF")

    try:
        file_path = f"./uploads/{file.filename}"
        with open(file_path, "wb") as f:
            f.write(await file.read())

        text = ingest_pdf(file_path)

        # Split into sentences
        sentences = nltk.sent_tokenize(text)

        # Generate embeddings
        embeddings = model.encode(sentences)

        # Add embeddings to ChromaDB
        for sentence, embedding in zip(sentences, embeddings):
            collection.add(
                documents=[sentence],
                embeddings=[embedding]
            )

        return {"status": "success", "message": "PDF uploaded and processed successfully"}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")

# Handle querying
@app.post("/query")
async def query_pdf(data: QueryRequest):
    try:
        query_embedding = model.encode([data.query])
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=5
        )
        return {"results": results}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An error occurred: {str(e)}")


if _name_ == "_main_":
    uvicorn.run(app, host="0.0.0.0", port=5000)
