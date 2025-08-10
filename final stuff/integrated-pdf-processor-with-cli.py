import os
import sys
import time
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

def progress_bar(progress, total):
    percent = 100 * (progress / float(total))
    bar = '█' * int(percent) + '-' * (100 - int(percent))
    print(f"\r|{bar}| {percent:.2f}%", end="\r")

def ingest_pdf(file_path):
    """Extract text from PDF with progress indicator"""
    reader = PdfReader(file_path)
    text = ""
    total_pages = len(reader.pages)
    print(f"Processing {total_pages} pages...")
    for i, page in enumerate(reader.pages):
        text += page.extract_text() + "\n"
        progress_bar(i + 1, total_pages)
    print("\nPDF ingestion complete.")
    return text

def process_text(text):
    """Process text into sentences with progress indicator"""
    print("Tokenizing sentences...")
    sentences = nltk.sent_tokenize(text)
    print(f"Processed {len(sentences)} sentences.")
    return sentences

def store_in_chromadb(sentences, document_name):
    """Store sentences in ChromaDB with progress indicator"""
    print(f"Storing {len(sentences)} sentences in ChromaDB...")
    for i in range(0, len(sentences), 100):  # Process in batches of 100
        batch = sentences[i:i+100]
        collection.add(
            documents=batch,
            metadatas=[{"source": document_name} for _ in batch],
            ids=[f"{document_name}_{j}" for j in range(i, i+len(batch))]
        )
        progress_bar(min(i+100, len(sentences)), len(sentences))
    print("\nStorage in ChromaDB complete.")

class Query(BaseModel):
    text: str

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        print(f"Receiving file: {file.filename}")
        contents = await file.read()
        file_path = f"temp_{file.filename}"
        with open(file_path, "wb") as f:
            f.write(contents)
        
        print("File saved. Beginning processing...")
        text = ingest_pdf(file_path)
        sentences = process_text(text)
        store_in_chromadb(sentences, file.filename)
        
        os.remove(file_path)  # Clean up temporary file
        print(f"Processing complete. Temporary file removed.")
        return {"filename": file.filename, "message": "File processed and stored successfully"}
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query")
async def query_documents(query: Query):
    print(f"Received query: {query.text}")
    results = collection.query(
        query_texts=[query.text],
        n_results=5
    )
    
    formatted_results = [
        {"text": doc, "metadata": meta}
        for doc, meta in zip(results['documents'][0], results['metadatas'][0])
    ]
    
    print(f"Query complete. Returning {len(formatted_results)} results.")
    return {"results": formatted_results}

def cli_interface():
    while True:
        print("\n1. Upload and process a PDF file")
        print("2. Query the database")
        print("3. Exit")
        choice = input("Enter your choice (1-3): ")

        if choice == '1':
            file_path = input("Enter the path to the PDF file: ")
            if os.path.exists(file_path):
                text = ingest_pdf(file_path)
                sentences = process_text(text)
                store_in_chromadb(sentences, os.path.basename(file_path))
                print("File processed and stored successfully.")
            else:
                print("File not found. Please check the path and try again.")

        elif choice == '2':
            query_text = input("Enter your query: ")
            results = collection.query(
                query_texts=[query_text],
                n_results=5
            )
            print("\nQuery results:")
            for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0]), 1):
                print(f"{i}. {doc[:100]}... (Source: {meta['source']})")

        elif choice == '3':
            print("Exiting the program.")
            break
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cli":
        cli_interface()
    else:
        print("Starting FastAPI server...")
        uvicorn.run(app, host="0.0.0.0", port=8000)
