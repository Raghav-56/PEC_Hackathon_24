import os
import sys
from pypdf import PdfReader
import nltk
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from pydantic import BaseModel, constr
import uvicorn
import google.generativeai as genai
import csv
from bs4 import BeautifulSoup
import io
import asyncio
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

# ... (keep existing setup code)

# Constants
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
ALLOWED_EXTENSIONS = {'.pdf', '.html', '.csv', '.xlsx'}
BATCH_SIZE = 1000  # Number of sentences to process at once

def validate_file(file: UploadFile):
    """Validate the uploaded file"""
    file_size = file.file.seek(0, 2)
    file.file.seek(0)  # Reset file pointer
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File too large")
    
    file_extension = os.path.splitext(file.filename)[1].lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file type")

def ingest_pdf(file_path):
    """Extract text from PDF with progress indicator and batch processing"""
    reader = PdfReader(file_path)
    text = ""
    total_pages = len(reader.pages)
    print(f"Processing {total_pages} pages...")
    
    for i in range(0, total_pages, BATCH_SIZE):
        batch = reader.pages[i:i+BATCH_SIZE]
        with ThreadPoolExecutor() as executor:
            batch_text = list(executor.map(lambda page: page.extract_text(), batch))
        text += "\n".join(batch_text)
        progress_bar(min(i+BATCH_SIZE, total_pages), total_pages)
    
    print("\nPDF ingestion complete.")
    return text

def ingest_html(content):
    """Extract text from HTML content"""
    try:
        soup = BeautifulSoup(content, 'html.parser')
        return soup.get_text(separator='\n', strip=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing HTML: {str(e)}")

def ingest_csv(content):
    """Extract text from CSV content"""
    try:
        df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        return df.to_string(index=False)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing CSV: {str(e)}")

def ingest_excel(content):
    """Extract text from Excel content"""
    try:
        df = pd.read_excel(io.BytesIO(content))
        return df.to_string(index=False)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing Excel: {str(e)}")

async def process_file(file: UploadFile):
    """Process uploaded file based on its type"""
    validate_file(file)
    content = await file.read()
    file_extension = os.path.splitext(file.filename)[1].lower()

    try:
        if file_extension == '.pdf':
            temp_path = f"temp_{file.filename}"
            with open(temp_path, "wb") as temp_file:
                temp_file.write(content)
            text = await asyncio.to_thread(ingest_pdf, temp_path)
            os.remove(temp_path)
        elif file_extension == '.html':
            text = await asyncio.to_thread(ingest_html, content)
        elif file_extension == '.csv':
            text = await asyncio.to_thread(ingest_csv, content)
        elif file_extension == '.xlsx':
            text = await asyncio.to_thread(ingest_excel, content)
        else:
            raise HTTPException(status_code=400, detail="Unsupported file type")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")

    return text

async def process_text(text):
    """Process text into sentences asynchronously"""
    print("Tokenizing sentences...")
    sentences = await asyncio.to_thread(nltk.sent_tokenize, text)
    print(f"Processed {len(sentences)} sentences.")
    return sentences

async def store_in_chromadb(sentences, document_name):
    """Store sentences in ChromaDB with progress indicator and batch processing"""
    print(f"Storing {len(sentences)} sentences in ChromaDB...")
    for i in range(0, len(sentences), BATCH_SIZE):
        batch = sentences[i:i+BATCH_SIZE]
        await asyncio.to_thread(
            collection.add,
            documents=batch,
            metadatas=[{"source": document_name} for _ in batch],
            ids=[f"{document_name}_{j}" for j in range(i, i+len(batch))]
        )
        progress_bar(min(i+BATCH_SIZE, len(sentences)), len(sentences))
    print("\nStorage in ChromaDB complete.")

class QueryModel(BaseModel):
    text: constr(min_length=1, max_length=1000)

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        print(f"Receiving file: {file.filename}")
        text = await process_file(file)
        
        print("File processed. Beginning further processing...")
        sentences = await process_text(text)
        await store_in_chromadb(sentences, file.filename)
        
        print("Generating questions...")
        questions = await asyncio.to_thread(generate_questions, text[:4000])  # Limit text for question generation
        
        print(f"Processing complete.")
        return {"filename": file.filename, "message": "File processed and stored successfully", "suggested_questions": questions}
    except HTTPException as he:
        raise he
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/query")
async def query_documents(query: QueryModel):
    try:
        print(f"Received query: {query.text}")
        results = await asyncio.to_thread(
            collection.query,
            query_texts=[query.text],
            n_results=5
        )
        
        formatted_results = [
            {"text": doc, "metadata": meta}
            for doc, meta in zip(results['documents'][0], results['metadatas'][0])
        ]
        
        context = "\n".join([result['text'] for result in formatted_results])
        ai_prompt = f"Based on the following context, answer the question: '{query.text}'\n\nContext:\n{context}"
        ai_response = await asyncio.to_thread(ai_model.generate_content, ai_prompt)
        
        print(f"Query complete. Returning results and AI-generated response.")
        return {"results": formatted_results, "ai_response": ai_response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

# ... (keep the rest of the existing code)

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cli":
        asyncio.run(cli_interface())
    else:
        print("Starting FastAPI server...")
        uvicorn.run(app, host="0.0.0.0", port=8000)
