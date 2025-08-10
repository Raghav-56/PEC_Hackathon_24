import os
import sys
from pypdf import PdfReader
import nltk
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel, constr
import uvicorn
import google.generativeai as genai
from bs4 import BeautifulSoup
import io
import asyncio
from concurrent.futures import ThreadPoolExecutor
import pandas as pd

# Set up Gemini AI
os.environ["G_API_KEY"] = "YOUR_API_KEY_HERE"  # Replace with your actual API key
genai.configure(api_key=os.environ["G_API_KEY"])
ai_model = genai.GenerativeModel("gemini-1.5-pro")  # Using a more capable model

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
    name="document_embeddings",
    embedding_function=sentence_transformer_ef
)

# Constants
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50 MB
ALLOWED_EXTENSIONS = {'.pdf', '.html', '.csv', '.xlsx'}
BATCH_SIZE = 1000  # Number of sentences to process at once

def progress_bar(progress, total):
    percent = 100 * (progress / float(total))
    bar = '█' * int(percent) + '-' * (100 - int(percent))
    print(f"\r|{bar}| {percent:.2f}%", end="\r")

def validate_file(file: UploadFile):
    """Validate the uploaded file"""
    file.file.seek(0, 2)
    file_size = file.file.tell()
    file.file.seek(0)  # Reset file pointer
    if file_size > MAX_FILE_SIZE:
        raise HTTPException(status_code=400, detail="File too large")
    
    file_extension = os.path.splitext(file.filename)[1].lower()
    if file_extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported file type")

def ingest_pdf(file_path):
    """Extract text from PDF with progress indicator, page tracking, and batch processing"""
    reader = PdfReader(file_path)
    text = ""
    total_pages = len(reader.pages)
    print(f"Processing {total_pages} pages...")
    
    for i in range(0, total_pages, BATCH_SIZE):
        batch = reader.pages[i:i+BATCH_SIZE]
        with ThreadPoolExecutor() as executor:
            batch_text = list(executor.map(lambda page: page.extract_text(), batch))
        for j, page_text in enumerate(batch_text):
            text += f"[PAGE {i+j+1}]\n{page_text}\n"
        progress_bar(min(i+BATCH_SIZE, total_pages), total_pages)
    
    print("\nPDF ingestion complete.")
    return text

def ingest_html(content):
    """Extract text from HTML content"""
    try:
        soup = BeautifulSoup(content, 'html.parser')
        return "[PAGE 1]\n" + soup.get_text(separator='\n', strip=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing HTML: {str(e)}")

def ingest_csv(content):
    """Extract text from CSV content"""
    try:
        df = pd.read_csv(io.StringIO(content.decode('utf-8')))
        return "[PAGE 1]\n" + df.to_string(index=False)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error processing CSV: {str(e)}")

def ingest_excel(content):
    """Extract text from Excel content"""
    try:
        df = pd.read_excel(io.BytesIO(content))
        return "[PAGE 1]\n" + df.to_string(index=False)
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

def process_text(text):
    """Process text into sentences with citation tracking"""
    print("Tokenizing sentences...")
    raw_sentences = nltk.sent_tokenize(text)
    sentences = []
    current_page = 1
    for sentence in raw_sentences:
        if sentence.startswith('[PAGE '):
            current_page = int(sentence[6:-1])
        else:
            sentences.append((sentence, current_page))
    print(f"Processed {len(sentences)} sentences.")
    return sentences

async def store_in_chromadb(sentences, document_name):
    """Store sentences in ChromaDB with progress indicator, batch processing, and enhanced metadata"""
    print(f"Storing {len(sentences)} sentences in ChromaDB...")
    for i in range(0, len(sentences), BATCH_SIZE):
        batch = sentences[i:i+BATCH_SIZE]
        await asyncio.to_thread(
            collection.add,
            documents=[s[0] for s in batch],
            metadatas=[{"source": document_name, "page": s[1]} for s in batch],
            ids=[f"{document_name}_p{s[1]}_{j}" for j, s in enumerate(batch, start=i)]
        )
        progress_bar(min(i+BATCH_SIZE, len(sentences)), len(sentences))
    print("\nStorage in ChromaDB complete.")

def generate_questions(text):
    """Generate questions based on the text using Gemini AI"""
    prompt = f"Based on the following text, generate 3 insightful questions:\n\n{text[:4000]}"  # Limit text to 4000 chars
    response = ai_model.generate_content(prompt)
    return response.text.split('\n')

class Query(BaseModel):
    text: constr(min_length=1, max_length=1000)

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        print(f"Receiving file: {file.filename}")
        text = await process_file(file)
        
        print("File processed. Beginning further processing...")
        sentences = process_text(text)
        await store_in_chromadb(sentences, file.filename)
        
        print("Generating questions...")
        questions = generate_questions(text)
        
        print(f"Processing complete.")
        return {"filename": file.filename, "message": "File processed and stored successfully", "suggested_questions": questions}
    except HTTPException as he:
        raise he
    except Exception as e:
        print(f"Error occurred: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@app.post("/query")
async def query_documents(query: Query):
    try:
        print(f"Received query: {query.text}")
        results = await asyncio.to_thread(
            collection.query,
            query_texts=[query.text],
            n_results=5
        )
        
        formatted_results = [
            {
                "text": doc,
                "metadata": meta,
                "citation": f"{meta['source']}, Page {meta['page']}"
            }
            for doc, meta in zip(results['documents'][0], results['metadatas'][0])
        ]
        
        context = "\n".join([f"{result['text']} (Source: {result['citation']})" for result in formatted_results])
        ai_prompt = f"Based on the following context, answer the question: '{query.text}'\n\nContext:\n{context}\n\nPlease include relevant citations in your response."
        ai_response = ai_model.generate_content(ai_prompt)
        
        print(f"Query complete. Returning results and AI-generated response with citations.")
        return {"results": formatted_results, "ai_response": ai_response.text}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")

def cli_interface():
    while True:
        print("\n1. Upload and process a file")
        print("2. Query the database")
        print("3. Exit")
        choice = input("Enter your choice (1-3): ")

        if choice == '1':
            file_path = input("Enter the path to the file: ")
            if os.path.exists(file_path):
                with open(file_path, "rb") as file:
                    file_name = os.path.basename(file_path)
                    file_object = UploadFile(filename=file_name, file=file)
                    result = asyncio.run(upload_file(file_object))
                    print(result)
            else:
                print("File not found. Please check the path and try again.")

        elif choice == '2':
            query_text = input("Enter your query: ")
            result = asyncio.run(query_documents(Query(text=query_text)))
            print("\nQuery results:")
            for i, doc in enumerate(result['results'], 1):
                print(f"{i}. {doc['text'][:100]}... (Source: {doc['citation']})")
            print("\nAI-generated response with citations:")
            print(result['ai_response'])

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
