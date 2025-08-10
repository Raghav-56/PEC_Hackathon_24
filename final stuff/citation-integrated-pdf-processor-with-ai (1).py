import os
import sys
from pypdf import PdfReader
import nltk
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
from fastapi import FastAPI, File, UploadFile, HTTPException
from pydantic import BaseModel
import uvicorn
import google.generativeai as genai

# ... (keep the existing imports and setup)

def ingest_pdf(file_path):
    """Extract text from PDF with progress indicator and page tracking"""
    reader = PdfReader(file_path)
    text = ""
    total_pages = len(reader.pages)
    print(f"Processing {total_pages} pages...")
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text()
        text += f"[PAGE {i+1}]\n{page_text}\n"
        progress_bar(i + 1, total_pages)
    print("\nPDF ingestion complete.")
    return text

def process_text(text):
    """Process text into sentences with progress indicator and citation tracking"""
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

def store_in_chromadb(sentences, document_name):
    """Store sentences in ChromaDB with progress indicator and enhanced metadata"""
    print(f"Storing {len(sentences)} sentences in ChromaDB...")
    for i in range(0, len(sentences), 100):  # Process in batches of 100
        batch = sentences[i:i+100]
        collection.add(
            documents=[s[0] for s in batch],
            metadatas=[{"source": document_name, "page": s[1]} for s in batch],
            ids=[f"{document_name}_p{s[1]}_{j}" for j, s in enumerate(batch, start=i)]
        )
        progress_bar(min(i+100, len(sentences)), len(sentences))
    print("\nStorage in ChromaDB complete.")

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    try:
        # ... (keep the existing upload logic)
        text = ingest_pdf(file_path)
        sentences = process_text(text)
        store_in_chromadb(sentences, file.filename)
        # ... (keep the rest of the upload function)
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
        {
            "text": doc,
            "metadata": meta,
            "citation": f"{meta['source']}, Page {meta['page']}"
        }
        for doc, meta in zip(results['documents'][0], results['metadatas'][0])
    ]
    
    # Use Gemini AI to generate a more context-aware response with citations
    context = "\n".join([f"{result['text']} (Source: {result['citation']})" for result in formatted_results])
    ai_prompt = f"Based on the following context, answer the question: '{query.text}'\n\nContext:\n{context}\n\nPlease include relevant citations in your response."
    ai_response = ai_model.generate_content(ai_prompt)
    
    print(f"Query complete. Returning results and AI-generated response with citations.")
    return {"results": formatted_results, "ai_response": ai_response.text}

def cli_interface():
    while True:
        # ... (keep the existing CLI menu)
        if choice == '1':
            # ... (keep the existing file processing logic)
            text = ingest_pdf(file_path)
            sentences = process_text(text)
            store_in_chromadb(sentences, os.path.basename(file_path))
            # ... (keep the rest of the choice 1 logic)
        elif choice == '2':
            query_text = input("Enter your query: ")
            results = collection.query(
                query_texts=[query_text],
                n_results=5
            )
            print("\nQuery results:")
            for i, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0]), 1):
                print(f"{i}. {doc[:100]}... (Source: {meta['source']}, Page {meta['page']})")
            
            context = "\n".join([f"{doc} (Source: {meta['source']}, Page {meta['page']})" for doc, meta in zip(results['documents'][0], results['metadatas'][0])])
            ai_prompt = f"Based on the following context, answer the question: '{query_text}'\n\nContext:\n{context}\n\nPlease include relevant citations in your response."
            ai_response = ai_model.generate_content(ai_prompt)
            print("\nAI-generated response with citations:")
            print(ai_response.text)
        # ... (keep the rest of the CLI interface)

# ... (keep the main execution logic)
