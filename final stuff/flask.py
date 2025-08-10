from flask import Flask, request, jsonify
from pypdf import PdfReader
import nltk
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.utils import embedding_functions
import numpy as np
import io

app = Flask(__name__)

# Initialize NLTK, SentenceTransformer, and ChromaDB
nltk.download("punkt", quiet=True)
model = SentenceTransformer("all-MiniLM-L6-v2")
chroma_client = chromadb.PersistentClient(path="./chroma_db")
sentence_transformer_ef = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = chroma_client.get_or_create_collection(name="document_embeddings", embedding_function=sentence_transformer_ef)

def process_pdf(pdf_file):
    reader = PdfReader(pdf_file)
    all_text = ""
    for page in reader.pages:
        all_text += page.extract_text()
    return all_text

def add_to_database(text):
    sentences = nltk.sent_tokenize(text)
    embeddings = model.encode(sentences)
    ids = [f"id{i}" for i in range(len(sentences))]
    collection.add(embeddings=embeddings.tolist(), documents=sentences, ids=ids)
    return len(sentences)

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    if file and file.filename.endswith('.pdf'):
        pdf_content = io.BytesIO(file.read())
        text = process_pdf(pdf_content)
        num_sentences = add_to_database(text)
        return jsonify({"message": f"Successfully processed {num_sentences} sentences"}), 200
    else:
        return jsonify({"error": "Invalid file type. Please upload a PDF."}), 400

@app.route('/query', methods=['POST'])
def query_database():
    data = request.json
    if not data or 'query' not in data:
        return jsonify({"error": "No query provided"}), 400
    query_text = data['query']
    n_results = data.get('n_results', 3)
    results = collection.query(query_texts=[query_text], n_results=n_results)
    return jsonify({
        "query": query_text,
        "results": [
            {"sentence": doc, "distance": dist}
            for doc, dist in zip(results["documents"][0], results["distances"][0])
        ]
    }), 200

if __name__ == '__main__':
    app.run(debug=True)
