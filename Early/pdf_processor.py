from pypdf import PdfReader
import os
from sentence_transformers import SentenceTransformer

import nltk


reader = PdfReader("The Rust Programming Language.pdf")
number_of_pages = len(reader.pages)

for i in range(0, 3):
    page = reader.pages[i]

text = page.extract_text()

# print(text)

nltk.download("punkt")

sentences = nltk.sent_tokenize(text)

model = SentenceTransformer("all-MiniLM-L6-v2")

embeddings = model.encode(sentences)
print(embeddings.shape)

similarities = model.similarity(embeddings, embeddings)
print(similarities)
