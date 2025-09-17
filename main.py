from fastapi import FastAPI, UploadFile, File
import fitz  # PyMuPDF
from transformers import pipeline

app = FastAPI()

# Load a smaller summarization model (lighter for Render free tier)
summarizer = pipeline("summarization", model="sshleifer/distilbart-cnn-12-6")

@app.get("/")
def read_root():
    return {"message": "Hello, FastAPI is working!"}

@app.post("/summarize/")
async def summarize_document(file: UploadFile = File(...)):
    # Step 1: Read PDF text
    doc = fitz.open(stream=await file.read(), filetype="pdf")
    text = ""
    for page in doc:
        text += page.get_text()

    # Step 2: Split text into chunks (distilbart still has ~1024 token limit)
    max_chunk_size = 1000
    chunks = [text[i:i+max_chunk_size] for i in range(0, len(text), max_chunk_size)]

    # Step 3: Summarize each chunk and combine
    summary = ""
    for chunk in chunks:
        chunk_summary = summarizer(
            chunk,
            max_length=150,
            min_length=40,   # slightly reduced min length for smaller model
            do_sample=False
        )
        summary += chunk_summary[0]['summary_text'] + " "

    return {"summary": summary.strip()}
