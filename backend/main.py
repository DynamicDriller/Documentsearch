# main.py
import os
import shutil
from fastapi import FastAPI, UploadFile, File,Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
#from Rag_system import process_document, highlight_pdf, generate_answer
from ragas_eval import evaluate_rag
#from generate_custom import process_corpus,build_index,retrieve,generate_answer,highlight_pdf

from Rag_system import (
    process_document as rag_process_document,
    highlight_pdf as rag_highlight_pdf,
    generate_answer as rag_generate_answer,
    retrieve as rag_retrieve
)

from generate_custom import (
    process_corpus as custom_process_corpus,
    build_index as custom_build_index,
    retrieve as custom_retrieve,
    generate_answer as custom_generate_answer,
    highlight_pdf as custom_highlight_pdf
)

from fastapi.responses import StreamingResponse
import json
import asyncio
from pydantic import BaseModel
from typing import Optional, List
from dotenv import load_dotenv
import os



class ChatRequest(BaseModel):
    message: str
    model_id: Optional[str] = None
    session_id: Optional[str] = None
    images: Optional[List] = None

UPLOAD_DIR = "uploads"
HIGHLIGHT_DIR = "highlighted"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(HIGHLIGHT_DIR, exist_ok=True)

app = FastAPI(title="Document RAG API")

@app.get("/models")
async def get_models():
    return [
        {
            "id": "tinyllama",
            "name": "TinyLlama",
            "description": "Local model"
        },
        {
            "id": "trained",
            "name": "Trained",
            "description": "Custom model"
        }
    ]


def get_pipeline(model_id: str):
    model_id = (model_id or "").lower()

    if "tinyllama" in model_id:
        return rag_retrieve, rag_generate_answer, rag_highlight_pdf

    elif "trained" in model_id or "embed" in model_id:
        return custom_retrieve, custom_generate_answer, custom_highlight_pdf

    # 🔥 fallback (NO CRASH)
    print(f"⚠️ Unknown model_id: {model_id}, defaulting to custom model")
    return custom_retrieve, custom_generate_answer, custom_highlight_pdf

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve uploaded and highlighted files
app.mount("/uploads", StaticFiles(directory=UPLOAD_DIR), name="uploads")
app.mount("/highlighted", StaticFiles(directory=HIGHLIGHT_DIR), name="highlighted")

# Track current uploaded file
CURRENT_FILE = None

@app.get("/")
def root():
    return {"status": "Server running!"}


@app.post("/chat")
async def chat(chat_request: ChatRequest):
    query = chat_request.message
    #results = retrieve(query, k=3)
    model_id = chat_request.model_id
    print("🚀 MODEL:", model_id)
    retrieve_fn, generate_fn, highlight_fn = get_pipeline(model_id)

    results = retrieve_fn(query, k=3)

    async def stream():
        yield f"data: {json.dumps({'type': 'content', 'content': '⏳ Thinking...'})}\n\n"
        #answer,chunks = generate_answer(query)

        loop = asyncio.get_event_loop()
        answer, chunks = await loop.run_in_executor(None, lambda: generate_fn(query))
        scores = await loop.run_in_executor(None, lambda: evaluate_rag(query, answer, [chunks]))

        #scores = evaluate_rag(query, answer, [chunks])
        ragas_scores = {
            "faithfulness": scores.get("faithfulness"),
            "answer_relevancy": scores.get("relevancy"),
            "context_precision": scores.get("precision"),
        }
        print("🔥 RAGAS:", ragas_scores)

        for word in answer.split():
            yield f"data: {json.dumps({'type': 'content', 'content': word + ' '})}\n\n"
            # yield f"data: {json.dumps({'content': word + ' '})}\n\n"
            await asyncio.sleep(0.02)

        #page_number = results[0]["page"] if isinstance(results[0], dict) else 0
        if CURRENT_FILE and CURRENT_FILE.lower().endswith(".pdf"):

            highlighted_file = highlight_fn(CURRENT_FILE, results)

            # highlighted_file = highlight_pdf(
            #   CURRENT_FILE,
            #  results
            # )

            file_url = f"http://localhost:8000/highlighted/{os.path.basename(highlighted_file)}"

            # return {
            #   "answer": answer,
            #  "highlighted_pdf": file_url,
            # "page": page_number  # 🔥 IMPORTANT
            # }

            yield f"data: {json.dumps({'type': 'pdf', 'url': file_url})}\n\n"
        else:
            print("Not a PDF file, skipping highlight_pdf()")
        yield f"data: {json.dumps({'type': 'ragas', 'data': ragas_scores})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")

#model_id = ChatRequest.model_id or "tinyllama"

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    global CURRENT_FILE
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    CURRENT_FILE = file_path

    print("📦 Building BOTH pipelines...")

    # ✅ Build TinyLlama pipeline
    rag_process_document(file_path)

    # ✅ Build Custom embedding pipeline
    custom_build_index(file_path)

    #process_document(file_path)
    #process_corpus(file_path)
    # ✅ FIX: build full pipeline
    #build_index(file_path)

    file_url = f"http://localhost:8000/uploads/{file.filename}"

    return {"message": "Document uploaded successfully", "file_url": file_url,"models_ready": ["tinyllama", "trained"]}





