import os
import shutil

from dotenv import load_dotenv
import google.generativeai as genai

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from utils.extract import extract_text
from utils.embed import store_document, collection
from memory import chat_history
from research import planner_agent, writer_agent

# --------------------------------------------------
# Load environment variables
# --------------------------------------------------

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise RuntimeError("GEMINI_API_KEY is not set. Check your .env file.")

genai.configure(api_key=api_key)

# NOTE: double-check this model name is valid for your API account/version.
# Common valid names include "gemini-1.5-flash" or "gemini-1.5-pro".
# "gemini-3.5-flash" is not a standard published model name as of writing.
model = genai.GenerativeModel("models/gemini-3.5-flash")

# --------------------------------------------------
# Create application
# --------------------------------------------------

app = FastAPI()

# --------------------------------------------------
# CORS - required so the React frontend (different port)
# can actually call this API from the browser
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --------------------------------------------------
# Upload directory (absolute path, created if missing)
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "..", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# --------------------------------------------------
# Home route
# --------------------------------------------------

@app.get("/")
def home():
    return {"message": "Welcome to ProcFlow AI"}

# --------------------------------------------------
# Upload route
# --------------------------------------------------

@app.post("/upload")
def upload_file(file: UploadFile = File(...)):

    path = os.path.join(UPLOAD_DIR, file.filename)

    try:
        with open(path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        text = extract_text(path)

        if not text or not text.strip():
            raise HTTPException(
                status_code=400,
                detail="No text could be extracted from this file."
            )

        store_document(
            doc_id=file.filename,
            text=text,
            metadata={"filename": file.filename}
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")

    return {
        "filename": file.filename,
        "message": "Upload successful",
        "characters_extracted": len(text)
    }

# --------------------------------------------------
# Ask route
# --------------------------------------------------

@app.post("/ask")
def ask(question: str):

    if not question or not question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        results = collection.query(
            query_texts=[question],
            n_results=4
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")

    documents = results["documents"][0] if results.get("documents") else []

    if len(documents) == 0:
        return {
            "question": question,
            "answer": "No information found."
        }

    context = "\n\n".join(documents)
    history = "\n".join(chat_history[-5:])

    prompt = f"""
Previous conversation:

{history}

Context:

{context}

Question:

{question}

Answer the question only from the context.
"""

    try:
        response = model.generate_content(prompt)
        answer = response.text
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Gemini generation failed: {str(e)}")

    chat_history.append(f"User: {question}")
    chat_history.append(f"Assistant: {answer}")

    return {
        "question": question,
        "answer": answer
    }
