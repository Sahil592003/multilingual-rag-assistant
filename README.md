# Enterprise Multilingual RAG Chatbot

A production-ready Retrieval-Augmented Generation (RAG) chatbot built using FastAPI, Ollama, LangChain, FAISS, BM25 Hybrid Search, and multilingual voice support.

---

## Features

- Hybrid Search (FAISS + BM25 + RRF)
- Document Question Answering
- Multi-document Upload
- Voice Input
- Voice Output
- Session-based Chat
- Multilingual Support
- FastAPI REST APIs
- Hybrid Retrieval
- Local LLM using Ollama
- Production Ready

---

## Supported Documents

- PDF
- DOCX
- Excel
- CSV
- TXT

---

## Supported Languages

- English
- Hindi
- Marathi
- Gujarati
- Arabic

---

## Tech Stack

- Python
- FastAPI
- Ollama
- LangChain
- FAISS
- BM25
- Sentence Transformers
- PyMuPDF
- python-docx
- Pandas
- NumPy
- SpeechRecognition
- gTTS

---

## API Endpoints

### Upload Documents

POST

```
/upload
```

---

### Ask Question

POST

```
/ask
```

---

### Voice Question

POST

```
/ask-voice-base64
```

---

### Health Check

GET

```
/healthz
```

---

### Ready Check

GET

```
/readyz
```

---

## Installation

Clone repository

```bash
git clone https://github.com/yourusername/enterprise-rag-chatbot.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run Ollama

```bash
ollama serve
```

Pull Model

```bash
ollama pull qwen2.5:14b
```

Start API

```bash
python main.py
```

---

## Example Workflow

1. Upload PDF/DOCX/Excel/TXT files
2. Vector database is created
3. Ask questions
4. Hybrid retrieval finds relevant chunks
5. Ollama generates answer
6. Optional voice response

---

## Project Highlights

- Production Ready Architecture
- Hybrid Retrieval Pipeline
- Multilingual AI Assistant
- Voice Interaction
- Session Management
- Fast Document Search
- Local LLM Deployment
- Scalable FastAPI Backend

---

## Author

**Sahil Ghadge**

AI/ML Engineer

Python • FastAPI • LangChain • Computer Vision • Generative AI