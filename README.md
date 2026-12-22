# 🩺 MedBrief RAG — Governed Clinical Context & Discharge Simplifier

A **HealthTech Retrieval-Augmented Generation (RAG)** web application built with **FastAPI + HTML/CSS/JS** that helps patients and caregivers understand **discharge summaries (PDF), lab/vitals logs (CSV), and medical guideline URLs** with strict source grounding, clinical safety guardrails, and multilingual care plans—deployed on **Vercel**.

🌐 **Live Demo:** https://ai-study-companion-dun.vercel.app/
💻 **GitHub Repository:** https://github.com/Sandeep1-prog/ai-study-companion

## ✨ Features

- 📄 **Multi-Source Clinical Ingestion:** PDF discharge summaries/lab reports (`pypdf`), CSV lab/vitals logs, and trusted medical guideline URLs (`beautifulsoup4`)
- 📋 **1-Click Sample Discharge Summary:** Built-in sample clinical report for instant testing
- 💊 **Structured Patient Care Plan:** Extracts plain-language summary, medications & timing, red-flag warning symptoms, follow-up schedule, and questions for your doctor
- 🌐 **Multilingual Patient Output:** English, Hindi, Marathi, Telugu, and Tamil
- 🛡️ **Clinical Safety Guardrails:** Blocks unsafe requests (diagnosing new conditions or changing/stopping prescribed dosages) and enforces strict document grounding
- 🔍 **Lightweight BM25 Retrieval:** Zero heavy ML binaries; fits within Vercel's serverless function limits
- 📚 **Page & Row Citations + RAG Analytics**

## 🏗️ Architecture

```text
Discharge PDF / Labs CSV / Medical URL / Sample Report
        ↓
Clinical Extraction & Validation
        ↓
Overlapping Text Chunking
        ↓
BM25 Clinical Keyword Retrieval
        ↓
Safety Guardrail (Blocks Dosage / Diagnosis Requests)
        ↓
Context-Grounded Prompt + Language Selection
        ↓
Groq LLM
        ↓
Patient-Friendly Answer / Care Plan + Citations + Analytics
```

## 🧰 Tech Stack

**FastAPI · Python · HTML/CSS/JS · Groq · PyPDF · BeautifulSoup4 · Vercel**

## 🚀 Run Locally

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure the Groq API key

Windows PowerShell:

```powershell
$env:GROQ_API_KEY="your_key_here"
```

macOS/Linux:

```bash
export GROQ_API_KEY="your_key_here"
```

Optional model override:

```bash
export GROQ_MODEL="openai/gpt-oss-120b"
```

### 3. Start the web app

```bash
uvicorn api.index:app --reload
```

Open `http://localhost:8000` in your browser.

## ▲ Deploy on Vercel

1. Push this project to a GitHub repository.
2. Go to [Vercel](https://vercel.com), click **Add New → Project**, and import your repository.
3. In **Environment Variables**, add:
   - `GROQ_API_KEY` = `your_actual_groq_api_key`
   - `GROQ_MODEL` = `openai/gpt-oss-120b` *(optional)*
4. Click **Deploy**. Vercel serves `public/` statically and routes `/api/*` to `api/index.py`.

## 📁 Project Structure

```text
ai-study-companion/
├── api/
│   └── index.py          # FastAPI backend (Vercel Serverless Function)
├── public/
│   ├── index.html        # HealthTech Web UI
│   ├── styles.css        # Styling
│   └── app.js            # Frontend logic
├── vercel.json           # Vercel routing config
├── requirements.txt      # Lightweight Python dependencies
├── .gitignore
├── README.md
└── LICENSE
```

## 👨‍💻 Developer

- **Nenavath Sandeep** — [Sandeep1-prog](https://github.com/Sandeep1-prog)
