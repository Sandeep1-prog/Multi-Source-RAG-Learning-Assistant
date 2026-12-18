# 🎓 Multi-Source RAG Student Learning Assistant

An interactive **Retrieval-Augmented Generation (RAG)** web application built with **FastAPI + HTML/CSS/JS** for asking grounded questions over **PDF documents, CSV datasets, and website content**—deployed on **Vercel**.

🌐 **Live Demo:** https://ai-study-companion-dun.vercel.app/
💻 **GitHub Repository:** https://github.com/Sandeep1-prog/ai-study-companion

## ✨ Features

- 📄 PDF knowledge-base ingestion (`pypdf`)
- 📊 CSV row-level retrieval
- 🌐 Website content ingestion (`beautifulsoup4`)
- ✂️ Overlapping text chunking
- 🔍 Lightweight BM25 keyword + term-relevance retrieval (no heavy ML binaries; fits Vercel's serverless size limit)
- 🤖 Groq-powered LLM answer generation
- 📚 Source / page / row references
- 📈 Knowledge-base and retrieval analytics

## 🏗️ Architecture

```text
PDF / CSV / Website
        ↓
Document Extraction & Validation
        ↓
Overlapping Text Chunking
        ↓
BM25 Keyword + Term-Relevance Retrieval
        ↓
Context-Grounded Prompt
        ↓
Groq LLM
        ↓
Answer + Sources + Analytics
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
4. Click **Deploy**. Vercel will serve `public/` statically and route `/api/*` to `api/index.py`.

## 📁 Project Structure

```text
ai-study-companion/
├── api/
│   └── index.py          # FastAPI backend (Vercel Serverless Function)
├── public/
│   ├── index.html        # Web UI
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
