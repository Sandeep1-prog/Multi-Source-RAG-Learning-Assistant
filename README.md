# 🎓 Multi-Source RAG Student Learning Assistant

An interactive **Retrieval-Augmented Generation (RAG)** web application for asking grounded questions over **PDF documents, CSV datasets, and website content**.

## 🌐 Deployment

This version is prepared for **Streamlit Community Cloud** deployment.

**Live Demo:** https://multi-source-rag-learning-assistant.streamlit.app/

> Add `GROQ_API_KEY` as a Streamlit Secret. **Never commit an API key to GitHub.**

## ✨ Features

- 📄 PDF knowledge-base ingestion
- 📊 CSV row-level retrieval
- 🌐 Website content ingestion
- ✂️ Recursive text chunking with overlap
- 🧠 HuggingFace `all-MiniLM-L6-v2` embeddings
- 🗄️ ChromaDB vector search
- 🤖 Groq-powered GPT-OSS 120B answer generation
- 📚 Source/page/row references
- 📈 Knowledge-base and retrieval analytics
- 🖥️ Streamlit web interface
- 🔐 Server-side API-key configuration through Streamlit Secrets

## 🏗️ Architecture

```text
PDF / CSV / Website
        ↓
Document Loading & Validation
        ↓
Text Chunking
        ↓
HuggingFace Embeddings
        ↓
ChromaDB Vector Store
        ↓
Top-K Semantic Retrieval
        ↓
Context-Grounded Prompt
        ↓
Groq LLM
        ↓
Answer + Sources + Analytics
```

## 🧰 Tech Stack

**Python · LangChain · ChromaDB · HuggingFace Embeddings · Groq · Streamlit · Pandas · PyPDF**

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

### 3. Start the app

```bash
streamlit run app.py
```

## ☁️ Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Open **Streamlit Community Cloud** and connect your GitHub account.
3. Select the repository and branch.
4. Set the main file to `app.py`.
5. Deploy the application.
6. Open **App settings → Secrets**.
7. Add your secret in TOML format:

```toml
GROQ_API_KEY = "your_actual_groq_api_key"
GROQ_MODEL = "openai/gpt-oss-120b"
```

8. Save the secrets and reboot/redeploy the app if requested.

The API key stays server-side and is **not stored in GitHub**.

## 🔐 Security

- API credentials are read from environment variables or Streamlit Secrets.
- No API key is stored in source code.
- `.env`, `.streamlit/secrets.toml`, and common local secret files are excluded by `.gitignore`.
- Never paste a real API key into `README.md`, notebooks, screenshots, or committed source files.

## 📁 Project Structure

```text
Multi-Source-RAG-Student-Learning-Assistant/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
└── .streamlit/
    └── config.toml
```

## 👨‍💻 Contributors

- **Nenavath Sandeep** — [Sandeep1-prog](https://github.com/Sandeep1-prog)

### Core Keywords

**RAG · LangChain · LLM · Vector Database · ChromaDB · Semantic Search · HuggingFace · Groq · Streamlit · Generative AI · Python**
