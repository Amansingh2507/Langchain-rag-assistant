# Simple RAG Assistant (Streamlit + GitHub Deployment Ready)

A lightweight, easy-to-understand **Retrieval-Augmented Generation (RAG)** web application built with **Python** and **Streamlit**.

It works **out of the box with zero API keys** (using TF-IDF cosine-similarity retrieval + grounded extractive answers) and optionally supports **Google Gemini** or **OpenAI** for full generative responses.

---

## Project Structure

```text
rag-streamlit-app/
├── app.py                              # Streamlit chat UI & sidebar controls
├── rag_engine.py                       # Text extraction, chunking, TF-IDF index & LLM calls
├── requirements.txt                    # Python dependencies for local & Streamlit Cloud
├── .gitignore                          # Excludes venv, cache, and secrets.toml
├── .streamlit/
│   └── secrets.toml.example            # Example secrets template for API keys
├── sample_docs/
│   ├── rag_overview.md                 # Built-in sample doc on RAG concepts
│   └── deployment_guide.md             # Built-in sample doc on GitHub + Streamlit deployment
├── tests/
│   └── test_rag_engine.py              # Unit tests for chunking & retrieval
└── presentation/
    └── RAG_Project_GitHub_Streamlit_Guide.pptx
```

---

## 1. Run Locally

```bash
cd rag-streamlit-app
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

---

## 2. Push to GitHub

Initialize this folder as its own Git repository and push to GitHub:

```bash
cd rag-streamlit-app
git init
git add .
git commit -m "Initial simple RAG Streamlit app"
git branch -M main
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO_NAME>.git
git push -u origin main
```

> Make sure `.streamlit/secrets.toml` and `.env` are **not** committed (`.gitignore` already ignores them).

---

## 3. Deploy on Streamlit Community Cloud

1. Open [share.streamlit.io](https://share.streamlit.io) and sign in with **GitHub**.
2. Click **Create app** (or **New app**).
3. Select:
   - **Repository**: `<YOUR_USERNAME>/<YOUR_REPO_NAME>`
   - **Branch**: `main`
   - **Main file path**: `app.py`
4. *(Optional)* Click **Advanced settings** → **Secrets** and add any API keys in TOML format:
   ```toml
   GEMINI_API_KEY = "your-key"
   OPENAI_API_KEY = "your-key"
   ```
5. Click **Deploy!**. Within 1–2 minutes your live public URL is ready, and every future `git push` to `main` automatically redeploys the app.
