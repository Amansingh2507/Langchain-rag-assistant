# Deploying a Python RAG App via GitHub and Streamlit Community Cloud

## Step 1: Prepare the Project Locally
A clean Streamlit repository needs:
- `app.py`: Main Streamlit user interface entry point.
- `rag_engine.py`: Modular retrieval and answering logic.
- `requirements.txt`: Exact Python dependencies needed by Streamlit Cloud to build the environment.
- `.gitignore`: Excludes `.venv/`, `__pycache__/`, `.env`, and `.streamlit/secrets.toml` so secrets are never pushed to GitHub.

## Step 2: Push Code to GitHub
Run these commands inside your project directory:
1. `git init`
2. `git add .`
3. `git commit -m "Initial RAG Streamlit app"`
4. `git branch -M main`
5. `git remote add origin https://github.com/<username>/<repo-name>.git`
6. `git push -u origin main`

## Step 3: Deploy on Streamlit Community Cloud
1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click **Create app** (or **New app**).
3. Choose your GitHub repository, set branch to `main`, and set **Main file path** to `app.py`.
4. Open **Advanced settings** to configure Python version and paste API keys into **Secrets** (for example `OPENAI_API_KEY` or `GEMINI_API_KEY`) in TOML format.
5. Click **Deploy!** — Streamlit Cloud installs `requirements.txt` and gives you a live public URL. Every future `git push` to `main` automatically updates the live app.
