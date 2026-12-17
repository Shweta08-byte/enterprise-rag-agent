# Setup & Deployment Notes

A record of how this project was set up locally, what was changed, how deployment was attempted, and what to do next. Written 2026-12-18.

## 1. Starting point

The repo contained only a Google Colab notebook (`enterprise_rag_agent.ipynb`). The app code lived inside notebook cells written out with `%writefile`, and it depended on Colab-only features (`google.colab.userdata`, ngrok/localtunnel).

## 2. What was done

### Local setup (works)
| Step | Result |
|---|---|
| Extracted `rag_engine.py` and `app.py` from notebook cells 3 and 4 | Runnable Python files |
| Created `requirements.txt` | All dependencies pinned by name |
| Created `.venv` with Python 3.11 and installed requirements | About 1.5 GB of models downloaded on first run |
| Added `.env.example` and a git-ignored `.env` holding `GROQ_API_KEY` | Key stays out of git |
| Started Streamlit on port 8501 | App verified at http://localhost:8501 |
| Added `sample_docs/acme_handbook.pdf` | Text-based test PDF with known answers |
| Rewrote `README.md` | Badges, architecture, quick start, test table, troubleshooting |

### Code change: LLM model
The notebook used `llama-3.3-70b-versatile`. Groq returned `404 model_not_found` for this account. The models available to the key were listed through the Groq `/models` endpoint, and `rag_engine.py` now uses **`openai/gpt-oss-120b`**. A direct test call succeeded.

### Deployment files
- `Dockerfile`: Python 3.11 slim image, non-root user, models baked in at build time, serves Streamlit on port 7860.
- `.dockerignore`: excludes `.venv`, `.env`, `.git`, sample docs and the notebook.

## 3. Hugging Face Spaces attempt

1. Created the Space `ekanshbhushan2k22/enterprise-rag-agent` (it was created with the **Static** SDK).
2. Cloned it, replaced the placeholder files with the app and the Dockerfile, and set `sdk: docker` and `app_port: 7860` in the Space's README header.
3. Pushed successfully. The commit author was set to a no-reply address so no personal email was published.
4. Result: the Space is **PAUSED** and never builds. Error: `Quota exceeded for flavor cpu-basic (requested=1): current=0, limit=0`. Opening the Space shows `403: You've reached your cpu-basic quota limit`.

**Cause:** the Hugging Face account has a free CPU quota of zero. The account has no other Spaces, so there is nothing to pause. This is an account restriction, not a code problem. The code and Docker setup are in place.

**Ways to clear it:** upgrade to PRO (about $9/month), add a payment method, confirm the email address, or contact support (website@huggingface.co) quoting the error above.

## 4. Free-hosting investigation

The app as written needs about 3 GB of RAM (PyTorch, `bge-small-en-v1.5`, and the 1.1 GB `bge-reranker-base`). Free tiers such as Render and Railway offer around 512 MB, so they cannot run it.

A **lite version** was built and tested to see if it could fit:

| | Original | Lite |
|---|---|---|
| Embeddings | `bge-small-en-v1.5` via PyTorch | same model via `fastembed` (ONNX) |
| Reranker | `bge-reranker-base` (about 1.1 GB) | `Xenova/ms-marco-MiniLM-L-6-v2` (about 80 MB) |
| Abstain threshold | -2.5 | -8.0 (different score scale) |
| Peak memory | about 3 GB | about 480 MB, before Streamlit overhead |

Retrieval on the sample handbook still worked: relevant questions scored between -5 and +7, and unrelated questions scored around -11.

**Conclusion:** 480 MB plus Streamlit is too tight for a 512 MB host, so it would likely crash on the first PDF. The lite version was **not adopted**. The change is saved as `docs/lite-version.patch` (apply with `git apply docs/lite-version.patch`, then `pip install fastembed`).

## 5. Options for going live

| Option | Cost | Notes |
|---|---|---|
| Hugging Face Spaces (after quota fix) | Free or about $9/month | Code is already pushed; just restart the Space |
| Google Cloud Run + lite patch | Near $0 within the free allowance | Needs a Google Cloud account with a card |
| Hosted embeddings API + Render free | Free | Needs a code change and a second API key |
| Small VPS or paid Render/Railway | About $5-25/month | Works with the current Dockerfile as is |
| No hosting | Free | Record a demo video and share the GitHub repo |

## 6. Security follow-ups

Secrets were pasted into the chat during setup. Treat them as exposed and **rotate them**:
- Groq API key: https://console.groq.com/keys
- Hugging Face access token: https://huggingface.co/settings/tokens (revoke it)

The `GROQ_API_KEY` is also stored as a secret on the Hugging Face Space. Replace it with the new key after rotating.

## 7. Platform notes

- Python **3.11 or 3.12** is required. On Python 3.15 (tested on Windows), `faiss-cpu` has no build and installation fails.
- Windows commands differ from Mac and Linux: use `py -3.11 -m venv .venv` and `.venv\Scripts\activate`.
- A local clone of the Space exists at `~/Desktop/hf-space`. It is only a working copy, so it can be deleted.
