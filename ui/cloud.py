"""Online demo on Streamlit Community Cloud: the platform runs ONLY `streamlit run ui/app.py`.

So, when CLOUD_DEMO=1, the interface prepares the rest by itself, once per server start:
    1. downloads the DuckDB file (~600 MB) from the Hugging Face dataset
    2. starts the API (step 10) in a background thread, on 127.0.0.1:8000 as on the PC
Qdrant runs on Qdrant Cloud (QDRANT_URL + QDRANT_API_KEY) and the LLM is Gemini (LLM_API_KEY):
all set in the app's "Secrets", which Streamlit also exposes as environment variables.
"""

import threading
import time

import httpx
import streamlit as st
import uvicorn

from bdnb_rag import config


@st.cache_resource(show_spinner=False)    # once for the whole server, not at every click
def start_backend():
    with st.spinner("Premier démarrage du serveur : téléchargement des données "
                    "et chargement des modèles (1 à 3 minutes)..."):
        if not config.DB_PATH.exists():
            from huggingface_hub import hf_hub_download
            hf_hub_download(config.DATA_REPO, config.DB_PATH.name, repo_type="dataset",
                            local_dir=config.DB_PATH.parent)

        server = uvicorn.Server(uvicorn.Config("bdnb_rag.api:app", host="127.0.0.1", port=8000,
                                               log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()
        for _ in range(300):                      # ready = embedding models loaded
            if server.started:
                return True
            time.sleep(1)
    st.error("L'API n'a pas démarré : regarde les journaux (Manage app → logs).")
    st.stop()
