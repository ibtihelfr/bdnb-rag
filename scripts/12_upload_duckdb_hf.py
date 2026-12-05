"""Step 12 - Put the DuckDB file online (Hugging Face dataset), for the online demo.

The online interface (Streamlit Community Cloud) downloads it when it starts: see ui/cloud.py.
Hugging Face datasets are free; this one is public (the BDNB is open data).

Before: a Hugging Face account and a "write" token:  hf auth login
Usage:  python scripts/12_upload_duckdb_hf.py
"""

from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

from bdnb_rag import config

DATA_NAME = "bdnb-essonne-data"

README = """---
language: fr
pretty_name: BDNB Essonne (91) - base DuckDB
---
Données du projet [BDNB-RAG](https://github.com/{user}/bdnb-rag) : bâtiments du département
de l'Essonne (91), issus de la Base de Données Nationale des Bâtiments ([bdnb.io](https://bdnb.io),
CSTB), en open data : voir leur licence sur bdnb.io.

- `bdnb.duckdb` : table `batiment` nettoyée (une ligne par bâtiment) et table `documents` (fiches texte)
"""


def main():
    api = HfApi()
    try:
        user = api.whoami()["name"]
    except Exception:
        raise SystemExit("Pas connecté à Hugging Face : lance d'abord  hf auth login")
    repo = f"{user}/{DATA_NAME}"
    api.create_repo(repo, repo_type="dataset", exist_ok=True)

    operations = [
        CommitOperationAdd("README.md", README.format(user=user).encode()),
        CommitOperationAdd("bdnb.duckdb", str(config.DB_PATH)),
    ]
    # Leftover of a first attempt (Qdrant snapshot): the index now lives on Qdrant Cloud
    if api.file_exists(repo, "bdnb.snapshot", repo_type="dataset"):
        operations.append(CommitOperationDelete("bdnb.snapshot"))

    print(f"Envoi de {config.DB_PATH.name} ({config.DB_PATH.stat().st_size / 1e6:.0f} Mo)...")
    api.create_commit(repo, repo_type="dataset", operations=operations,
                      commit_message="Base DuckDB BDNB Essonne")
    print(f"OK : https://huggingface.co/datasets/{repo}")
    if user != config.DATA_REPO.split("/")[0]:
        print(f"Pense à mettre DATA_REPO = \"{repo}\" dans les Secrets de l'appli Streamlit.")


if __name__ == "__main__":
    main()
