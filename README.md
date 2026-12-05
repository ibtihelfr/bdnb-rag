# BDNB-RAG : assistant IA sur les bâtiments de l'Essonne

Un assistant qui répond en français à des questions sur les **370 030 bâtiments du département de l'Essonne (91)**, à partir de la [Base de Données Nationale des Bâtiments (BDNB)](https://bdnb.io), en open data.

Le projet tourne **entièrement en local**, sans GPU ni service payant : base de données, recherche vectorielle et modèle de langage sont tous sur la machine.

> « Combien de passoires thermiques à Massy ? »
> → *Il y a 150 passoires thermiques à Massy. Cette statistique est calculée sur 1 054 bâtiments pour lesquels l'information est connue, parmi les 3 826 bâtiments de la commune.*

## Fonctionnalités

- **Questions en français** : adresses, étiquettes DPE, chauffage, risques naturels, patrimoine, prix de vente...
- **Recherche hybride** : par le sens (embeddings) et par les mots exacts (BM25), avec filtres (commune, DPE, années, monuments, rayon autour d'un point).
- **Statistiques exactes** : comptages, moyennes, parts et répartitions calculés en SQL. Le LLM n'écrit jamais de SQL.
- **Réponses sourcées** : chaque réponse cite ses fiches [1], [2]... et indique sur combien de bâtiments un chiffre est calculé.
- **API REST** avec streaming, et **interface web** avec chat, carte et graphiques.

## Architecture

```
BDNB (dump PostgreSQL)
   │  01-03  téléchargement, extraction, inspection
   ▼
DuckDB  ── 04 couche brute ── 05 table `batiment` propre (~65 colonnes, coordonnées GPS)
   │  06  une fiche texte par bâtiment + un résumé + des métadonnées
   ▼
Qdrant  ── 07 vecteurs denses (sens) + BM25 (mots exacts)
   │  08  recherche hybride (fusion RRF) + filtres
   ▼
Assistant (09)
   question ─► règles Python : filtres (commune, DPE, années...)
            ─► LLM : intention + mesure (formulaire JSON imposé)
            ─► Python : recherche hybride OU statistique SQL (liste blanche)
            ─► LLM : réponse courte qui cite ses sources
   ▼
API FastAPI (10)  ─►  Interface Streamlit (11)
```

## Stack technique

| Rôle | Outil |
|---|---|
| Base de données | [DuckDB](https://duckdb.org) |
| Embeddings | [fastembed](https://github.com/qdrant/fastembed) : `minishlab/potion-multilingual-128M` (dense) et `Qdrant/bm25` (français) |
| Base vectorielle | [Qdrant](https://qdrant.tech) (exécutable Windows natif) |
| LLM local | [Ollama](https://ollama.com) + `qwen3:4b-instruct` |
| Validation | Pydantic (sorties JSON structurées du LLM, entrées de l'API) |
| API | FastAPI + Uvicorn (streaming NDJSON) |
| Interface | Streamlit + pydeck (carte) + Altair (graphiques) |

## Structure du projet

```
bdnb_rag/            le package Python
  config.py          tous les réglages (surchargés par un fichier .env)
  embeddings.py      modèles d'embedding (dense + BM25)
  retriever.py       recherche hybride dans Qdrant + lecture dans DuckDB
  extraction.py      extraction des filtres par règles
  stats.py           statistiques SQL (liste blanche, paramètres liés)
  llm.py             client Ollama (JSON imposé, streaming)
  assistant.py       pipeline complet : planifier → exécuter → rédiger
  api.py             API FastAPI
ui/                  interface Streamlit
scripts/             étapes 01 à 11 + scripts de démarrage
```

## Installation (Windows, PowerShell)

Prérequis : Python 3.11 ou plus récent, environ 20 Go d'espace disque, 16 Go de RAM recommandés.

```powershell
git clone <url-du-depot>
cd <dossier-du-depot>
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

Deux applications à installer à part :

1. **Qdrant** : télécharge la version Windows (`qdrant-x86_64-pc-windows-msvc.zip`) depuis les [releases Qdrant](https://github.com/qdrant/qdrant/releases), puis place `qdrant.exe` dans `tools\qdrant\`.
2. **Ollama** : installe-le depuis [ollama.com](https://ollama.com), puis télécharge le modèle :
   ```powershell
   ollama pull qwen3:4b-instruct
   ```

## Construire les données (une seule fois)

Les données (environ 18 Go) ne sont pas dans le dépôt : les scripts les reconstruisent.

```powershell
python scripts\01_download_bdnb.py      # téléchargement BDNB
python scripts\02_extract_bdnb.py       # extraction
python scripts\03_inspect_bdnb.py       # inspection (facultatif)
python scripts\04_load_duckdb.py        # couche brute DuckDB        (~15 s)
python scripts\05_clean_duckdb.py       # table batiment propre       (~15 s)
python scripts\06_build_documents.py    # fiches texte                (~20 s)

powershell -ExecutionPolicy Bypass -File scripts\start_qdrant.ps1   # dans un autre terminal
python scripts\07_index_qdrant.py       # embeddings + index Qdrant   (~5 min)
```

## Lancer l'application

Lance d'abord Ollama, puis :

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start_all.ps1
```

Ce script ouvre Qdrant, l'API et l'interface, chacun dans sa propre fenêtre, puis le navigateur :

- **Interface** : http://127.0.0.1:8501
- **API (documentation interactive)** : http://127.0.0.1:8000/docs
- **Assistant en ligne de commande** : `python scripts\09_chat.py --debug`

## Démo en ligne (gratuite)

La démo en ligne n'utilise que des offres gratuites, sans carte bancaire :

| Morceau | Hébergement |
|---|---|
| Interface + API + DuckDB | [Streamlit Community Cloud](https://streamlit.io/cloud) : `ui/app.py` démarre l'API dans un thread ([ui/cloud.py](ui/cloud.py)) |
| Index vectoriel | [Qdrant Cloud](https://cloud.qdrant.io), cluster gratuit (1 Go de RAM : vecteurs sur disque + copie compressée int8 en RAM) |
| Fichier DuckDB | dataset Hugging Face, téléchargé au démarrage |
| LLM | Gemini via son API compatible OpenAI (`LLM_PROVIDER=openai`) |

Mise en place :

```powershell
python scripts
_upload_duckdb_hf.py      # DuckDB -> dataset Hugging Face (après hf auth login)
python scripts_copy_to_qdrant_cloud.py  # index Qdrant local -> Qdrant Cloud
```

Puis, sur Streamlit Community Cloud : nouvelle appli depuis ce dépôt, fichier `ui/app.py`, et dans
**Secrets** :

```toml
CLOUD_DEMO = "1"
LLM_PROVIDER = "openai"
LLM_API_KEY = "..."
QDRANT_URL = "https://xxxx.cloud.qdrant.io:6333"
QDRANT_API_KEY = "..."
```

Un cluster Qdrant gratuit est suspendu après une semaine sans utilisation : la tâche GitHub
[keep-qdrant-awake.yml](.github/workflows/keep-qdrant-awake.yml) l'interroge tous les 3 jours.

## Tests

```powershell
python scripts\08_test_retriever.py     # recherche hybride        (10 tests)
python scripts\10_test_api.py           # API, avec le LLM         (17 tests)
python scripts\11_test_ui.py            # interface, sans navigateur (13 tests)
```

Ajoute `--rapide` aux scripts 10 et 11 pour sauter les tests qui utilisent le LLM.

## Performances mesurées (CPU i5 4 cœurs, sans GPU)

| Opération | Durée |
|---|---|
| Recherche hybride, statistique SQL | 3 à 100 ms |
| Réponse de l'assistant | 10 à 70 s (premier mot affiché après 3 à 9 s en streaming) |
| Indexation complète (370 000 documents) | ~5 min |

## Limites connues

- Le DPE n'est connu que pour environ 17 % des bâtiments : les statistiques l'indiquent à chaque fois.
- Un petit modèle local (4 milliards de paramètres) peut encore faire des erreurs de lecture : les chiffres exacts et les sources restent affichés dans l'interface pour vérification.
- Pas encore de glossaire des sigles (ITE, ITI...) dans la documentation indexée.
- Le fond de carte est chargé depuis Carto, ce qui demande une connexion Internet.

## Données

Données issues de la **BDNB** (CSTB), publiées en open data. Consulte les conditions de réutilisation sur [bdnb.io](https://bdnb.io).
