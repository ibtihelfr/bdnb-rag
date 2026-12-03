"""Step 10 - REST API (FastAPI) around the assistant, the retriever and the statistics.

Start:  powershell -ExecutionPolicy Bypass -File scripts\\start_api.ps1
Docs:   http://127.0.0.1:8000/docs   (interactive page: try every endpoint from the browser)

    GET  /health               is everything up? (DuckDB, Qdrant, Ollama)
    GET  /meta                 lists for the UI: communes, usages, DPE classes, measures, groupings
    POST /ask                  question -> complete answer (JSON). Waits for the LLM: 20-70 s
    POST /ask/stream           same pipeline, streamed as NDJSON events (plan, context, tokens, done)
    POST /search               hybrid building search with filters        (no LLM, ~20 ms)
    GET  /documentation?q=...  search the BDNB documentation              (no LLM)
    GET  /buildings/{id}       every known detail of one building         (no LLM)
    POST /stats                whitelisted statistics                     (no LLM)

Design notes
  - The heavy objects (DuckDB connection, Qdrant client, embedding models) are created ONCE at
    startup ("lifespan"), not at every request.
  - Endpoints are plain `def`, not `async def`: FastAPI runs them in a thread pool, so a 30 s
    LLM answer doesn't freeze the other requests (a /search still answers in milliseconds).
  - Every input is validated by a Pydantic model (types, lengths, allowed values): a bad request
    gets a clear 422 error and never reaches the database.
  - The server listens on 127.0.0.1 only: reachable from this PC, not from the network.
"""

from contextlib import asynccontextmanager
import json
from typing import Literal

from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
import grpc
from pydantic import BaseModel, Field

from bdnb_rag import config
from bdnb_rag.assistant import Assistant
from bdnb_rag.embeddings import embed_query_dense, embed_query_sparse
from bdnb_rag.llm import LLMError
from bdnb_rag.retriever import DPE_CLASSES, USAGES
from bdnb_rag.stats import (GROUP_LABELS, GROUPINGS, MEASURE_LABELS, MEASURES,
                            compute_stats, format_stats)

QDRANT_DOWN = ("Qdrant ne répond pas. Lance-le avec : "
               "powershell -ExecutionPolicy Bypass -File scripts\\start_qdrant.ps1")


# ---------------------------------------------------------------------------
# 1. Request models: what each endpoint accepts (validated automatically)
# ---------------------------------------------------------------------------

class Filters(BaseModel):
    commune: str | None = Field(None, max_length=80, examples=["Massy"])
    code_postal: str | None = Field(None, pattern=r"^91\d{3}$", examples=["91300"])
    usage_principal: Literal[tuple(USAGES)] | None = None
    dpe_classes: list[Literal[tuple(DPE_CLASSES)]] | None = Field(None, examples=[["F", "G"]])
    annee_min: int | None = Field(None, ge=1000, le=2100)
    annee_max: int | None = Field(None, ge=1000, le=2100)
    monument_historique: bool | None = None


class Near(BaseModel):
    latitude: float = Field(ge=48.0, le=49.0, examples=[48.7305])     # the Essonne is around 48.3-48.8
    longitude: float = Field(ge=1.5, le=3.0, examples=[2.2711])
    rayon_m: float = Field(500, gt=0, le=20_000)


class SearchRequest(Filters):
    query: str = Field("", max_length=300, examples=["maison en meulière chauffée au fioul"])
    near: Near | None = None
    limit: int = Field(5, ge=1, le=20)


class AskRequest(BaseModel):
    question: str = Field(min_length=2, max_length=500,
                          examples=["Combien de passoires thermiques à Massy ?"])


class StatsRequest(BaseModel):
    mesure: Literal[tuple(MEASURES)] = "nombre_batiments"
    regrouper_par: Literal[tuple(GROUPINGS)] | None = None
    filtres: Filters = Field(default_factory=Filters)


# ---------------------------------------------------------------------------
# 2. Startup / shutdown
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app):
    assistant = Assistant()
    embed_query_dense("préchauffage")     # load both embedding models now, so the
    embed_query_sparse("préchauffage")    # first user request isn't the slow one
    app.state.assistant = assistant
    yield
    assistant.llm.http.close()
    assistant.retriever.db.close()


app = FastAPI(
    title="BDNB RAG - Essonne (91)",
    description="Questions en français sur les bâtiments de l'Essonne : recherche hybride (Qdrant), "
                "statistiques (DuckDB) et réponses rédigées par un LLM local (Ollama).",
    version="0.1.0",
    lifespan=lifespan,
)


def assistant_of(request: Request) -> Assistant:
    return request.app.state.assistant


# Clear errors instead of a bare "500 Internal Server Error"
@app.exception_handler(LLMError)
def llm_error_handler(request, error):
    return JSONResponse(status_code=503, content={"detail": str(error)})


@app.exception_handler(grpc.RpcError)
def qdrant_error_handler(request, error):
    return JSONResponse(status_code=503, content={"detail": QDRANT_DOWN})


# ---------------------------------------------------------------------------
# 3. Endpoints
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def home():
    """The API has no page of its own: send visitors to the interactive documentation."""
    return RedirectResponse("/docs")


@app.get("/health", tags=["système"])
def health(request: Request):
    """Checks the three components. 200 if everything works, 503 otherwise."""
    assistant = assistant_of(request)
    checks = {}
    try:
        (count,), = assistant.retriever.db.cursor().execute("SELECT count(*) FROM batiment").fetchall()
        checks["duckdb"] = {"ok": True, "batiments": count}
    except Exception as error:
        checks["duckdb"] = {"ok": False, "erreur": str(error)}
    try:
        info = assistant.retriever.qdrant.get_collection(assistant.retriever.collection)
        checks["qdrant"] = {"ok": True, "points": info.points_count}
    except Exception:
        checks["qdrant"] = {"ok": False, "erreur": QDRANT_DOWN}
    try:
        tags = assistant.llm.http.get(f"{assistant.llm.url}/api/tags", timeout=3).json()
        models = [m["name"] for m in tags.get("models", [])]
        checks["ollama"] = {"ok": assistant.llm.model in models, "modele": assistant.llm.model}
        if assistant.llm.model not in models:
            checks["ollama"]["erreur"] = f"Modèle absent : ollama pull {assistant.llm.model}"
    except Exception:
        checks["ollama"] = {"ok": False, "erreur": "Ollama ne répond pas : lance l'application Ollama."}

    ok = all(check["ok"] for check in checks.values())
    return JSONResponse(status_code=200 if ok else 503,
                        content={"status": "ok" if ok else "degrade", **checks})


@app.get("/meta", tags=["système"])
def meta(request: Request):
    """Allowed values, for the UI's drop-down lists."""
    communes = assistant_of(request).retriever._communes.values()
    return {
        "communes": sorted((name for name, _ in communes), key=str.casefold),
        "usages": USAGES,
        "dpe_classes": DPE_CLASSES,
        "mesures": MEASURE_LABELS,
        "regroupements": GROUP_LABELS,
        "modele_llm": config.LLM_MODEL,
    }


@app.post("/ask", tags=["assistant"])
def ask(body: AskRequest, request: Request):
    """Question in French -> answer + sources + statistics. Waits for the whole answer (20-70 s)."""
    return assistant_of(request).ask(body.question).to_dict()


@app.post("/ask/stream", tags=["assistant"])
def ask_stream(body: AskRequest, request: Request):
    """Same as /ask, but streamed: one JSON event per line (NDJSON) as soon as it is ready.
    Event types: plan, context, token (piece of the answer), done (full response), error."""
    assistant = assistant_of(request)

    def events():
        try:
            for event in assistant.ask_stream(body.question):
                yield json.dumps(event, ensure_ascii=False, default=str) + "\n"
        # Once streaming has started the HTTP status (200) is already sent:
        # errors must travel as an event.
        except LLMError as error:
            yield json.dumps({"type": "error", "message": str(error)}, ensure_ascii=False) + "\n"
        except grpc.RpcError:
            yield json.dumps({"type": "error", "message": QDRANT_DOWN}, ensure_ascii=False) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/search", tags=["données"])
def search(body: SearchRequest, request: Request):
    """Hybrid search (meaning + exact words) over the building fiches, with filters. No LLM."""
    filters = body.model_dump(include=set(Filters.model_fields))
    near = (body.near.latitude, body.near.longitude, body.near.rayon_m) if body.near else None
    result = assistant_of(request).retriever.search_buildings(body.query, near=near,
                                                              limit=body.limit, **filters)
    return result.to_dict()


@app.get("/documentation", tags=["données"])
def documentation(request: Request,
                  q: str = Query(min_length=2, max_length=300, examples=["aléa retrait-gonflement des argiles"]),
                  limit: int = Query(3, ge=1, le=10)):
    """Search the BDNB documentation (meaning of a column / an indicator). No LLM."""
    return assistant_of(request).retriever.search_documentation(q, limit=limit).to_dict()


@app.get("/buildings/{batiment_id}", tags=["données"])
def building(request: Request,
             batiment_id: str = Path(max_length=40, examples=["bdnb-bg-2FFX-EB5X-FE2R"])):
    """Every known detail of one building (empty fields are omitted)."""
    result = assistant_of(request).retriever.get_building(batiment_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Bâtiment {batiment_id} introuvable (département 91).")
    return result


@app.post("/stats", tags=["données"])
def stats(body: StatsRequest, request: Request):
    """One whitelisted statistic (count, average, share...), optionally grouped. No LLM.
    The response contains the SQL actually run, for transparency."""
    result = compute_stats(assistant_of(request).retriever, body.mesure, body.regrouper_par,
                           body.filtres.model_dump())
    return {**result, "texte": format_stats(result)}
