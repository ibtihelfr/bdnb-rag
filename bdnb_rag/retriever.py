"""Step 8 - Retriever: hybrid search (dense + BM25) over Qdrant, texts read from DuckDB.

These three methods are the tools the LLM will call in step 9:
    search_buildings()      find buildings by meaning + exact words, with filters
    search_documentation()  explain what a BDNB field means
    get_building()          every known detail of one building

How a search works:
    question --> dense vector  --> Qdrant: 50 nearest by meaning   --+
             --> BM25 vector   --> Qdrant: 50 best by exact words  --+--> RRF fusion --> top k ids
    top k ids --> DuckDB --> fiches (texte) + metadata
Filters (commune, DPE, year, distance...) are applied INSIDE Qdrant, before ranking.
"""

from dataclasses import asdict, dataclass, field
import re
import unicodedata
import uuid

import duckdb
from qdrant_client import QdrantClient, models

from bdnb_rag import config
from bdnb_rag.embeddings import embed_query_dense, embed_query_sparse

USAGES = [
    "Résidentiel individuel", "Résidentiel collectif", "Tertiaire",
    "Dépendance", "Secondaire", "Primaire",
]
DPE_CLASSES = list("ABCDEFG")

# "6 rue ...", "12bis avenue ...", "3, place ..." -> the query contains a street address
ADDRESS_RE = re.compile(
    r"\b\d+\s*(bis|ter|[a-z])?\s*,?\s+(rue|r|avenue|av|bd|boulevard|place|pl|chemin|ch|"
    r"all[ée]e|impasse|imp|route|rte|square|sq|quai|sente|villa|cours?|passage|"
    r"r[ée]sidence|rond[- ]point|voie|hameau|parvis|esplanade|mail|promenade|clos)\b",
    re.IGNORECASE,
)


def looks_like_address(text):
    return bool(ADDRESS_RE.search(text))


@dataclass
class Hit:
    doc_id: str
    score: float
    titre: str
    texte: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchResult:
    query: str
    filters: dict            # filters actually applied (after normalisation)
    warnings: list           # what was ignored / corrected, so the LLM knows
    hits: list

    def to_dict(self):
        return asdict(self)


def normalize(text):
    """'Évry-Courcouronnes' -> 'evry courcouronnes' (no accents, lower case, no dashes)."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(text.lower().replace("-", " ").replace("'", " ").split())


def point_id(doc_id):
    """Same rule as step 7: stable UUID derived from the doc_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))


class Retriever:

    def __init__(self, qdrant_url=config.QDRANT_URL, db_path=config.DB_PATH,
                 collection=config.QDRANT_COLLECTION, api_key=config.QDRANT_API_KEY):
        self.qdrant = QdrantClient(url=qdrant_url, api_key=api_key, prefer_grpc=True, timeout=30)
        self.collection = collection
        # read_only: several processes (API, scripts) can read at the same time
        self.db = duckdb.connect(str(db_path), read_only=True)
        self._communes = {
            normalize(name): (name, code)
            for name, code in self.db.execute(
                "SELECT DISTINCT commune, code_commune FROM batiment WHERE commune IS NOT NULL"
            ).fetchall()
        }

    # ------------------------------------------------------------------ helpers

    def resolve_commune(self, name):
        """Tolerant commune lookup: 'evry' -> ('Évry-Courcouronnes', '91228'). None if unknown."""
        key = normalize(name)
        if key in self._communes:
            return self._communes[key]
        starts = [k for k in self._communes if k.startswith(key)]
        contains = [k for k in self._communes if key in k]
        candidates = starts or contains
        if not candidates:
            return None
        return self._communes[min(candidates, key=len)]   # shortest = closest match

    def _fetch_texts(self, doc_ids):
        """Read titre + texte of the given documents from DuckDB, keyed by doc_id."""
        if not doc_ids:
            return {}
        rows = self.db.cursor().execute(
            "SELECT doc_id, titre, texte FROM documents WHERE doc_id IN (SELECT unnest(?))",
            [doc_ids],
        ).fetchall()
        return {doc_id: (titre, texte) for doc_id, titre, texte in rows}

    def _hybrid_search(self, query, qdrant_filter, limit):
        """Dense + BM25 searches, merged with weighted Reciprocal Rank Fusion (RRF).

        RRF ignores the raw scores (cosine ~0.5 vs BM25 ~20: not comparable) and only uses
        ranks: score = sum over the two lists of weight / (k + rank).
        A document ranked well by BOTH searches wins.
        Exception ("query routing"): an address-like query uses BM25 only.
        """
        if not query.strip():   # no text: just list documents that match the filters
            points, _ = self.qdrant.scroll(self.collection, scroll_filter=qdrant_filter,
                                           limit=limit, with_payload=True)
            return [(p, 0.0) for p in points]

        if looks_like_address(query):
            # Query routing: exact words only (see config.py)
            response = self.qdrant.query_points(
                self.collection, query=embed_query_sparse(query), using="bm25",
                query_filter=qdrant_filter, limit=limit, with_payload=True,
            )
            return [(p, p.score) for p in response.points]

        response = self.qdrant.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=embed_query_dense(query), using="dense",
                                filter=qdrant_filter, limit=config.PREFETCH_LIMIT),
                models.Prefetch(query=embed_query_sparse(query), using="bm25",
                                filter=qdrant_filter, limit=config.PREFETCH_LIMIT),
            ],
            query=models.RrfQuery(rrf=models.Rrf(k=config.RRF_K, weights=list(config.RRF_WEIGHTS))),
            limit=limit,
            with_payload=True,
        )
        return [(p, p.score) for p in response.points]

    def _to_hits(self, scored_points):
        texts = self._fetch_texts([p.payload["doc_id"] for p, _ in scored_points])
        hits = []
        for point, score in scored_points:
            doc_id = point.payload["doc_id"]
            titre, texte = texts.get(doc_id, ("", ""))
            metadata = {k: v for k, v in point.payload.items() if k not in ("doc_id", "doc_type")}
            hits.append(Hit(doc_id=doc_id, score=round(score, 4), titre=titre,
                            texte=texte, metadata=metadata))
        return hits

    # ------------------------------------------------------------------ tools

    def search_buildings(self, query="", commune=None, code_postal=None, usage_principal=None,
                         dpe_classes=None, annee_min=None, annee_max=None,
                         monument_historique=None, near=None, limit=5):
        """Hybrid search over building fiches.

        query               free text, e.g. "maison en meulière chauffée au fioul"
        commune             commune name, tolerant ("evry" -> "Évry-Courcouronnes")
        code_postal         e.g. "91300"
        usage_principal     one of USAGES
        dpe_classes         list of energy labels, e.g. ["F", "G"]
        annee_min/annee_max construction year range
        monument_historique True -> only protected historic monuments
        near                (latitude, longitude, radius_m)
        limit               number of results (max 20)
        """
        must, applied, warnings = [], {}, []
        must.append(models.FieldCondition(key="doc_type", match=models.MatchValue(value="batiment")))

        if commune:
            resolved = self.resolve_commune(commune)
            if resolved:
                name, code = resolved
                must.append(models.FieldCondition(key="code_commune", match=models.MatchValue(value=code)))
                applied["commune"] = name
                if normalize(name) != normalize(commune):
                    warnings.append(f"Commune '{commune}' interprétée comme '{name}'.")
            else:
                warnings.append(f"Commune '{commune}' inconnue dans la base (département "
                                f"91 uniquement) : filtre ignoré.")

        if code_postal:
            must.append(models.FieldCondition(key="code_postal", match=models.MatchValue(value=str(code_postal))))
            applied["code_postal"] = str(code_postal)

        if usage_principal:
            match = next((u for u in USAGES if normalize(u) == normalize(usage_principal)), None)
            if match:
                must.append(models.FieldCondition(key="usage_principal", match=models.MatchValue(value=match)))
                applied["usage_principal"] = match
            else:
                warnings.append(f"Usage '{usage_principal}' inconnu (valeurs possibles : "
                                f"{', '.join(USAGES)}) : filtre ignoré.")

        if dpe_classes:
            classes = sorted({c.strip().upper() for c in dpe_classes} & set(DPE_CLASSES))
            if classes:
                must.append(models.FieldCondition(key="dpe_classe", match=models.MatchAny(any=classes)))
                applied["dpe_classes"] = classes
                warnings.append("Filtre DPE : seuls les bâtiments ayant un DPE (environ 17 % "
                                "du parc) peuvent apparaître.")

        if annee_min is not None or annee_max is not None:
            must.append(models.FieldCondition(key="annee_construction",
                                              range=models.Range(gte=annee_min, lte=annee_max)))
            applied["annee_construction"] = [annee_min, annee_max]

        if monument_historique is not None:
            must.append(models.FieldCondition(key="monument_historique",
                                              match=models.MatchValue(value=bool(monument_historique))))
            applied["monument_historique"] = bool(monument_historique)

        if near:
            lat, lon, radius = near
            must.append(models.FieldCondition(key="location", geo_radius=models.GeoRadius(
                center=models.GeoPoint(lat=lat, lon=lon), radius=float(radius))))
            applied["near"] = {"latitude": lat, "longitude": lon, "rayon_m": radius}

        limit = max(1, min(int(limit), 20))
        points = self._hybrid_search(query, models.Filter(must=must), limit)
        if not points:
            warnings.append("Aucun bâtiment ne correspond à ces critères.")
        return SearchResult(query=query, filters=applied, warnings=warnings,
                            hits=self._to_hits(points))

    def search_documentation(self, query, limit=3):
        """Search the BDNB documentation (what a column / indicator means)."""
        doc_filter = models.Filter(must=[
            models.FieldCondition(key="doc_type", match=models.MatchValue(value="documentation"))])
        points = self._hybrid_search(query, doc_filter, max(1, min(int(limit), 10)))
        return SearchResult(query=query, filters={"doc_type": "documentation"},
                            warnings=[], hits=self._to_hits(points))

    def get_building(self, batiment_id):
        """Every column of `batiment` + the fiche, for one building. None if unknown."""
        cursor = self.db.cursor()
        row = cursor.execute("SELECT * FROM batiment WHERE batiment_id = ?", [batiment_id]).fetchall()
        if not row:
            return None
        columns = [d[0] for d in cursor.description]
        building = {c: v for c, v in zip(columns, row[0]) if v is not None}
        texts = self._fetch_texts([batiment_id])
        building["texte"] = texts.get(batiment_id, ("", ""))[1]
        return building
