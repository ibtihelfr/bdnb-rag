"""Step 7 - Embeddings + vector index.

For every row of `documents` (step 6), computes two vectors and stores them in Qdrant:
  - "dense" : potion-multilingual-128M embedding of texte_embedding (meaning)
  - "bm25"  : sparse BM25 vector of texte_embedding (exact words: street names, communes)

Both use the SHORT summary. BM25 on the long fiche was tested first and failed on
addresses: BM25 penalises long documents, so "6 rue Maurice Utrillo Massy" returned
short fiches of other towns' "rue Maurice Utrillo" before the (long) Massy fiche.

Qdrant only stores the vectors + the fields we filter on (payload).
The texts stay in DuckDB: search returns doc_ids, we read the texts from DuckDB.

Needs the Qdrant server running (tools/qdrant/qdrant.exe, see scripts/start_qdrant.ps1).
"""

import time
import uuid

import duckdb
from qdrant_client import QdrantClient, models

from bdnb_rag import config
from bdnb_rag.embeddings import embed_documents_dense, embed_documents_sparse

# Model names, BM25 settings, Qdrant URL... come from bdnb_rag/config.py, shared with
# the retriever (step 8) so that indexing and search always use the same settings.
DB_PATH = config.DB_PATH
QDRANT_URL = config.QDRANT_URL
COLLECTION = config.QDRANT_COLLECTION

BATCH_SIZE = 1024

# Payload fields we want to filter on, and their index type in Qdrant
PAYLOAD_INDEXES = {
    "doc_type": models.PayloadSchemaType.KEYWORD,
    "commune": models.PayloadSchemaType.KEYWORD,
    "code_commune": models.PayloadSchemaType.KEYWORD,
    "code_postal": models.PayloadSchemaType.KEYWORD,
    "usage_principal": models.PayloadSchemaType.KEYWORD,
    "dpe_classe": models.PayloadSchemaType.KEYWORD,
    "annee_construction": models.PayloadSchemaType.INTEGER,
    "nb_logements": models.PayloadSchemaType.INTEGER,
    "monument_historique": models.PayloadSchemaType.BOOL,
    "location": models.PayloadSchemaType.GEO,
}


def point_id(doc_id):
    """Qdrant ids must be integers or UUIDs: derive a stable UUID from the doc_id.
    Same doc_id -> same UUID, so re-running the script overwrites instead of duplicating."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))


def create_collection(client):
    # We don't delete + recreate: on Windows Qdrant often can't delete a collection whose
    # files it still holds open. Point ids are stable (point_id), so re-running the script
    # simply overwrites the points. Full reset: stop Qdrant and delete data/qdrant_storage.
    if client.collection_exists(COLLECTION):
        print(f"Collection '{COLLECTION}' existante : les points seront mis à jour.")
        return

    client.create_collection(
        COLLECTION,
        vectors_config={
            "dense": models.VectorParams(size=config.DENSE_DIM, distance=models.Distance.COSINE),
        },
        sparse_vectors_config={
            # IDF is computed by Qdrant over the whole collection: rare words weigh more
            "bm25": models.SparseVectorParams(modifier=models.Modifier.IDF),
        },
    )
    for field, schema in PAYLOAD_INDEXES.items():
        client.create_payload_index(COLLECTION, field_name=field, field_schema=schema)


def build_payload(row):
    payload = {key: value for key, value in row.items()
               if key not in ("texte", "texte_embedding", "latitude", "longitude")
               and value is not None}
    if row["latitude"] is not None and row["longitude"] is not None:
        payload["location"] = {"lat": row["latitude"], "lon": row["longitude"]}
    return payload


def main():
    start = time.time()
    print(f"INDEXATION QDRANT : {QDRANT_URL} / collection '{COLLECTION}'")

    client = QdrantClient(url=QDRANT_URL, prefer_grpc=True, timeout=120)
    create_collection(client)

    con = duckdb.connect(str(DB_PATH), read_only=True)
    total = con.execute("SELECT count(*) FROM documents").fetchall()[0][0]
    reader = con.sql("SELECT * FROM documents").to_arrow_reader(BATCH_SIZE)

    done = 0
    for batch in reader:
        rows = batch.to_pylist()

        summaries = [r["texte_embedding"] for r in rows]
        dense_vectors = embed_documents_dense(summaries)
        sparse_vectors = embed_documents_sparse(summaries)

        points = [
            models.PointStruct(
                id=point_id(row["doc_id"]),
                vector={"dense": dense, "bm25": sparse},
                payload=build_payload(row),
            )
            for row, dense, sparse in zip(rows, dense_vectors, sparse_vectors)
        ]
        client.upsert(COLLECTION, points=points, wait=False)

        done += len(rows)
        elapsed = time.time() - start
        print(f"  {done}/{total} documents  ({done / elapsed:.0f} docs/s)", end="\r")

    print()
    count = client.count(COLLECTION, exact=True).count
    print(f"[OK] {count} points dans Qdrant (attendu {total})")
    print(f"Terminé en {time.time() - start:.0f} s.")


if __name__ == "__main__":
    main()
