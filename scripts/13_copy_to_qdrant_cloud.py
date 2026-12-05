"""Step 13 - Copy the Qdrant collection from this PC to a free Qdrant Cloud cluster (online demo).

The free cluster has only 1 GB of RAM, so the copy is configured to save memory:
    - full vectors ON DISK (read only to refine the best candidates)
    - in RAM: a compressed copy of the vectors (int8 "scalar quantization", 4x smaller)
    - payloads on disk (they already are on the PC)
And to go fast on its 0.5 CPU: the search index (HNSW) is built only ONCE, after the upload.

Points are read from the local Qdrant and written to the cloud, by batches: no snapshot,
so it works even if the two Qdrant versions differ. Interrupted? Run it again with --resume.

Before: Qdrant running on this PC, and in .env:
    QDRANT_CLOUD_URL=https://xxxx.cloud.qdrant.io
    QDRANT_CLOUD_API_KEY=...
Usage:   python scripts/13_copy_to_qdrant_cloud.py [--resume]
"""

import argparse
import os
import time

from qdrant_client import QdrantClient, models

from bdnb_rag import config

BATCH = 500
HNSW_M = 16              # same graph as on the PC (0 = no graph while uploading)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resume", action="store_true",
                        help="ne pas recréer la collection : reprendre là où la copie s'est arrêtée")
    args = parser.parse_args()

    cloud_url, cloud_key = os.getenv("QDRANT_CLOUD_URL"), os.getenv("QDRANT_CLOUD_API_KEY")
    if not cloud_url or not cloud_key:
        raise SystemExit("Ajoute QDRANT_CLOUD_URL et QDRANT_CLOUD_API_KEY dans le fichier .env.")
    name = config.QDRANT_COLLECTION
    local = QdrantClient(url=config.QDRANT_URL, prefer_grpc=True, timeout=120)
    cloud = QdrantClient(url=cloud_url, api_key=cloud_key, prefer_grpc=True, timeout=300)

    source = local.get_collection(name)
    total = source.points_count
    print(f"Source : {total:,} points dans '{name}' (Qdrant local)".replace(",", " "))

    # 1. Collection, memory-saving settings, no HNSW graph yet (m=0) -----------------------
    if not args.resume or not cloud.collection_exists(name):
        if cloud.collection_exists(name):
            cloud.delete_collection(name)
        cloud.create_collection(
            name,
            vectors_config={"dense": models.VectorParams(
                size=config.DENSE_DIM, distance=models.Distance.COSINE, on_disk=True)},
            sparse_vectors_config={"bm25": models.SparseVectorParams(
                modifier=models.Modifier.IDF, index=models.SparseIndexParams(on_disk=True))},
            quantization_config=models.ScalarQuantization(scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8, quantile=0.99, always_ram=True)),
            hnsw_config=models.HnswConfigDiff(m=0),
            on_disk_payload=True,
        )
        # Same filter indexes as on the PC (commune, DPE, year, location...)
        for field, schema in source.payload_schema.items():
            cloud.create_payload_index(name, field, field_schema=schema.data_type, wait=True)
        print(f"Collection créée sur le cloud, {len(source.payload_schema)} index de filtres.")

    # 2. Copy the points ---------------------------------------------------------------------
    done = cloud.count(name, exact=True).count if args.resume else 0
    # Resume: points are read in id order, so we skip the ones already copied
    offset, skipped = None, 0
    if done:
        print(f"Reprise : {done:,} points déjà copiés.".replace(",", " "))
    started = time.time()
    copied = 0
    while True:
        points, offset = local.scroll(name, limit=BATCH, offset=offset,
                                      with_payload=True, with_vectors=True)
        if skipped < done:
            skipped += len(points)
        else:
            cloud.upsert(name, wait=True, points=[
                models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points])
            copied += len(points)
            if copied % (BATCH * 20) == 0 or offset is None:
                speed = copied / (time.time() - started)
                left = (total - done - copied) / speed if speed else 0
                print(f"  {done + copied:>7,} / {total:,} points"
                      f"   ({speed:.0f} points/s, encore ~{left / 60:.0f} min)".replace(",", " "))
        if offset is None:
            break

    # 3. Build the search graph now that everything is uploaded --------------------------------
    print("Copie terminée. Construction de l'index de recherche sur le cloud...")
    cloud.update_collection(name, hnsw_config=models.HnswConfigDiff(m=HNSW_M))
    while True:
        info = cloud.get_collection(name)
        if info.status == models.CollectionStatus.GREEN:
            break
        print(f"  en cours ({info.indexed_vectors_count or 0:,} vecteurs indexés)...".replace(",", " "))
        time.sleep(30)
    print(f"Terminé : {info.points_count:,} points sur Qdrant Cloud.".replace(",", " "))


if __name__ == "__main__":
    main()
