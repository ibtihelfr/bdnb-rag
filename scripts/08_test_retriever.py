"""Step 8 - Checks for the retriever: each test prints the results AND verifies a rule.

Needs the Qdrant server running (scripts/start_qdrant.ps1).
"""

import math
import time

from bdnb_rag.retriever import Retriever

RESULTS = []


def check(name, condition):
    RESULTS.append(condition)
    print(f"  [{'OK' if condition else 'ECHEC'}] {name}")


def show(result):
    if result.filters:
        print(f"  filtres : {result.filters}")
    for warning in result.warnings:
        print(f"  ! {warning}")
    for hit in result.hits:
        print(f"  {hit.score:.3f}  {hit.titre[:100]}")


def distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (haversine)."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6_371_000 * math.asin(math.sqrt(a))


def timed(label, fn, *args, **kwargs):
    start = time.time()
    result = fn(*args, **kwargs)
    print(f"\n### {label}  ({(time.time() - start) * 1000:.0f} ms)")
    return result


def main():
    retriever = Retriever()
    retriever.search_buildings("warm-up")   # first call loads the embedding models

    # 1. Exact address: the right building must come first
    r = timed("Adresse exacte", retriever.search_buildings, "6 rue Maurice Utrillo Massy")
    show(r)
    check("le bon bâtiment est 1er", r.hits and r.hits[0].doc_id == "bdnb-bg-2FFX-EB5X-FE2R")

    # 2. Meaning + filters, with a sloppy commune name
    r = timed("Sens + filtres (commune approximative)", retriever.search_buildings,
              "immeuble mal isolé", commune="evry", usage_principal="résidentiel collectif",
              dpe_classes=["g", "F"], limit=5)
    show(r)
    check("'evry' compris comme Évry-Courcouronnes", r.filters.get("commune") == "Évry-Courcouronnes")
    check("tous les résultats sont à Évry", all(h.metadata.get("commune") == "Évry-Courcouronnes" for h in r.hits))
    check("tous les résultats ont un DPE F ou G", all(h.metadata.get("dpe_classe") in ("F", "G") for h in r.hits))

    # 3. Geographic search around a building
    massy = retriever.get_building("bdnb-bg-2FFX-EB5X-FE2R")
    lat, lon = massy["latitude"], massy["longitude"]
    r = timed("Autour d'un point (300 m)", retriever.search_buildings,
              "maison individuelle", near=(lat, lon, 300), limit=5)
    show(r)
    distances = [distance_m(lat, lon, h.metadata["location"]["lat"], h.metadata["location"]["lon"])
                 for h in r.hits]
    print(f"  distances : {[round(d) for d in distances]} m")
    check("tous les résultats à moins de 300 m", r.hits and all(d <= 300 for d in distances))

    # 4. Historic monuments + year range
    r = timed("Monuments historiques avant 1800", retriever.search_buildings,
              "église château", monument_historique=True, annee_max=1800, limit=5)
    show(r)
    check("tous sont monuments historiques", r.hits and all(h.metadata.get("monument_historique") for h in r.hits))

    # 5. Unknown commune -> warning, not a silent empty result
    r = timed("Commune hors base", retriever.search_buildings, "immeuble", commune="Paris")
    show(r)
    check("avertissement 'commune inconnue'", any("inconnue" in w for w in r.warnings))

    # 6. Documentation
    r = timed("Documentation", retriever.search_documentation, "que signifie l'aléa retrait-gonflement des argiles ?")
    show(r)
    check("la doc de alea_argile est 1re", r.hits and r.hits[0].doc_id.endswith("alea_argile"))

    # 7. Full details of one building
    print("\n### Détail d'un bâtiment")
    print(f"  {len(massy)} champs, ex. : annee={massy.get('annee_construction')}, "
          f"dpe={massy.get('dpe_classe')}, prix m2={massy.get('dvf_prix_m2_median')}")
    check("get_building renvoie la fiche", "texte" in massy and massy["commune"] == "Massy")
    check("id inconnu -> None", retriever.get_building("bdnb-bg-XXXX") is None)

    print(f"\n{sum(RESULTS)}/{len(RESULTS)} vérifications OK")


if __name__ == "__main__":
    main()
