"""Step 6 - Documents: one French text "fiche" per building + BDNB documentation docs.

Reads `batiment` and `doc_colonne` / `doc_table` (step 5) and creates in data/bdnb.duckdb:

  documents
    doc_id            building id, or "doc:<table>.<column>" for documentation
    doc_type          'batiment' | 'documentation'
    titre             short title (shown in the UI sources)
    texte             full fiche: read by the LLM and indexed for keyword search (BM25)
    texte_embedding   short summary: what we turn into a dense vector (step 7)
    + metadata        commune, code_postal, usage, year, DPE, lat/lon... used as search FILTERS
"""

from pathlib import Path
import time

import duckdb
import pyarrow as pa

PROJECT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_DIR / "data" / "bdnb.duckdb"

BATCH_SIZE = 50_000

# Metadata copied as-is next to each building text (search filters + UI)
METADATA_COLUMNS = [
    "commune", "code_commune", "code_postal", "adresse", "usage_principal",
    "annee_construction", "nb_logements", "dpe_classe", "monument_historique",
    "latitude", "longitude",
]


# ---------------------------------------------------------------------------
# Small text helpers
# ---------------------------------------------------------------------------

# Raw values without accents / with codes -> readable French
READABLE = {
    "electricite": "électricité",
    "reseau de chaleur": "réseau de chaleur",
    "gpl/butane/propane": "GPL / butane / propane",
    "generateurs a effet joule": "générateurs à effet Joule (convecteurs, radiateurs électriques)",
    "non isole": "non isolé",
    "isole": "isolé",
    "inconnu": "isolation inconnue",
    "ITI": "isolation par l'intérieur (ITI)",
    "ITE": "isolation par l'extérieur (ITE)",
    "ITI+ITE": "isolation par l'intérieur et l'extérieur (ITI + ITE)",
    "ITR": "isolation répartie (ITR)",
    "meuliere": "meulière",
    "agglomere": "aggloméré",
    "beton": "béton",
    "briques": "briques",
    "autres": "autres matériaux",
    "inferieure à 100m": "à moins de 100 m",
    "supérieur à 400m": "à plus de 400 m",
}

USAGE_LABEL = {
    "Résidentiel individuel": "Maison individuelle",
    "Résidentiel collectif": "Immeuble résidentiel collectif",
    "Tertiaire": "Bâtiment tertiaire (bureaux, commerces, services)",
    "Dépendance": "Dépendance (annexe, garage, abri)",
    "Secondaire": "Bâtiment d'activité industrielle ou artisanale",
    "Primaire": "Bâtiment agricole",
}


INSTALLATION = {"individuel": "individuelle", "collectif": "collective"}

# Object of the DPE, inserted after "(DPE)"
DPE_OBJECT = {
    "maison": " d'une maison",
    "appartement": " d'un appartement",
    "immeuble": " de l'immeuble entier",
}


def readable(value):
    if value is None:
        return None
    value = str(value)
    if value in READABLE:
        return READABLE[value]
    # materials like "briques - meuliere" -> translate each part
    return " et ".join(READABLE.get(part.strip(), part.strip()) for part in value.split(" - "))


def number(value, decimals=0):
    """3675.0 -> '3 675' (French thousands separator)."""
    return f"{value:,.{decimals}f}".replace(",", " ")


def plural(n, word, word_plural=None):
    return f"{n} {word if n <= 1 else (word_plural or word + 's')}"


def sentence(*parts):
    """Join the non-empty parts with ', ' and end with a full stop. Empty -> None."""
    parts = [p for p in parts if p]
    if not parts:
        return None
    text = ", ".join(parts)
    return text[0].upper() + text[1:] + "."


# ---------------------------------------------------------------------------
# The building fiche
# ---------------------------------------------------------------------------

def building_type(b):
    return USAGE_LABEL.get(b["usage_principal"], "Bâtiment (usage non renseigné)")


def location(b):
    if b["adresse"]:
        return f"au {b['adresse']}"
    return f"à {b['commune']} (adresse non renseignée)"


def build_fiche(b):
    """Full description of one building, in French. Only mentions known facts."""
    lines = []

    # 1. What and where
    lines.append(f"{building_type(b)} {location(b)} "
                 f"(commune : {b['commune']}, code INSEE {b['code_commune']}, département {b['code_departement']}).")

    # 2. Construction
    year = (f"construit en {b['annee_construction']}" if b["annee_construction"]
            else f"construit sur la période {b['periode_construction']}"
            if b["periode_construction"] else None)
    lines.append(sentence(
        year,
        plural(b["nb_niveaux"], "niveau", "niveaux") if b["nb_niveaux"] else None,
        plural(b["nb_logements"], "logement") if b["nb_logements"] else None,
        f"hauteur maximale {b['hauteur_max_m']} m" if b["hauteur_max_m"] else None,
        f"emprise au sol {number(b['emprise_sol_m2'])} m²" if b["emprise_sol_m2"] else None,
    ))
    lines.append(sentence(
        f"murs en {readable(b['materiau_murs'])}" if b["materiau_murs"] else None,
        f"toiture en {readable(b['materiau_toit'])}" if b["materiau_toit"] else None,
        f"structure des murs selon le DPE : {b['structure_murs_dpe']}" if b["structure_murs_dpe"] else None,
    ))

    # 3. Energy
    if b["dpe_classe"]:
        date = f" établi le {b['dpe_date'].strftime('%d/%m/%Y')}" if b["dpe_date"] else ""
        type_dpe = DPE_OBJECT.get(b["dpe_type_batiment"], "")
        lines.append(sentence(
            f"diagnostic de performance énergétique (DPE){type_dpe}{date} : étiquette énergie "
            f"{b['dpe_classe']}"
            + (f" avec {number(b['dpe_conso_kwhep_m2_an'])} kWhep/m²/an" if b["dpe_conso_kwhep_m2_an"] is not None else ""),
            f"étiquette climat (GES) {b['dpe_classe_ges']}"
            + (f" avec {number(b['dpe_ges_kgco2_m2_an'])} kgCO2/m²/an" if b["dpe_ges_kgco2_m2_an"] is not None else "")
            if b["dpe_classe_ges"] else None,
        ))
        lines.append(sentence(
            f"chauffage à l'énergie {readable(b['chauffage_energie'])}"
            + (f" (installation {INSTALLATION.get(b['chauffage_installation'], b['chauffage_installation'])})" if b["chauffage_installation"] else "")
            if b["chauffage_energie"] else None,
            f"générateur : {readable(b['chauffage_generateur'])}" if b["chauffage_generateur"] else None,
            f"eau chaude sanitaire : {readable(b['eau_chaude_energie'])}" if b["eau_chaude_energie"] else None,
        ))
        lines.append(sentence(
            f"murs : {readable(b['isolation_murs'])}" if b["isolation_murs"] else None,
            f"plancher bas : {readable(b['isolation_plancher_bas'])}" if b["isolation_plancher_bas"] else None,
            f"plancher haut : {readable(b['isolation_plancher_haut'])}" if b["isolation_plancher_haut"] else None,
            f"vitrage : {b['vitrage']}" if b["vitrage"] else None,
            f"ventilation : {b['ventilation']}" if b["ventilation"] else None,
        ))
    else:
        lines.append("Aucun DPE de logement n'est recensé pour ce bâtiment.")

    if b["nb_dpe_logements"]:
        lines.append(f"{plural(b['nb_dpe_logements'], 'DPE de logement recensé', 'DPE de logements recensés')}, "
                     f"dont {b['nb_dpe_passoires_fg']} passoire(s) thermique(s) (étiquette F ou G).")
    if b["dpe_tertiaire_classe"]:
        conso = (f" ({number(b['dpe_tertiaire_conso_kwhep_m2_an'])} kWhep/m²/an)"
                 if b["dpe_tertiaire_conso_kwhep_m2_an"] is not None else "")
        lines.append(f"DPE tertiaire : classe {b['dpe_tertiaire_classe']}{conso}.")
    if b["reseau_chaleur_distance"]:
        lines.append(f"Réseau de chaleur urbain : {readable(b['reseau_chaleur_distance'])}.")

    # 4. Natural risks
    lines.append(sentence(
        f"risques naturels : retrait-gonflement des argiles {b['risque_argile'].lower()}" if b["risque_argile"] else None,
        f"inondation par débordement {b['risque_inondation_debordement'].lower()}" if b["risque_inondation_debordement"] else None,
        f"ruissellement {b['risque_ruissellement'].lower()}" if b["risque_ruissellement"] else None,
        f"radon {b['risque_radon'].lower()}" if b["risque_radon"] else None,
        f"sismicité {b['risque_sismique'].lower()}" if b["risque_sismique"] else None,
    ))

    # 5. Heritage & urbanism
    if b["monument_historique"]:
        name = f" ({b['monument_historique_proche']})" if b["monument_historique_proche"] else ""
        lines.append(f"Ce bâtiment est protégé au titre des monuments historiques{name}.")
    elif b["perimetre_abords_mh"]:
        near = (f", à {b['distance_monument_historique_m']} m du monument « {b['monument_historique_proche']} »"
                if b["monument_historique_proche"] and b["distance_monument_historique_m"] is not None else "")
        lines.append("Situé dans le périmètre des abords d'un monument historique"
                     f"{near} : les travaux extérieurs sont soumis à l'avis de l'Architecte des Bâtiments de France.")
    if b["zone_patrimoniale_plu"]:
        lines.append("Situé dans un périmètre de bâti patrimonial protégé par le PLU.")
    if b["batiment_historique_proche"] and b["distance_batiment_historique_m"] is not None:
        lines.append(f"Bâtiment historique le plus proche : « {b['batiment_historique_proche']} » "
                     f"à {b['distance_batiment_historique_m']} m.")
    if b["quartier_prioritaire"]:
        lines.append(f"Situé dans le quartier prioritaire de la politique de la ville « {b['quartier_prioritaire']} ».")

    # 6. Co-ownership & market
    if b["copropriete"]:
        lots = f" ({plural(b['copro_nb_lots'], 'lot')})" if b["copro_nb_lots"] else ""
        lines.append(f"Copropriété immatriculée : {b['copropriete']}{lots}.")
    if b["dvf_nb_ventes"]:
        lines.append(sentence(
            f"marché immobilier : {plural(b['dvf_nb_ventes'], 'vente recensée', 'ventes recensées')}",
            f"prix médian {number(b['dvf_prix_m2_median'])} €/m²" if b["dvf_prix_m2_median"] else None,
            f"valeur foncière médiane {number(b['dvf_valeur_fonciere_mediane'])} €"
            if b["dvf_valeur_fonciere_mediane"] else None,
        ))

    lines.append(f"Identifiant BDNB : {b['batiment_id']}.")
    return "\n".join(line for line in lines if line)


def build_embedding_text(b):
    """Short summary (< ~100 tokens) of what people search for. Dense models truncate long texts."""
    where = b["adresse"] or b["commune"]
    parts = [f"{building_type(b)}, {where}."]
    parts.append(sentence(
        f"construit en {b['annee_construction']}" if b["annee_construction"] else None,
        plural(b["nb_logements"], "logement") if b["nb_logements"] else None,
        plural(b["nb_niveaux"], "niveau", "niveaux") if b["nb_niveaux"] else None,
        f"murs en {readable(b['materiau_murs'])}" if b["materiau_murs"] else None,
    ))
    parts.append(sentence(
        f"DPE {b['dpe_classe']}" if b["dpe_classe"] else None,
        f"chauffage {readable(b['chauffage_energie'])}" if b["chauffage_energie"] else None,
        f"{b['nb_dpe_passoires_fg']} passoires thermiques" if b["nb_dpe_passoires_fg"] else None,
    ))
    if b["monument_historique"]:
        parts.append("Monument historique.")
    elif b["perimetre_abords_mh"]:
        parts.append("Abords d'un monument historique.")
    if b["copropriete"]:
        parts.append("Copropriété.")
    return " ".join(p for p in parts if p)


def build_title(b):
    return f"{building_type(b)} - {b['adresse'] or b['commune']}"


# ---------------------------------------------------------------------------
# Documentation documents
# ---------------------------------------------------------------------------

DOCUMENTATION_SQL = """
SELECT
    'doc:' || c.nom_table || '.' || c.nom_colonne                     AS doc_id,
    'documentation'                                                   AS doc_type,
    'Documentation BDNB - ' || c.nom_table || '.' || c.nom_colonne    AS titre,
    'Documentation de la BDNB. Table ' || c.nom_table
      || coalesce(' (' || t.description || ')', '')
      || '. Colonne ' || c.nom_colonne
      || coalesce(' [unité : ' || c.unite || ']', '')
      || ' : ' || c.description                                       AS texte,
    c.nom_colonne || ' : ' || c.description                           AS texte_embedding
FROM doc_colonne c
LEFT JOIN doc_table t USING (nom_table)
WHERE c.description IS NOT NULL
  AND c.nom_table IN (SELECT table_name FROM duckdb_tables())   -- only tables we loaded
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    start = time.time()
    print(f"CONSTRUCTION DES DOCUMENTS : {DB_PATH}")
    con = duckdb.connect(str(DB_PATH))

    # Empty target table with the final schema
    metadata_sql = ", ".join(METADATA_COLUMNS)
    con.execute(f"""
        CREATE OR REPLACE TABLE documents AS
        SELECT
            ''::VARCHAR AS doc_id, ''::VARCHAR AS doc_type, ''::VARCHAR AS titre,
            ''::VARCHAR AS texte, ''::VARCHAR AS texte_embedding,
            {metadata_sql}
        FROM batiment LIMIT 0
    """)

    # 1. Buildings, read in batches to keep memory low
    reader = con.sql("SELECT * FROM batiment ORDER BY batiment_id").to_arrow_reader(BATCH_SIZE)
    write = con.cursor()   # a second cursor, to insert while the first one is still reading
    total = 0
    for batch in reader:
        rows = batch.to_pylist()
        table = pa.table({
            "doc_id": [b["batiment_id"] for b in rows],
            "doc_type": ["batiment"] * len(rows),
            "titre": [build_title(b) for b in rows],
            "texte": [build_fiche(b) for b in rows],
            "texte_embedding": [build_embedding_text(b) for b in rows],
            **{col: [b[col] for b in rows] for col in METADATA_COLUMNS},
        })
        write.register("batch_arrow", table)
        write.execute("INSERT INTO documents SELECT * FROM batch_arrow")
        write.unregister("batch_arrow")
        total += len(rows)
        print(f"  {total} fiches bâtiment...", end="\r")
    print(f"[OK] {total} fiches bâtiment              ")

    # 2. Documentation
    con.execute(f"""
        INSERT INTO documents BY NAME
        SELECT * FROM ({DOCUMENTATION_SQL})
    """)
    n_doc = con.execute("SELECT count(*) FROM documents WHERE doc_type = 'documentation'").fetchone()[0]
    print(f"[OK] {n_doc} documents de documentation")

    # 3. Report
    print("\nLongueur des textes (caractères ; ~4 caractères = 1 token) :")
    for col in ["texte", "texte_embedding"]:
        avg, p95, mx = con.execute(f"""
            SELECT round(avg(length({col}))), quantile_cont(length({col}), 0.95), max(length({col}))
            FROM documents WHERE doc_type = 'batiment'
        """).fetchone()
        print(f"  {col:<16} moyenne {avg:.0f}   95e percentile {p95:.0f}   max {mx}")

    example = con.execute("""
        SELECT titre, texte, texte_embedding FROM documents WHERE doc_id = 'bdnb-bg-2FFX-EB5X-FE2R'
    """).fetchone()
    if example:
        print(f"\nExemple - {example[0]}\n\n--- texte ---\n{example[1]}\n\n--- texte_embedding ---\n{example[2]}")

    con.close()
    print(f"\nTerminé en {time.time() - start:.0f} s.")


if __name__ == "__main__":
    main()
