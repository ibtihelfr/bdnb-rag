"""Step 5 - Cleaning: raw VARCHAR tables (step 4) -> one clean, typed `batiment` table.

Creates in data/bdnb.duckdb:
  - batiment_coords : latitude / longitude of each building (computed in Python)
  - batiment        : ONE row per building, ~55 typed columns with clear names
  - doc_colonne     : BDNB column documentation (cleaned)
  - doc_table       : BDNB table documentation (cleaned)
"""

from pathlib import Path
import math
import struct
import time

import duckdb
import pyarrow as pa

PROJECT_DIR = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_DIR / "data" / "bdnb.duckdb"


# ---------------------------------------------------------------------------
# 1. Geometry: hex EWKB (Lambert-93) -> centroid -> latitude / longitude
# ---------------------------------------------------------------------------
#
# The geometry is stored as "hex EWKB": binary geometry written in hexadecimal.
#   01               byte order (1 = little endian)
#   06000020         geometry type 6 (MultiPolygon) + flag 0x20000000 "has SRID"
#   6A080000         SRID 2154 = Lambert-93, the official French projection (metres)
#   then the polygons, each made of rings, each ring made of (x, y) points.

def read_polygons(wkb, offset=0):
    """Parse a WKB (Multi)Polygon. Returns the list of exterior rings [(x, y), ...]."""
    byte_order = "<" if wkb[offset] == 1 else ">"
    geom_type = struct.unpack_from(byte_order + "I", wkb, offset + 1)[0]
    offset += 5

    if geom_type & 0x20000000:          # EWKB flag: an SRID follows
        offset += 4
    has_z = bool(geom_type & 0x80000000)
    dims = 3 if has_z else 2
    base_type = geom_type & 0xFFFF

    if base_type == 6:                  # MultiPolygon = n Polygons, each with its own header
        n_polygons = struct.unpack_from(byte_order + "I", wkb, offset)[0]
        offset += 4
        rings = []
        for _ in range(n_polygons):
            polygon_rings, offset = read_polygons(wkb, offset)
            rings.extend(polygon_rings)
        return rings, offset

    if base_type == 3:                  # Polygon = n rings; the first one is the exterior
        n_rings = struct.unpack_from(byte_order + "I", wkb, offset)[0]
        offset += 4
        exterior = None
        for ring_index in range(n_rings):
            n_points = struct.unpack_from(byte_order + "I", wkb, offset)[0]
            offset += 4
            values = struct.unpack_from(byte_order + "d" * (n_points * dims), wkb, offset)
            offset += 8 * n_points * dims
            if ring_index == 0:
                exterior = list(zip(values[0::dims], values[1::dims]))
        return ([exterior] if exterior else []), offset

    raise ValueError(f"Type de géométrie non géré : {base_type}")


def centroid(rings):
    """Area-weighted centroid of the exterior rings (shoelace formula)."""
    total_area = cx = cy = 0.0
    for ring in rings:
        for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
            cross = x1 * y2 - x2 * y1
            total_area += cross
            cx += (x1 + x2) * cross
            cy += (y1 + y2) * cross
    if abs(total_area) < 1e-9:          # degenerate shape: average of the points
        points = [p for ring in rings for p in ring]
        return (sum(p[0] for p in points) / len(points),
                sum(p[1] for p in points) / len(points))
    return cx / (3 * total_area), cy / (3 * total_area)


# Lambert-93 constants (IGN, cone tangent to the GRS80 ellipsoid)
L93_N = 0.7256077650532670
L93_C = 11754255.426096
L93_XS = 700000.0
L93_YS = 12655612.049876
GRS80_E = 0.0818191910428158
LON_0 = math.radians(3.0)


def lambert93_to_wgs84(x, y):
    """Convert Lambert-93 metres to (latitude, longitude) in degrees.

    Inverse Lambert conformal conic projection (IGN algorithms ALG0004 + ALG0001).
    RGF93 and WGS84 differ by less than a metre, so no datum shift is needed.
    """
    dx, dy = x - L93_XS, y - L93_YS
    radius = math.hypot(dx, dy)
    gamma = math.atan2(dx, -dy)
    lon = LON_0 + gamma / L93_N

    iso_lat = -math.log(radius / L93_C) / L93_N
    lat = 2 * math.atan(math.exp(iso_lat)) - math.pi / 2
    for _ in range(10):                 # converges in 3-4 iterations
        e_sin = GRS80_E * math.sin(lat)
        new_lat = 2 * math.atan(
            ((1 + e_sin) / (1 - e_sin)) ** (GRS80_E / 2) * math.exp(iso_lat)
        ) - math.pi / 2
        if abs(new_lat - lat) < 1e-12:
            break
        lat = new_lat
    return math.degrees(new_lat), math.degrees(lon)


def build_coordinates(con):
    """Compute the latitude / longitude of every building and store them in batiment_coords."""
    rows = con.execute("SELECT batiment_groupe_id, geom_groupe FROM batiment_groupe").fetchall()

    ids, lats, lons = [], [], []
    errors = 0
    for building_id, geom_hex in rows:
        try:
            rings, _ = read_polygons(bytes.fromhex(geom_hex))
            x, y = centroid(rings)
            lat, lon = lambert93_to_wgs84(x, y)
        except Exception:
            errors += 1
            lat = lon = None
        ids.append(building_id)
        lats.append(lat)
        lons.append(lon)

    coords = pa.table({"batiment_id": ids, "latitude": lats, "longitude": lons})
    con.register("coords_arrow", coords)
    con.execute("CREATE OR REPLACE TABLE batiment_coords AS SELECT * FROM coords_arrow")
    con.unregister("coords_arrow")
    print(f"[OK] Coordonnées : {len(ids) - errors} bâtiments, {errors} erreurs")


# ---------------------------------------------------------------------------
# 2. SQL helpers (DuckDB macros)
# ---------------------------------------------------------------------------

MACROS = r"""
-- Postgres array literal  {"a","b, c"}  ->  'a | b, c'
CREATE OR REPLACE MACRO clean_list(x) AS
    nullif(regexp_replace(replace(x, '","', ' | '), '^\{|\}$|"', '', 'g'), '');

-- 'INDETERMINE' or empty means "we don't know" -> NULL
CREATE OR REPLACE MACRO clean_txt(x) AS
    CASE WHEN x IS NULL OR trim(x) IN ('', 'INDETERMINE') THEN NULL ELSE lower(trim(x)) END;

-- '0'/'1' -> false/true
CREATE OR REPLACE MACRO to_bool(x) AS TRY_CAST(x AS BOOLEAN);

-- Postgres escapes inside text: \n -> newline, \t -> tab, \\ -> \
CREATE OR REPLACE MACRO unescape_pg(x) AS
    replace(replace(replace(x, '\n', chr(10)), '\t', chr(9)), '\\', '\');

-- '2026/03/24 23:00:00' is stored in UTC -> date in French local time
CREATE OR REPLACE MACRO to_date_fr(x) AS
    TRY_CAST((TRY_STRPTIME(x, '%Y/%m/%d %H:%M:%S')
              AT TIME ZONE 'UTC' AT TIME ZONE 'Europe/Paris') AS DATE);
"""


# ---------------------------------------------------------------------------
# 3. The flat `batiment` table: one row per building
# ---------------------------------------------------------------------------

BATIMENT_SQL = r"""
CREATE OR REPLACE TABLE batiment AS
SELECT
    -- Identity & location ---------------------------------------------------
    g.batiment_groupe_id                                    AS batiment_id,
    g.code_departement_insee                                AS code_departement,
    g.code_commune_insee                                    AS code_commune,
    g.libelle_commune_insee                                 AS commune,
    g.code_iris                                             AS code_iris,
    a.libelle_adr_principale_ban                            AS adresse,
    nullif(regexp_extract(a.libelle_adr_principale_ban, '(\d{5}) ', 1), '')
                                                            AS code_postal,
    TRY_CAST(a.nb_adresse_valid_ban AS INTEGER)             AS nb_adresses,
    c.latitude,
    c.longitude,
    TRY_CAST(g.s_geom_groupe AS INTEGER)                    AS emprise_sol_m2,

    -- The building ------------------------------------------------------------
    u.usage_principal_bdnb_open                             AS usage_principal,
    TRY_CAST(f.annee_construction AS INTEGER)               AS annee_construction,
    d.periode_construction_dpe                              AS periode_construction,
    TRY_CAST(f.nb_niveau AS INTEGER)                        AS nb_niveaux,
    TRY_CAST(f.nb_log AS INTEGER)                           AS nb_logements,
    clean_txt(f.mat_mur_txt)                                AS materiau_murs,
    clean_txt(f.mat_toit_txt)                               AS materiau_toit,
    TRY_CAST(t.hauteur_mean AS INTEGER)                     AS hauteur_moyenne_m,
    TRY_CAST(t.max_hauteur AS INTEGER)                      AS hauteur_max_m,
    TRY_CAST(t.altitude_sol_mean AS INTEGER)                AS altitude_sol_m,
    clean_list(t.l_nature)                                  AS nature_bdtopo,

    -- Energy: representative DPE of the dwellings -----------------------------
    d.classe_bilan_dpe                                      AS dpe_classe,
    d.classe_emission_ges                                   AS dpe_classe_ges,
    round(TRY_CAST(d.conso_5_usages_ep_m2 AS DOUBLE), 1)    AS dpe_conso_kwhep_m2_an,
    round(TRY_CAST(d.emission_ges_5_usages_m2 AS DOUBLE), 1) AS dpe_ges_kgco2_m2_an,
    to_date_fr(d.date_etablissement_dpe)                    AS dpe_date,
    d.type_batiment_dpe                                     AS dpe_type_batiment,
    round(TRY_CAST(d.surface_habitable_logement AS DOUBLE), 1) AS dpe_surface_habitable_m2,
    d.type_energie_chauffage                                AS chauffage_energie,
    d.type_installation_chauffage                           AS chauffage_installation,
    d.type_generateur_chauffage                             AS chauffage_generateur,
    d.type_energie_ecs                                      AS eau_chaude_energie,
    d.type_ventilation                                      AS ventilation,
    d.type_vitrage                                          AS vitrage,
    d.type_isolation_mur_exterieur                          AS isolation_murs,
    d.type_isolation_plancher_bas                           AS isolation_plancher_bas,
    d.type_isolation_plancher_haut                          AS isolation_plancher_haut,
    d.materiaux_structure_mur_exterieur                     AS structure_murs_dpe,

    -- Energy: all DPE of the building (counts) --------------------------------
    TRY_CAST(s.nb_classe_bilan_dpe_a AS INTEGER) + TRY_CAST(s.nb_classe_bilan_dpe_b AS INTEGER)
      + TRY_CAST(s.nb_classe_bilan_dpe_c AS INTEGER) + TRY_CAST(s.nb_classe_bilan_dpe_d AS INTEGER)
      + TRY_CAST(s.nb_classe_bilan_dpe_e AS INTEGER) + TRY_CAST(s.nb_classe_bilan_dpe_f AS INTEGER)
      + TRY_CAST(s.nb_classe_bilan_dpe_g AS INTEGER)        AS nb_dpe_logements,
    TRY_CAST(s.nb_classe_bilan_dpe_f AS INTEGER)
      + TRY_CAST(s.nb_classe_bilan_dpe_g AS INTEGER)        AS nb_dpe_passoires_fg,

    -- Energy: tertiary DPE and district heating ------------------------------
    dt.classe_conso_energie_dpe_tertiaire                   AS dpe_tertiaire_classe,
    round(TRY_CAST(dt.conso_dpe_tertiaire_ep_m2 AS DOUBLE), 1) AS dpe_tertiaire_conso_kwhep_m2_an,
    rc.indicateur_distance_au_reseau                        AS reseau_chaleur_distance,

    -- Natural risks (Géorisques) -----------------------------------------------
    r.alea_argile                                           AS risque_argile,
    r.alea_radon                                            AS risque_radon,
    r.alea_sismique                                         AS risque_sismique,
    r.alea_debordement                                      AS risque_inondation_debordement,
    r.alea_ruissellement                                    AS risque_ruissellement,
    r.alea_submersion_marine                                AS risque_submersion_marine,

    -- Heritage & urbanism -------------------------------------------------------
    coalesce(to_bool(ur.monument_historique), false)        AS monument_historique,
    to_bool(ur.contrainte_urbanisme_ac1)                    AS perimetre_abords_mh,
    to_bool(ur.zone_plu_bati_patrimonial)                   AS zone_patrimoniale_plu,
    ur.denomination_monument_historique                     AS monument_historique_proche,
    TRY_CAST(ur.distance_monument_historique AS INTEGER)    AS distance_monument_historique_m,
    m.nom_batiment_historique_plus_proche                   AS batiment_historique_proche,
    TRY_CAST(m.distance_batiment_historique_plus_proche AS INTEGER)
                                                            AS distance_batiment_historique_m,
    q.nom_quartier                                          AS quartier_prioritaire,

    -- Co-ownership & property market -------------------------------------------
    clean_list(rn.l_nom_copro)                              AS copropriete,
    round(TRY_CAST(rn.nb_lot_tot AS DOUBLE))::INTEGER       AS copro_nb_lots,
    TRY_CAST(dv.nb_mutation AS INTEGER)                     AS dvf_nb_ventes,
    TRY_CAST(dv.prix_m2_local_median AS DOUBLE)             AS dvf_prix_m2_median,
    TRY_CAST(dv.valeur_fonciere_median AS DOUBLE)           AS dvf_valeur_fonciere_mediane,

    -- Data quality --------------------------------------------------------------
    to_bool(g.contient_fictive_geom_groupe)                 AS geometrie_fictive,
    a.fiabilite_cr_adr_niv_1                                AS fiabilite_adresse

FROM batiment_groupe g
LEFT JOIN batiment_coords                                c  ON c.batiment_id = g.batiment_groupe_id
LEFT JOIN batiment_groupe_adresse                        a  USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_synthese_propriete_usage       u  USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_ffo_bat                        f  USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_bdtopo_bat                     t  USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_dpe_representatif_logement     d  USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_dpe_statistique_logement       s  USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_dpe_tertiaire                  dt USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_indicateur_reseau_chaud_froid  rc USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_risques                        r  USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_urbanisme                      ur USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_merimee                        m  USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_qpv                            q  USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_rnc                            rn USING (batiment_groupe_id)
LEFT JOIN batiment_groupe_dvf_open_statistique           dv USING (batiment_groupe_id)
"""

DOC_SQL = r"""
CREATE OR REPLACE TABLE doc_colonne AS
SELECT
    nom_table,
    nom_colonne,
    type_sql,
    unescape_pg(description)  AS description,
    unite,
    statut
FROM metadonnees_colonne;

CREATE OR REPLACE TABLE doc_table AS
SELECT
    nom_table,
    unescape_pg(description)  AS description,
    type_table,
    statut
FROM metadonnees_table;
"""


# ---------------------------------------------------------------------------
# 4. Checks
# ---------------------------------------------------------------------------

def print_report(con):
    total, distinct = con.execute(
        "SELECT count(*), count(DISTINCT batiment_id) FROM batiment"
    ).fetchone()
    print(f"\n[OK] batiment : {total} lignes, {distinct} identifiants distincts")

    print("\nTaux de remplissage de quelques colonnes :")
    for col in ["adresse", "latitude", "usage_principal", "annee_construction",
                "nb_logements", "materiau_murs", "dpe_classe", "risque_argile",
                "dvf_prix_m2_median"]:
        pct = con.execute(f"SELECT 100.0 * count({col}) / count(*) FROM batiment").fetchone()[0]
        print(f"  {col:<22} {pct:5.1f} %")

    lat_min, lat_max, lon_min, lon_max = con.execute(
        "SELECT min(latitude), max(latitude), min(longitude), max(longitude) FROM batiment"
    ).fetchone()
    print(f"\nEmprise : lat {lat_min:.3f} -> {lat_max:.3f}, lon {lon_min:.3f} -> {lon_max:.3f}")

    print("\nExemple :")
    row = con.execute(
        "SELECT * FROM batiment WHERE batiment_id = 'bdnb-bg-2FFX-EB5X-FE2R'"
    ).fetchone()
    if row:
        names = [d[0] for d in con.description]
        for name, value in zip(names, row):
            if value is not None:
                print(f"  {name:<32} {value}")


def main():
    start = time.time()
    print(f"NETTOYAGE : {DB_PATH}")
    con = duckdb.connect(str(DB_PATH))

    build_coordinates(con)
    con.execute(MACROS)
    con.execute(BATIMENT_SQL)
    con.execute(DOC_SQL)
    print_report(con)

    con.close()
    print(f"\nTerminé en {time.time() - start:.0f} s.")


if __name__ == "__main__":
    main()
