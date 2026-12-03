from pathlib import Path
import re
import time

import duckdb

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"
TMP_DIR = PROJECT_DIR / "data" / "tmp"
DB_PATH = PROJECT_DIR / "data" / "bdnb.duckdb"

DEPARTEMENT = "91"
DUMP_PATH = RAW_DIR / f"dep{DEPARTEMENT}" / "extracted" / "pgdump" / "bdnb.sql"

# Tables we keep: everything that describes a building (one row per batiment_groupe_id,
# joined later on that key) + the BDNB documentation tables.
TABLES_TO_LOAD = {
    # The building itself
    "batiment_groupe",                               # id, commune, IRIS, footprint, geometry
    "batiment_groupe_adresse",                       # main address
    "batiment_groupe_ffo_bat",                       # year, levels, dwellings, wall/roof materials
    "batiment_groupe_synthese_propriete_usage",      # main usage (residential, tertiary...)
    "batiment_groupe_bdtopo_bat",                    # height, altitude
    # Energy
    "batiment_groupe_dpe_representatif_logement",    # representative DPE (energy label, heating...)
    "batiment_groupe_dpe_statistique_logement",      # number of DPE per class A..G
    "batiment_groupe_dpe_tertiaire",                 # DPE for offices/shops
    "batiment_groupe_indicateur_reseau_chaud_froid", # distance to district heating
    # Environment, heritage, urbanism
    "batiment_groupe_risques",                       # radon, clay, flood, seismic
    "batiment_groupe_urbanisme",                     # historic monument, protected zones
    "batiment_groupe_merimee",                       # nearest historic building
    "batiment_groupe_qpv",                           # priority neighbourhood (QPV)
    # Ownership and market
    "batiment_groupe_rnc",                           # co-ownership register
    "batiment_groupe_dvf_open_statistique",          # property sales (prices)
    # Documentation of the database itself (useful for RAG + text-to-SQL)
    "metadonnees_colonne",
    "metadonnees_table",
}

# Matches: COPY "schema"."table" ("col1", "col2", ...) FROM STDIN;
COPY_RE = re.compile(rb'^COPY "[^"]+"\."([^"]+)" \((.+)\) FROM STDIN;')


def parse_columns(raw_columns):
    """b'"col1", "col2"'  ->  ['col1', 'col2']"""
    return [name.strip('"') for name in raw_columns.decode().split(", ")]


def extract_tables(dump_path):
    """Read the dump once and write each wanted table to its own .tsv file.

    Returns {table_name: {"tsv": path, "columns": [...], "rows": n}}.
    """
    TMP_DIR.mkdir(parents=True, exist_ok=True)

    extracted = {}
    current_table = None   # name of the table whose data we are reading, or None
    row_count = 0
    out = None             # open .tsv file when the current table is wanted, else None
    pending = b""          # start of a row that continues on the next line (see below)

    with open(dump_path, "rb") as f:
        for line in f:

            if current_table is None:
                # We are OUTSIDE a data block: look for the start of one.
                match = COPY_RE.match(line)
                if match:
                    current_table = match.group(1).decode()
                    row_count = 0

                    if current_table in TABLES_TO_LOAD:
                        tsv_path = TMP_DIR / f"{current_table}.tsv"
                        extracted[current_table] = {
                            "tsv": tsv_path,
                            "columns": parse_columns(match.group(2)),
                        }
                        out = open(tsv_path, "wb")

            else:
                # We are INSIDE a data block.
                if line.startswith(b"\\."):
                    # End of the block: close the file (if any) and go back outside.
                    if out is not None:
                        out.close()
                        out = None
                        extracted[current_table]["rows"] = row_count
                        print(f"[TSV] {current_table} : {row_count} lignes")
                    current_table = None
                else:
                    # In the Postgres dump format, a line ending with a backslash
                    # means "the value contains a line break, the row continues on
                    # the next line". We glue the pieces together and write the
                    # break as the 2 characters \n (Postgres' escape for a newline),
                    # so that each row stays on ONE line in the .tsv.
                    if line.endswith(b"\\\n"):
                        pending += line[:-2] + b"\\n"
                        continue
                    line = pending + line
                    pending = b""

                    # A complete data row: count it, and copy it if the table is wanted.
                    row_count += 1
                    if out is not None:
                        out.write(line)

    return extracted


def load_table(con, table, info):
    """Load one .tsv into DuckDB as a table where every column is VARCHAR (raw layer)."""

    # {'col1': 'VARCHAR', 'col2': 'VARCHAR', ...} written as a DuckDB struct literal
    columns_sql = "{" + ", ".join(f"'{c}': 'VARCHAR'" for c in info["columns"]) + "}"

    # Pg COPY text format: tab separated, no quoting, NULL written as \N
    con.execute(f"""
        CREATE OR REPLACE TABLE {table} AS
        SELECT * FROM read_csv(
            ?,
            delim = '\t',
            header = false,
            quote = '',
            escape = '',
            nullstr = '\\N',
            columns = {columns_sql}
        )
    """, [str(info["tsv"])])

    loaded = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
    status = "OK" if loaded == info["rows"] else "ECART !"
    print(f"[{status}] {table} : {loaded} lignes dans DuckDB (attendu {info['rows']})")
    return loaded == info["rows"]


def main():
    start = time.time()

    print(f"LECTURE DU DUMP : {DUMP_PATH}")
    extracted = extract_tables(DUMP_PATH)

    missing = TABLES_TO_LOAD - extracted.keys()
    if missing:
        print(f"[ATTENTION] Tables absentes du dump : {sorted(missing)}")

    print(f"\nCHARGEMENT DANS DUCKDB : {DB_PATH}")
    con = duckdb.connect(str(DB_PATH))

    all_ok = True
    for table, info in extracted.items():
        ok = load_table(con, table, info)
        all_ok = all_ok and ok
        if ok:
            info["tsv"].unlink()   # the temporary file is no longer needed

    con.close()

    print(f"\nTerminé en {time.time() - start:.0f} s.")
    if not all_ok:
        print("[ATTENTION] Certaines tables n'ont pas le bon nombre de lignes, "
              "leur .tsv est conservé dans data/tmp pour vérification.")


if __name__ == "__main__":
    main()
