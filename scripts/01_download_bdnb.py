
from pathlib import Path
import requests
import zipfile

# Chemin racine du projet
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Dossier de stockage
RAW_DIR = PROJECT_DIR / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Millésime BDNB
BASE_URL = (
    "https://open-data.s3.fr-par.scw.cloud/"
    "bdnb_millesime_2026-02-b/"
)

# Départements Île-de-France
DEPARTEMENTS = [
    "75", "77", "78", "91",
    "92", "93", "94", "95"
]


def download_file(dep):

    folder_name = f"millesime_2026-02-b_dep{dep}"

    filename = (
        f"open_data_millesime_2026-02-b_"
        f"dep{dep}_pgdump.zip"
    )

    url = f"{BASE_URL}{folder_name}/{filename}"

    destination_folder = RAW_DIR / f"dep{dep}"
    destination_folder.mkdir(parents=True, exist_ok=True)

    destination = destination_folder / filename
    temporary = destination.with_suffix(".part")

    if destination.exists():
        if zipfile.is_zipfile(destination):
            print(f"[DEJA TELECHARGE] Departement {dep}")
            return

        print(f"[ARCHIVE INVALIDE] Departement {dep}")
        destination.unlink()

    print(f"\nTéléchargement du département {dep}...")

    try:
        with requests.get(
            url,
            stream=True,
            timeout=(30, 180)
        ) as response:

            response.raise_for_status()

            total = int(
                response.headers.get("content-length", 0)
            )

            downloaded = 0

            with open(temporary, "wb") as file:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):
                    if chunk:
                        file.write(chunk)
                        downloaded += len(chunk)

                        if total:
                            percent = downloaded / total * 100
                            print(
                                f"\rProgression : {percent:.1f}%",
                                end=""
                            )

        if not zipfile.is_zipfile(temporary):
            raise ValueError("Le fichier reçu n'est pas un ZIP valide.")

        with zipfile.ZipFile(temporary) as archive:
            bad_file = archive.testzip()

            if bad_file:
                raise ValueError(f"Archive endommagée : {bad_file}")

        temporary.replace(destination)

        size_mb = destination.stat().st_size / (1024 * 1024)

        print(f"\n[OK] Département {dep} : {size_mb:.2f} Mo")

    except Exception as error:

        print(f"\n[ERREUR] Département {dep} : {error}")

        if temporary.exists():
            temporary.unlink()


def main():

    print("====================================")
    print("     TELECHARGEMENT BDNB")
    print("     Millesime 2026-02-b")
    print("     Format PostgreSQL PGDUMP")
    print("====================================")

    for dep in DEPARTEMENTS:
        download_file(dep)

    print("\nTéléchargement terminé.")
    print("Vérifie les archives dans data/raw/")


if __name__ == "__main__":
    main()
