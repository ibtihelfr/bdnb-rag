
from pathlib import Path
import zipfile

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"

DEPARTEMENTS = [
    "75", "77", "78", "91",
    "92", "93", "94", "95"
]


def extract_department(dep):

    folder = RAW_DIR / f"dep{dep}"

    zip_files = list(folder.glob("*.zip"))

    if not zip_files:
        print(f"[ABSENT] Archive du département {dep}")
        return

    for zip_path in zip_files:

        extract_dir = folder / "extracted"
        extract_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nExtraction : {zip_path.name}")

        try:
            with zipfile.ZipFile(zip_path, "r") as archive:

                archive.extractall(extract_dir)

            print(f"[OK] Département {dep}")

        except zipfile.BadZipFile:
            print(f"[ERREUR] Archive ZIP invalide : {zip_path.name}")


def main():

    print("EXTRACTION DES DONNEES BDNB")

    for dep in DEPARTEMENTS:
        extract_department(dep)

    print("\nExtraction terminée.")


if __name__ == "__main__":
    main()
