
from pathlib import Path
import zipfile

PROJECT_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_DIR / "data" / "raw"

DEPARTEMENTS = [
    "75", "77", "78", "91",
    "92", "93", "94", "95"
]


def inspect_department(dep):

    folder = RAW_DIR / f"dep{dep}" / "extracted"

    print("\n" + "=" * 55)
    print(f"DEPARTEMENT {dep}")
    print("=" * 55)

    if not folder.exists():
        print("[ABSENT] Dossier extracted")
        return

    files = list(folder.rglob("*"))

    for file in files:

        if file.is_file():

            size_mb = file.stat().st_size / (1024 * 1024)

            print(f"{file.name}")
            print(f"  Extension : {file.suffix}")
            print(f"  Taille    : {size_mb:.2f} Mo")

            if file.suffix.lower() in [".dump", ".backup"]:
                print("  Type potentiel : sauvegarde PostgreSQL")

            elif file.suffix.lower() == ".sql":
                print("  Type potentiel : script SQL")


def main():

    print("INSPECTION DES DONNEES BDNB")

    for dep in DEPARTEMENTS:
        inspect_department(dep)

    print("\nInspection terminée.")


if __name__ == "__main__":
    main()