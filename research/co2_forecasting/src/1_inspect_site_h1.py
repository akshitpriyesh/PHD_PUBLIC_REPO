
from pathlib import Path
import pandas as pd

# Change this to the actual location of your DALTON repository
ROOT = Path("/home/akshit/2_codes_and_data/phd_research/Proj_2_co2_sensor/dalton-dataset")

print("=" * 75)
print("DALTON DATASET DIRECTORY INSPECTION")
print("=" * 75)
print(f"Repository: {ROOT.resolve()}")
print(f"Exists: {ROOT.exists()}")

if not ROOT.exists():
    raise FileNotFoundError(f"Repository not found: {ROOT}")

# 1. Inspect directory structure
print("\n[1] DIRECTORY STRUCTURE")

for path in sorted(ROOT.rglob("*")):
    if path.is_dir():
        print(f"[DIR]  {path.relative_to(ROOT)}")
    elif path.is_file() and path.suffix.lower() in {
        ".csv", ".parquet", ".json", ".xlsx", ".txt"
    }:
        print(f"[FILE] {path.relative_to(ROOT)} | {path.stat().st_size / 1e6:.2f} MB")

# 2. Find candidate Site H1 files
print("\n[2] SITE H1 FILES")

files = [
    p for p in ROOT.rglob("*")
    if p.is_file()
    and p.suffix.lower() in {".csv", ".parquet"}
    and "h1" in str(p.relative_to(ROOT)).lower()
]

print(f"Candidate files found: {len(files)}")

# 3. Inspect schemas and sample records
for file in files:
    print("\n" + "-" * 75)
    print(f"FILE: {file.relative_to(ROOT)}")
    print(f"SIZE: {file.stat().st_size / 1e6:.2f} MB")

    try:
        if file.suffix.lower() == ".csv":
            df = pd.read_csv(file, nrows=5)
        else:
            df = pd.read_parquet(file).head(5)

        print("\nCOLUMNS:")
        print(df.columns.tolist())

        print("\nDATA TYPES:")
        print(df.dtypes)

        print("\nSAMPLE:")
        print(df.to_string(index=False))

    except Exception as exc:
        print(f"Could not inspect file: {exc}")

print("\n" + "=" * 75)
print("INSPECTION COMPLETE")
print("=" * 75)
