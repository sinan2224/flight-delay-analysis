"""Download and unzip the latest 12 monthly BTS On-Time Performance files."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
import zipfile

import requests

PREZIP_URL = "https://transtats.bts.gov/PREZIP/"
FILE_REGEX = re.compile(
    r'href="([^"]*On_Time_Reporting_Carrier_On_Time_Performance_1987_present_(\d{4})_(\d{1,2})\.zip)"',
    re.IGNORECASE,
)
NUM_MONTHS = 12
MAX_WORKERS = 6  # Download multiple months in parallel because BTS caps per-connection speed

# Project root is one level up from src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def fetch_latest_months(num_months: int = NUM_MONTHS) -> list[tuple[int, int, str]]:
    """Return the most recent (year, month, filename) tuples from BTS PREZIP."""
    response = requests.get(
        PREZIP_URL,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()

    matches = {}
    for _, year_str, month_str in FILE_REGEX.findall(response.text):
        year, month = int(year_str), int(month_str)
        filename = f"On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip"
        matches[(year, month)] = filename

    # Sort chronologically and take the most recent 12 complete months
    sorted_months = sorted(matches.items(), key=lambda item: item[0])
    return [(year, month, fname) for (year, month), fname in sorted_months[-num_months:]]


def download_and_extract(year: int, month: int, filename: str, raw_dir: Path) -> str:
    """Download one monthly ZIP file, extract its CSV into data/raw/, and remove the ZIP."""
    # Skip download if a CSV for this year and month already exists
    existing_csv = list(raw_dir.glob(f"*_{year}_{month}.csv"))
    if existing_csv:
        return f"[SKIP] {year}-{month:02d} already exists: {existing_csv[0].name}"

    url = PREZIP_URL + filename
    zip_path = raw_dir / filename
    print(f"[DOWN] {year}-{month:02d} -> {url}", flush=True)

    # Use a fresh session per thread with small chunks so downloads do not stall
    session = requests.Session()
    session.headers.update({"User-Agent": "Mozilla/5.0"})
    with session.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        with open(zip_path, "wb") as out:
            for chunk in response.iter_content(chunk_size=65536):
                if chunk:
                    out.write(chunk)

    # Extract only CSV files (skipping readme.html bundled in BTS zips)
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            if member.lower().endswith(".csv"):
                zf.extract(member, raw_dir)
                extracted.append(member)

    # Remove the ZIP archive to save disk space
    zip_path.unlink(missing_ok=True)
    return f"[OK]   {year}-{month:02d} extracted: {', '.join(extracted)}"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Checking available files at {PREZIP_URL} ...", flush=True)
    try:
        latest_files = fetch_latest_months(NUM_MONTHS)
    except requests.RequestException as exc:
        print(f"\nERROR: Could not read {PREZIP_URL}: {exc}")
        print(
            "Manual fallback: Visit https://transtats.bts.gov/PREZIP/ in your browser, "
            "download the latest 12 'On_Time_Reporting_Carrier_On_Time_Performance_1987_present_YYYY_M.zip' "
            f"files, and unzip the CSVs into:\n  {RAW_DIR}"
        )
        raise SystemExit(1)

    if not latest_files:
        print("ERROR: No matching monthly ZIP files were found on the BTS PREZIP page.")
        raise SystemExit(1)

    print(f"\nMost recent {len(latest_files)} complete months available:", flush=True)
    for year, month, fname in latest_files:
        print(f"  - {year}-{month:02d}: {fname}", flush=True)

    print(f"\nStarting downloads ({MAX_WORKERS} parallel workers)...", flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_map = {
            executor.submit(download_and_extract, year, month, fname, RAW_DIR): (year, month, fname)
            for year, month, fname in latest_files
        }
        for future in as_completed(future_map):
            year, month, fname = future_map[future]
            try:
                print(future.result(), flush=True)
            except (requests.RequestException, zipfile.BadZipFile, OSError) as exc:
                print(f"[FAIL] {year}-{month:02d} ({fname}): {exc}", flush=True)
                failed.append((year, month, PREZIP_URL + fname))

    if failed:
        print("\nSome downloads failed. Please download them manually and unzip the CSVs into:")
        print(f"  {RAW_DIR}")
        for year, month, url in sorted(failed):
            print(f"  - {year}-{month:02d}: {url}")
        raise SystemExit(1)

    print(f"\nDone! All {len(latest_files)} monthly CSV files are ready in {RAW_DIR}", flush=True)


if __name__ == "__main__":
    main()
