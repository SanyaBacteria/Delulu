"""Download MIT-BIH Arrhythmia Database from PhysioNet."""

import os
import wfdb
from config import DATA_DIR, DS1_RECORDS, DS2_RECORDS, EXCLUDED_RECORDS


def get_all_records():
    """Get list of all MIT-BIH record IDs (excluding pacemaker records)."""
    all_records = sorted(set(DS1_RECORDS + DS2_RECORDS))
    return [r for r in all_records if r not in EXCLUDED_RECORDS]


def download_mitbih():
    """Download all MIT-BIH records via wfdb."""
    records = get_all_records()
    print(f"Downloading {len(records)} MIT-BIH records to {DATA_DIR}")

    for i, rid in enumerate(records):
        record_path = os.path.join(DATA_DIR, rid)
        if os.path.exists(record_path + ".hea"):
            print(f"  [{i+1}/{len(records)}] {rid} - already exists, skipping")
            continue

        print(f"  [{i+1}/{len(records)}] Downloading record {rid}...")
        wfdb.dl_database("mitdb", dl_dir=DATA_DIR, records=[rid])

    print("Download complete.")


if __name__ == "__main__":
    download_mitbih()
