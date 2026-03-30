from pathlib import Path
import sys


def main() -> None:
    # Add 'src' so we can import the local package
    project_root = Path(__file__).parent
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from ecg_arrhythmia.data.mitbih import (  # type: ignore[import-untyped]
        list_records,
        quick_database_overview,
    )

    db_path = project_root / "data" / "mit-bih-arrhythmia-database-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"

    # 1) Full overview on all records (record-level checks)
    all_records = list_records(db_path)
    summaries = quick_database_overview(db_path, max_records=None)

    print("=== MIT-BIH Database Overview (all records) ===")
    print(f"Total records listed in RECORDS: {len(all_records)}")

    total_annotations = sum(int(s["n_annotations"]) for s in summaries)
    records_with_nan = [s["record"] for s in summaries if bool(s["has_nan"])]
    records_out_of_range = [s["record"] for s in summaries if bool(s["annotations_out_of_range"])]
    fs_values = sorted({float(s["fs"]) for s in summaries if s["fs"] is not None})
    n_channels_values = sorted({int(s["n_channels"]) for s in summaries})

    print(f"Total beat annotations across all records: {total_annotations}")
    print(f"Sampling frequency values found: {fs_values}")
    print(f"Number of channels values found: {n_channels_values}")
    print(f"Records with NaN samples: {records_with_nan if records_with_nan else 'None'}")
    print(
        "Records with out-of-range annotation indices: "
        f"{records_out_of_range if records_out_of_range else 'None'}"
    )


if __name__ == "__main__":
    main()

