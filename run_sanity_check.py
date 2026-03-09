from pathlib import Path
import sys


def main() -> None:
    # Aggiunge la cartella 'src' al path, così possiamo importare il package locale
    project_root = Path(__file__).parent
    src_path = project_root / "src"
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    from ecg_arrhythmia.data.mitbih import (  # type: ignore[import-untyped]
        quick_database_overview,
        basic_sanity_check,
    )

    db_path = project_root / "data" / "mit-bih-arrhythmia-database-1.0.0" / "mit-bih-arrhythmia-database-1.0.0"

    # Overview veloce dei primi 5 record
    summaries = quick_database_overview(db_path, max_records=5)
    print("=== Quick overview (primi 5 record) ===")
    for s in summaries:
        print(
            f"Record {s['record']}: "
            f"has_nan={s['has_nan']}, "
            f"annotations_out_of_range={s['annotations_out_of_range']}, "
            f"n_annotations={s['n_annotations']}, "
            f"symbols={s['symbol_counts']}"
        )

    # Dettaglio su un record specifico (es. 100)
    print("\n=== Dettaglio record 100 ===")
    summary_100 = basic_sanity_check("100", db_path)
    print(summary_100)


if __name__ == "__main__":
    main()

