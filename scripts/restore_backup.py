"""Unpack a Zynx backup into an empty scratch folder and check it. Exit code 0 = restored and verified.

    .\\.venv\\Scripts\\python scripts\\restore_backup.py --to C:\\Temp\\zynx-restore
    .\\.venv\\Scripts\\python scripts\\restore_backup.py --zip "%LOCALAPPDATA%\\Zynx\\backups\\zynx-backup-20261101-030000.zip" --to C:\\Temp\\zynx-restore

It never writes into the live ``data`` folder: it refuses that folder (or anything inside or around it) and any
folder that is not empty. It then runs the same audit-chain check as ``verify_audit.py`` on the copy and a
quick_check of both databases. Putting files back into ``data`` is a deliberate manual step (quit Zynx first), so
a bad backup can never overwrite a good live folder. Backups hold private data: nothing is printed from them.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import backup  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Restore a Zynx backup into an empty scratch folder and verify it.")
    ap.add_argument("--zip", help="the backup zip (default: the newest one in %%LOCALAPPDATA%%\\Zynx\\backups)")
    ap.add_argument("--to", required=True, help="a new or empty folder to unpack into (never the live data folder)")
    args = ap.parse_args(argv)

    zip_path = Path(args.zip) if args.zip else backup.newest_backup()
    if zip_path is None:
        print(f"REFUSED: no backup found in {backup.default_dest()}")
        return 2
    try:
        res = backup.restore(zip_path, Path(args.to))
    except backup.BackupError as e:
        print(f"REFUSED: {e}")
        return 2

    print(f"Restored {len(res.files)} files from {zip_path.name} into {res.target}")
    print("Audit chain: " + ("OK" if res.audit_ok else f"BAD: {res.audit_message}"))
    for name, state in res.db_checks.items():
        print(f"{name}: {state}")
    if res.ok:
        print("VERIFIED. To use it: quit Zynx, then copy the files you want from the folder above into data\\.")
        return 0
    print("NOT VERIFIED: do not copy this backup over live data.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
