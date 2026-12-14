"""Check the audit hash chain: prints OK or the first bad line. Exit code 0 / 1."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit  # noqa: E402

if __name__ == "__main__":
    ok, msg = audit.verify()
    print("OK" if ok else f"BAD: {msg}")
    sys.exit(0 if ok else 1)
