"""Print SHA-256 hashes for all tracked working files except the manifest itself."""
from hashlib import file_digest
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parent
if not (root / ".git").exists():
    raise SystemExit("Run git init and git add first.")
paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=root).split(b"\0")
for raw in sorted(set(paths) - {b"", b"SHA256SUMS"}):
    name = raw.decode("utf-8")
    if any(c in name for c in "\r\n\\"):
        raise SystemExit("Use simple paths without line breaks or backslashes.")
    path = root / name
    if not path.is_file() or path.is_symlink():
        raise SystemExit("Expected a regular file: " + name)
    with path.open("rb") as stream:
        print(file_digest(stream, "sha256").hexdigest(), "  ", name, sep="")
