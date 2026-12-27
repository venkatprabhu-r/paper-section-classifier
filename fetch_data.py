"""Fetch the public v1.0 archive only. Training and demos work without networking."""
import hashlib
from pathlib import Path
import urllib.request

URL = "https://zenodo.org/records/17610205/files/CoDiet-Gold-public.zip?download=1"
SHA256 = "7f78355c42c6ce45f6ef575921477dda092052520a0495e55452c01bdfdbfa58"
PATH = Path(__file__).resolve().parent / "data" / "CoDiet-Gold-public.zip"


def main():
    if PATH.exists():
        data = PATH.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read(16 * 1024 * 1024)
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("Expected the v1.0 450-paper archive. Check DATA.md before continuing.")
    if not PATH.exists():
        PATH.parent.mkdir(exist_ok=True)
        with PATH.open("xb") as output:
            output.write(data)
    print(f"Verified {PATH.name}. Pass --data data/{PATH.name} to train.py.")


if __name__ == "__main__":
    main()
