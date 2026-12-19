"""Download the three FD001 files of NASA's C-MAPSS dataset into data/.

The files come from a public GitHub copy. Each one is checked against a known
fingerprint (SHA-256), so a changed or half-downloaded file is rejected.
Official source: https://data.nasa.gov/docs/legacy/CMAPSSData.zip
If this script fails, download that zip and copy the three files into data/.
"""
import hashlib
from pathlib import Path
from urllib.request import urlopen

BASE_URL = (
    "https://raw.githubusercontent.com/hankroark/"
    "Turbofan-Engine-Degradation/master/CMAPSSData/"
)
FILES = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
}
DATA_DIR = Path(__file__).parent / "data"


def main():
    DATA_DIR.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        print(f"Downloading {name} ...")
        content = urlopen(BASE_URL + name, timeout=60).read()
        if hashlib.sha256(content).hexdigest() != expected:
            raise SystemExit(f"{name} does not match the expected file. Stopping.")
        (DATA_DIR / name).write_bytes(content)
    print("Done. Files are in", DATA_DIR)


if __name__ == "__main__":
    main()
