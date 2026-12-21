"""Download CIFAR-10-C (Hendrycks and Dietterich, 2019) into data/cifar10c_download/.

The archive is about 2.9 GB. Usage: python scripts/get_cifar10c.py
"""
import tarfile
import urllib.request
from pathlib import Path

URL = "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "cifar10c_download"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    tar_path = OUT / "CIFAR-10-C.tar"
    if not tar_path.exists():
        print(f"downloading {URL}")
        urllib.request.urlretrieve(URL, tar_path)
    with tarfile.open(tar_path) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and m.name.endswith(".npy")]
        tf.extractall(OUT, members=members, filter="data")
    print(f"extracted {len(members)} files to {OUT / 'CIFAR-10-C'}")


if __name__ == "__main__":
    main()
