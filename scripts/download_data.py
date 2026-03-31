import urllib.request
import os
import zipfile
import gzip
import shutil

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

def download():
    os.makedirs(DATA_DIR, exist_ok=True)

    txt_10k = os.path.join(DATA_DIR, "web-Google_10k.txt")
    if not os.path.exists(txt_10k):
        zip_path = os.path.join(DATA_DIR, "web-Google_10k.zip")
        url = "https://hunglvosu.github.io/res/web-Google_10k.zip"
        print(f"[downloading] web-Google_10k.zip ...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(DATA_DIR)
        os.remove(zip_path)
        print(f"[done] web-Google_10k.txt")
    else:
        print(f"[skip] web-Google_10k.txt already exists")

    txt_full = os.path.join(DATA_DIR, "web-Google.txt")
    if not os.path.exists(txt_full):
        gz_path = os.path.join(DATA_DIR, "web-Google.txt.gz")
        url = "https://snap.stanford.edu/data/web-Google.txt.gz"
        print(f"[downloading] web-Google.txt.gz ...")
        urllib.request.urlretrieve(url, gz_path)
        with gzip.open(gz_path, "rb") as f_in:
            with open(txt_full, "wb") as f_out:
                shutil.copyfileobj(f_in, f_out)
        os.remove(gz_path)
        size_mb = os.path.getsize(txt_full) / (1024 * 1024)
        print(f"[done] web-Google.txt ({size_mb:.1f} MB)")
    else:
        print(f"[skip] web-Google.txt already exists")

if __name__ == "__main__":
    download()
