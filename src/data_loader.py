import glob, os

def load_txt_files(folder="data"):
    docs = []
    for path in glob.glob(os.path.join(folder, "*.txt")):
        with open(path, "r", encoding="utf-8") as f:
            text = f.read().strip()
        docs.append({
            "id": os.path.basename(path),
            "text": text
        })
    return docs
