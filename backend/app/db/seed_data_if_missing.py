import os

from app.config import DB_PATH, DOCS_DIR
from app.db import seed_data

if __name__ == "__main__":
    have_docs = os.path.isdir(DOCS_DIR) and any(f.endswith(".pdf") for f in os.listdir(DOCS_DIR))
    if not os.path.exists(DB_PATH) or not have_docs:
        seed_data.seed_all()
    else:
        print("Demo data present; skipping seed.")
