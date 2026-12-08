"""Entrypoint pintas untuk menjalankan server aplikasi skrining malaria.

Penggunaan:
    python run.py
atau:
    python -m app.server
"""
import os

from app.server import create_app

if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", 8000))
    print(f"Menjalankan server di http://{host}:{port} ...")
    create_app().run(host=host, port=port, threaded=True)

