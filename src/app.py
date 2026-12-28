"""Entry point alias so `python src/app.py` launches the unified Gradio app (`app.py`)."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import build_app

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Team 6 Gradio App")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link")
    parser.add_argument("--port", type=int, default=7860, help="Local server port")
    args = parser.parse_args()
    build_app().launch(share=args.share, server_port=args.port)
