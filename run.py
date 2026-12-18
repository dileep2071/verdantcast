"""Windows-friendly local server entry point (Waitress, no debug reloader)."""
import argparse
import os
from app import app, CONFIG
from waitress import serve

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=f"Run {CONFIG['short']} locally")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", CONFIG["port"])))
    parser.add_argument("--threads", type=int, default=int(os.environ.get("THREADS", "8")))
    args = parser.parse_args()
    print(f"\n{CONFIG['short']} is starting at http://{args.host}:{args.port}")
    print("Synthetic educational demo · Press Ctrl+C to stop · Data stays on this computer\n")
    serve(app, host=args.host, port=args.port, threads=args.threads)
