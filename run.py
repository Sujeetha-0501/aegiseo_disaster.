"""CLI entry point for the Agentic Disaster Assessment & Response web app."""

from __future__ import annotations

import argparse

from app.server import run_server


def main() -> None:
    """Parse CLI arguments and start the web server."""
    parser = argparse.ArgumentParser(
        description="Agentic AI-Powered Disaster Assessment & Response Web Application"
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
