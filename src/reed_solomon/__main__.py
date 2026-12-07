"""Run the HTTP service with python -m reed_solomon."""

from argparse import ArgumentParser

import uvicorn

from .service import app


def main() -> None:
    parser = ArgumentParser(description="Run the Reed–Solomon HTTP service.")
    parser.add_argument("--host", default="127.0.0.1", help="interface to bind (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default: 8000)")
    args = parser.parse_args()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
