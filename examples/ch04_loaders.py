"""Section 4.1: load a folder and a web page lazily, under one metadata contract."""

from __future__ import annotations

import os
import contextlib
import functools
import threading
from collections.abc import Iterator
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agentbook.ingest import iter_documents

DATA = Path(os.path.relpath(Path(__file__).parent / "data"))  # examples/data from the repo root


@contextlib.contextmanager
def serve(folder: Path) -> Iterator[str]:
    """Serve `folder` on a free local port, standing in for a public web page."""

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()


if __name__ == "__main__":
    with serve(DATA) as base:
        docs = iter_documents([DATA, f"{base}/status.html"])
        print(type(docs).__name__, "- nothing has been read yet")
        for doc in docs:
            meta = doc.metadata
            where = Path(meta["source"]).name if meta["kind"] != "html" else "status.html (web)"
            page = f"p{meta['page']}" if "page" in meta else "  "
            print(f"{meta['kind']:<9}{where:<26}{page:<4}{len(doc.page_content):>5} chars  {meta['doc_id']}")
        print(sorted(meta))
        print(doc.page_content.splitlines()[:4])
