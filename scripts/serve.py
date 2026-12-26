"""Run the hand-tracking web app on this PC.

    python scripts/serve.py

Browsers only allow webcam access on secure pages, and http://localhost counts
as one. Opening index.html by double-clicking it will not work.
Uses only Python's standard library. Press Ctrl+C to stop.
"""
import webbrowser
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WEB_FOLDER = Path(__file__).resolve().parent.parent / "src" / "web"
PORT = 8000


class Handler(SimpleHTTPRequestHandler):
    # Some Windows PCs label .js files as plain text, and browsers then refuse to run them.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # a refresh always shows your latest edit
        super().end_headers()


if __name__ == "__main__":
    url = f"http://localhost:{PORT}"
    # 127.0.0.1 means other devices on your network can't open it.
    with ThreadingHTTPServer(("127.0.0.1", PORT), partial(Handler, directory=str(WEB_FOLDER))) as server:
        print(f"Hand tracking is running at {url}  (Ctrl+C to stop)")
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped.")
