"""Serve /scratch/ag11023/og3_maplets_gallery on localhost under an unguessable /<token>/ prefix (shared login node)."""

import functools
import http.server
import os
import re
import sys

ROOT = "/scratch/ag11023/og3_maplets_gallery"
PORT = int(sys.argv[1])
TOKEN = sys.argv[2]


class TokenHandler(http.server.SimpleHTTPRequestHandler):
    def _strip_token(self):
        prefix = f"/{TOKEN}/"
        if not self.path.startswith(prefix):
            self.send_error(404)
            return False
        self.path = "/" + self.path[len(prefix):]
        return True

    def do_GET(self):
        if self._strip_token():
            super().do_GET()

    def do_HEAD(self):
        if self._strip_token():
            super().do_HEAD()

    def send_head(self):
        """Byte ranges (206), which Safari needs to play the <video> elements."""
        self.range_length = None
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
        path = self.translate_path(self.path)
        if match is None or match.groups() == ("", "") or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        first, last = match.groups()
        start = max(size - int(last), 0) if first == "" else int(first)
        end = size - 1 if first == "" or last == "" else min(int(last), size - 1)
        if start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return None
        source = open(path, "rb")
        source.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.end_headers()
        self.range_length = end - start + 1
        return source

    def copyfile(self, source, outputfile):
        if self.range_length is None:
            return super().copyfile(source, outputfile)
        remaining = self.range_length
        while remaining > 0:
            chunk = source.read(min(1 << 16, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)

    def list_directory(self, path):
        self.send_error(404)
        return None

    def log_message(self, format, *args):
        pass


handler = functools.partial(TokenHandler, directory=ROOT)
server = http.server.ThreadingHTTPServer(("127.0.0.1", PORT), handler)
print(f"serving http://localhost:{PORT}/{TOKEN}/index.html", flush=True)
server.serve_forever()
