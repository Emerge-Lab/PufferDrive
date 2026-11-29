"""Print the header of a self-contained replay HTML (frames, agents, ego id) by decoding its payload like the page does."""
import base64
import json
import re
import struct
import sys
import zlib


def header(path):
    text = open(path).read()
    chunks = re.findall(r'<script type="application/octet-stream" class="payload-chunk">(.*?)</script>', text, re.S)
    raw = zlib.decompress(b"".join(base64.b64decode(c.strip()) for c in chunks))
    header_len = struct.unpack_from("<I", raw, 0)[0]
    return json.loads(raw[4:4 + header_len])


if __name__ == "__main__":
    for path in sys.argv[1:]:
        h = header(path)
        print(path.split("/")[-1], {k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 120 else f"<{type(v).__name__} {len(v)}>") for k, v in h.items()})
