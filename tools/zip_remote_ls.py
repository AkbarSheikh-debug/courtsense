"""List the contents of a remote zip via HTTP Range requests (no full download)."""
import io, sys, zipfile, requests

class RangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url = url
        h = requests.head(url, allow_redirects=True, timeout=30)
        self.size = int(h.headers["Content-Length"]); self.pos = 0
        self.url = h.url
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def read(self, n=-1):
        if n < 0: n = self.size - self.pos
        end = min(self.pos + n, self.size) - 1
        if end < self.pos: return b""
        r = requests.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=60)
        r.raise_for_status(); self.pos += len(r.content); return r.content
    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d; return len(d)

z = zipfile.ZipFile(RangeFile(sys.argv[1]))
infos = z.infolist()
print("entries:", len(infos))
tot = {}
for i in infos:
    ext = i.filename.rsplit(".", 1)[-1].lower() if "." in i.filename else "(dir)"
    t = tot.setdefault(ext, [0, 0]); t[0] += 1; t[1] += i.file_size
for e, (n, s) in sorted(tot.items(), key=lambda kv: -kv[1][1]): print(f"  .{e:6s} {n:7d} files {s/1e9:7.2f} GB")
print("\nlargest / top-level:")
for i in sorted(infos, key=lambda x: -x.file_size)[:12]: print(f"  {i.file_size/1e6:10.1f} MB  {i.filename}")
