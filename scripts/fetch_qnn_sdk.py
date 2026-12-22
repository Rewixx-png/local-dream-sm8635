#!/usr/bin/env python3
"""Fetch only the required QNN SDK 2.51.0.260929 files via HTTP Range requests.

Downloads ~198 MiB (303 files: QNN headers, SampleApp, notices, and HTP runtime/skel
libraries for v68..v85) instead of the full 3 GiB archive.
"""

import io
import os
import struct
import sys
import urllib.request
import zipfile

QNN_URL = "https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.0.260929/v2.51.0.260929.zip"
QNN_PREFIX = "qairt/2.51.0.260929/"
ARCHES = ("68", "69", "73", "75", "79", "81", "85")


def wanted(rel: str) -> bool:
    if rel in ("LICENSE.pdf", "NOTICE.txt", "QNN_NOTICE.txt"):
        return True
    if rel.startswith("include/QNN/") or rel.startswith("examples/QNN/SampleApp/SampleApp/"):
        return True
    if rel in ("lib/aarch64-android/libQnnHtp.so", "lib/aarch64-android/libQnnSystem.so"):
        return True
    for a in ARCHES:
        if rel in (
            f"lib/aarch64-android/libQnnHtpV{a}Stub.so",
            f"lib/hexagon-v{a}/unsigned/libQnnHtpV{a}.so",
            f"lib/hexagon-v{a}/unsigned/libQnnHtpV{a}Skel.so",
        ):
            return True
    return False


class RangeFile(io.RawIOBase):
    def __init__(self, url: str):
        self.url = url
        req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            cr = resp.headers["Content-Range"]
            self.length = int(cr.split("/")[-1])
        self.pos = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.length + offset
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.length:
            return b""
        if n is None or n < 0:
            end = self.length - 1
        else:
            end = min(self.pos + n - 1, self.length - 1)
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = resp.read()
        self.pos += len(data)
        return data

    def readinto(self, b) -> int:
        data = self.read(len(b))
        b[: len(data)] = data
        return len(data)


def main() -> int:
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <output_dir>", file=sys.stderr)
        return 2
    out_dir = sys.argv[1]
    os.makedirs(out_dir, exist_ok=True)
    stamp = os.path.join(out_dir, ".qnn_2_51_complete")
    if os.path.isfile(stamp):
        print(f"QNN SDK already staged at {out_dir}")
        return 0

    print("Reading QNN 2.51.0.260929 central directory via HTTP Range...")
    rf = io.BufferedReader(RangeFile(QNN_URL), buffer_size=1024 * 1024)
    count = 0
    total_bytes = 0
    with zipfile.ZipFile(rf, "r") as zf:
        for info in zf.infolist():
            if info.is_dir() or not info.filename.startswith(QNN_PREFIX):
                continue
            rel = info.filename[len(QNN_PREFIX) :]
            if not wanted(rel):
                continue
            dst = os.path.join(out_dir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with zf.open(info, "r") as src, open(dst, "wb") as out:
                while True:
                    chunk = src.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    total_bytes += len(chunk)
            count += 1
    with open(stamp, "w") as f:
        f.write(f"files={count}\nbytes={total_bytes}\n")
    print(f"Extracted {count} QNN files ({total_bytes / (1024 * 1024):.1f} MiB) to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
