"""CAFF (.cmo3) container reader — random access edition.

A .cmo3 file is a CAFF archive:

  offset 0   : b"CAFF"
  offset 14  : i32 BE      XOR key (applied to metadata values and payload bytes)
  offset 54  : entry table (every value XOR-encoded with the key)
                 entry_count : encoded i32
                 per entry   : path, tag, position(i64), size(i32),
                               enabled(u8), compression(u8), 8 skipped bytes
  payload    : bytes[position:position+size] XOR key, then optional deflate

Reading every payload of a 200 MB project is wasteful, so this module keeps the
entry table only and decodes entries on demand.

Format ported from moc2cmo (MIT) — https://github.com/fibunacci/moc2cmo
"""

from __future__ import annotations

import io
import struct
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

HEADER_SIZE = 54
MAGIC = b"CAFF"
COMPRESSION_RAW = 16
COMPRESSION_FAST = 33


class CaffError(Exception):
    pass


def _to_signed(value: int, bits: int) -> int:
    return value - (1 << bits) if value >= 1 << (bits - 1) else value


def _int64_mask(key: int) -> int:
    k = key & 0xFFFFFFFF
    if key < 0:
        return ((0xFFFFFFFF << 32) | k) & 0xFFFFFFFFFFFFFFFF
    return ((k << 32) | k) & 0xFFFFFFFFFFFFFFFF


class _MetaReader:
    def __init__(self, data: bytes, position: int, key: int) -> None:
        self.data = data
        self.position = position
        self.key = key

    def _raw(self, count: int) -> bytes:
        end = self.position + count
        if end > len(self.data):
            raise CaffError(f"metadata truncated at 0x{self.position:x}")
        chunk = self.data[self.position:end]
        self.position = end
        return chunk

    def byte(self) -> int:
        return self._raw(1)[0] ^ (self.key & 0xFF)

    def i32(self) -> int:
        return _to_signed(int.from_bytes(self._raw(4), "big") ^ (self.key & 0xFFFFFFFF), 32)

    def i64(self) -> int:
        return _to_signed(int.from_bytes(self._raw(8), "big") ^ _int64_mask(self.key), 64)

    def varint(self) -> int:
        value = 0
        for _ in range(4):
            b = self.byte()
            value = (value << 7) | (b & 0x7F)
            if b & 0x80 == 0:
                return value
        raise CaffError("varint too long")

    def string(self) -> str:
        raw = self._raw(self.varint())
        return bytes(b ^ (self.key & 0xFF) for b in raw).decode("utf-8")

    def skip(self, count: int) -> None:
        self._raw(count)


@dataclass(frozen=True)
class EntryMeta:
    path: str
    tag: str
    position: int
    size: int
    enabled: int
    compression: int


class Archive:
    """Random-access reader for one .cmo3."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.data = self.path.read_bytes()
        if self.data[:4] != MAGIC:
            raise CaffError("missing CAFF signature")
        self.key = _to_signed(int.from_bytes(self.data[14:18], "big"), 32)
        # bytes.translate runs at C speed: one entry of 200 MB costs ~0.2 s.
        self._table = bytes((b ^ (self.key & 0xFF)) & 0xFF for b in range(256))
        self.entries = self._read_table()
        self._by_path = {}
        for meta in self.entries:
            self._by_path.setdefault(meta.path, meta)

    def _read_table(self) -> list[EntryMeta]:
        reader = _MetaReader(self.data, HEADER_SIZE, self.key)
        count = reader.i32()
        if count < 0 or count > (len(self.data) - HEADER_SIZE) // 24:
            raise CaffError(f"implausible entry count {count}")
        entries = []
        for _ in range(count):
            path = reader.string()
            tag = reader.string()
            position = reader.i64()
            size = reader.i32()
            enabled = reader.byte()
            compression = reader.byte()
            reader.skip(8)
            if position < 0 or size < 0 or position + size > len(self.data):
                raise CaffError(f"entry {path!r} out of range")
            entries.append(EntryMeta(path, tag, position, size, enabled, compression))
        return entries

    def find(self, path: str) -> EntryMeta | None:
        return self._by_path.get(path)

    def decode(self, meta: EntryMeta) -> bytes:
        stored = self.data[meta.position:meta.position + meta.size].translate(self._table)
        if meta.compression == COMPRESSION_RAW:
            return stored
        if meta.compression == COMPRESSION_FAST:
            return _inflate(stored)
        raise CaffError(f"unsupported compression {meta.compression} on {meta.path!r}")

    def read(self, path: str) -> bytes:
        meta = self.find(path)
        if meta is None:
            raise KeyError(path)
        return self.decode(meta)

    def names(self) -> list[str]:
        return [m.path for m in self.entries]


def _inflate(stored: bytes) -> bytes:
    try:
        with zipfile.ZipFile(io.BytesIO(stored)) as archive:
            return archive.read("contents")
    except (zipfile.BadZipFile, KeyError):
        pass
    if len(stored) < 16 or stored[-16:-12] != b"PK\x07\x08":
        raise CaffError("fast entry is neither a zip nor a streaming zip")
    compressed = struct.unpack("<I", stored[-8:-4])[0]
    uncompressed = struct.unpack("<I", stored[-4:])[0]
    if stored[:4] != b"PK\x03\x04":
        raise CaffError("streaming zip local header missing")
    name_len = struct.unpack("<H", stored[26:28])[0]
    extra_len = struct.unpack("<H", stored[28:30])[0]
    start = 30 + name_len + extra_len
    if stored[30:30 + name_len] != b"contents":
        raise CaffError("unexpected streaming zip entry")
    out = zlib.decompress(stored[start:start + compressed], -15)
    if len(out) != uncompressed:
        raise CaffError("streaming zip size mismatch")
    return out


# --- compatibility helpers (older scripts) ---------------------------------

Entry = EntryMeta
read_archive = lambda path: [Archive(path).decode(m) for m in Archive(path).entries]  # noqa: E731