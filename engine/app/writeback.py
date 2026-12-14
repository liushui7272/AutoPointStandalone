"""Write ArtMesh edits back into a .cmo3 file.

Two responsibilities:

1. `apply_edits_to_xml` — rewrite the `point` / `edge` / `indices` arrays of the
   chosen `<CArtMeshSource>` definitions inside main.xml.
2. `repack_archive` — rebuild the CAFF container with the new main.xml, keeping
   every other entry byte-identical.

The CAFF layout (verified against Cubism 5 projects; see caff.py):

    header       0..54      magic "CAFF", key at 14
    entry table  54..N      XOR-encoded, metadata only
    payloads     50531..    XOR-encoded, one blob per entry

When an entry changes size we cannot patch in place, so we rebuild a complete
new file: same key, same header, new table, payloads re-emitted in the original
order.  Compression is preserved for every entry we do not touch by copying the
already-decoded bytes and re-encoding them with the same method.
"""

from __future__ import annotations

import io
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import xml.etree.ElementTree as ET

import numpy as np

from caff import Archive, CaffError, COMPRESSION_FAST, COMPRESSION_RAW, HEADER_SIZE, EntryMeta


@dataclass
class MeshEdit:
    """A requested change to one ArtMesh definition.

    When topology changes, `uvs` MUST be supplied alongside `points`: the uv
    array is per-vertex, so a subdivided mesh needs an interpolated uv for every
    new vertex, otherwise `<count>` and the point array disagree and the mesh is
    rejected by Cubism.
    """
    mesh_id: str
    points: np.ndarray | None = None
    triangles: np.ndarray | None = None
    edges: np.ndarray | None = None
    uvs: np.ndarray | None = None


def _format_floats(values: np.ndarray) -> str:
    """Match Cubism's float formatting closely enough to survive a round trip."""
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    return " ".join(repr(float(v)) for v in flat)


def _format_ints(values: np.ndarray) -> str:
    return " ".join(str(int(v)) for v in np.asarray(values).reshape(-1))


def _text_of(parent: ET.Element, tag: str, name: str) -> ET.Element | None:
    for c in parent:
        if c.tag == tag and c.get("xs.n") == name:
            return c
    return None


def apply_edits_to_xml(xml_bytes: bytes, edits: list[MeshEdit]) -> tuple[bytes, int]:
    """Return (new main.xml bytes, number of definitions actually changed).

    `count` on every array holds the number of SCALARS (not elements):
    `float-array count="140"` is 70 vertices, `int-array count="273"` is 91
    triangles.  Every edit must refresh it, otherwise Cubism (and our own
    parser) sees a size mismatch and drops the mesh.
    """
    root = ET.fromstring(xml_bytes)

    by_id: dict[str, ET.Element] = {}
    for el in root.iter():
        ident = el.get("xs.id")
        if ident and ident not in by_id:
            by_id[ident] = el

    changed = 0
    for edit in edits:
        node = by_id.get(edit.mesh_id)
        if node is None:
            raise KeyError(f"mesh {edit.mesh_id!r} not found in main.xml")
        if node.tag != "CArtMeshSource":
            raise ValueError(f"{edit.mesh_id!r} is a <{node.tag}>, not a CArtMeshSource")

        edited = False
        if edit.points is not None:
            scaled = _format_floats(edit.points)
            nverts = len(edit.points)
            # the mesh payload, the editable-mesh copy, and every keyform must
            # all agree; Cubism reads the keyform to render, the point array to
            # edit, and complains loudly when they differ in length.
            targets = []
            el = _text_of(node, "float-array", "positions")
            if el is not None:
                targets.append(el)
            for holder in node.iter("GEditableMesh2"):
                el = _text_of(holder, "float-array", "point")
                if el is not None:
                    targets.append(el)
                # pointUid / pointPriority are per-vertex: rebuild them too or
                # the editor will pair ids with the wrong vertices.
                uid = _text_of(holder, "int-array", "pointUid")
                if uid is not None:
                    uid.text = _format_ints(np.arange(1, nverts + 1, dtype=np.int64))
                    uid.set("count", str(nverts))
                prio = _text_of(holder, "byte-array", "pointPriority")
                if prio is not None:
                    prio.text = " ".join(["0"] * nverts)
                    prio.set("count", str(nverts))
            for keyform in node.iter("CArtMeshForm"):
                el = _text_of(keyform, "float-array", "positions")
                if el is not None:
                    targets.append(el)
            for el in targets:
                el.text = scaled
                el.set("count", str(nverts * 2))
                edited = True

        if edit.triangles is not None:
            el = _text_of(node, "int-array", "indices")
            if el is not None:
                el.text = _format_ints(edit.triangles)
                el.set("count", str(len(edit.triangles) * 3))
                edited = True

        if edit.uvs is not None:
            el = _text_of(node, "float-array", "uvs")
            if el is not None:
                el.text = _format_floats(edit.uvs)
                el.set("count", str(len(edit.uvs) * 2))
                edited = True

        if edit.edges is not None:
            for holder in node.iter("GEditableMesh2"):
                for tag in ("short-array", "int-array"):
                    el = _text_of(holder, tag, "edge")
                    if el is not None:
                        el.text = _format_ints(edit.edges)
                        el.set("count", str(len(edit.edges) * 2))
                        edited = True
                # edgePriority is per-edge
                ep = _text_of(holder, "byte-array", "edgePriority")
                if ep is not None:
                    ep.text = " ".join(["0"] * len(edit.edges))
                    ep.set("count", str(len(edit.edges)))

        if edited:
            changed += 1

    # keep the original declaration so Cubism does not complain
    body = ET.tostring(root, encoding="unicode")
    header = '<?xml version="1.0" encoding="UTF-8"?>\n'
    if body.startswith("<?xml"):
        body = body.split("?>", 1)[1].lstrip()
    new_bytes = (header + body).encode("utf-8")
    return new_bytes, changed


# --------------------------------------------------------------------------- #
# CAFF writing
# --------------------------------------------------------------------------- #

def _xor(data: bytes, key: int) -> bytes:
    table = bytes((b ^ (key & 0xFF)) & 0xFF for b in range(256))
    return data.translate(table)


def _encode_meta_string(text: str, key: int) -> bytes:
    raw = text.encode("utf-8")
    if len(raw) >= 128:
        raise CaffError(f"metadata string too long for single-byte varint: {len(raw)}")
    return bytes([(len(raw) ^ (key & 0xFF)) & 0xFF]) + _xor(raw, key)


def _encode_i32(value: int, key: int) -> bytes:
    return struct.pack(">I", (value & 0xFFFFFFFF) ^ (key & 0xFFFFFFFF))


def _encode_i64(value: int, key: int) -> bytes:
    k = key & 0xFFFFFFFF
    mask = ((0xFFFFFFFF << 32) | k) & 0xFFFFFFFFFFFFFFFF if key < 0 else ((k << 32) | k)
    return struct.pack(">Q", (value & 0xFFFFFFFFFFFFFFFF) ^ mask)


def _encode_byte(value: int, key: int) -> bytes:
    return bytes([(value ^ (key & 0xFF)) & 0xFF])


def _compress_fast(raw: bytes) -> bytes:
    """Emit the same shape Cubism uses: a zip deflate with a trailing data descriptor."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("contents", raw)
    return buf.getvalue()


def repack_archive(source: Path, new_main_xml: bytes, target: Path) -> None:
    """Write `target` as a copy of `source` with main.xml replaced."""
    archive = Archive(source)
    key = archive.key

    payloads: list[tuple[EntryMeta, bytes]] = []
    for meta in archive.entries:
        raw = archive.decode(meta)
        if meta.path == "main.xml":
            raw = new_main_xml
        payloads.append((meta, raw))

    # header: everything up to HEADER_SIZE, verbatim (magic, version, key)
    header = bytearray(archive.data[:HEADER_SIZE])

    table = bytearray()
    table += _encode_i32(len(payloads), key)
    body = bytearray()
    position = HEADER_SIZE  # will be recomputed below, table length is known first

    # entries are laid out after the table, in original order
    encoded: list[tuple[str, str, int, bytes, int, int]] = []
    for meta, raw in payloads:
        if meta.compression == COMPRESSION_RAW:
            stored = raw
        elif meta.compression == COMPRESSION_FAST:
            stored = _compress_fast(raw)
        else:
            raise CaffError(f"unsupported compression {meta.compression} on {meta.path!r}")
        encoded.append((meta.path, meta.tag, len(stored), stored, meta.enabled, meta.compression))

    # the table size does not depend on positions, so compute it once
    def build_table(base: int) -> tuple[bytes, list[int]]:
        t = bytearray()
        t += _encode_i32(len(encoded), key)
        offsets: list[int] = []
        cursor = base
        for path, tag, size, _stored, enabled, compression in encoded:
            offsets.append(cursor)
            t += _encode_meta_string(path, key)
            t += _encode_meta_string(tag, key)
            t += _encode_i64(cursor, key)
            t += _encode_i32(size, key)
            t += _encode_byte(enabled, key)
            t += _encode_byte(compression, key)
            t += _xor(b"\x00" * 8, key)
            cursor += size
        return bytes(t), offsets

    table_bytes, _ = build_table(HEADER_SIZE)
    payload_start = HEADER_SIZE + len(table_bytes)
    table_bytes, offsets = build_table(payload_start)

    out = bytearray()
    out += header
    out += table_bytes
    for (_path, _tag, _size, stored, _enabled, _compression), offset in zip(encoded, offsets):
        assert len(out) == offset, (len(out), offset)
        out += _xor(stored, key)

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(bytes(out))

    # verify the file we just wrote
    check = Archive(target)
    if check.read("main.xml") != new_main_xml:
        raise CaffError("repacked archive failed to reproduce main.xml")
    if len(check.entries) != len(archive.entries):
        raise CaffError("repacked archive lost entries")
