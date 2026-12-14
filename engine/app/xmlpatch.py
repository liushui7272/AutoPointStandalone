"""XML-preserving write-back for Cubism main.xml.

Two things ElementTree cannot do, both of which broke the project outright:

1. **Processing instructions are dropped.** Cubism's main.xml opens with ~130
   `<?version Name:N?>` and `<?import ...?>` directives. `ET.tostring` discards
   every one of them, and Cubism then refuses the file — it uses them to decide
   how to deserialize each structure.

2. **ElementTree reformats and can reorder attributes.** Even where the data is
   right, the file no longer looks like what Cubism wrote.

So this module performs **surgical text replacement**: parse the original text to
find the exact span of each array, splice new text in, copy everything else byte
for byte.

Locating an array inside a mesh
-------------------------------
Each mesh is a `<CArtMeshSource xs.id="#N">...</CArtMeshSource>` block. A mesh
contains several same-named arrays (`positions` appears twice: once directly
under the mesh, once inside each `CArtMeshForm` keyform), so matching by `xs.n`
alone is ambiguous and a naive search walks into the *next* mesh. Every lookup is
therefore bounded to the mesh's own byte range.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class ArrayEdit:
    """A replacement of one array's inner text plus its count attribute."""
    values: list[float] | list[int]
    is_float: bool

    def text(self) -> str:
        if self.is_float:
            # Cubism writes ~7 significant digits ("933.7116"). Python's repr
            # emits 17 ("933.7116088867188"), which inflated main.xml about 2x
            # for no benefit — the extra digits are float32 noise, not data.
            return " ".join(f"{float(v):.7g}" for v in self.values)
        return " ".join(str(int(v)) for v in self.values)


def mesh_span(xml: str, mesh_id: str) -> tuple[int, int] | None:
    """Byte range of the whole `<CArtMeshSource xs.id=...>` element."""
    pat = re.compile(rf'<CArtMeshSource\b[^>]*xs\.id="{re.escape(mesh_id)}"[^>]*>')
    m = pat.search(xml)
    if not m:
        return None
    if xml[m.end() - 2:m.end()] == "/>":
        return (m.start(), m.end())
    # walk forward counting nested <CArtMeshSource> to find the matching close
    depth = 1
    pos = m.end()
    tag_open = re.compile(r"<CArtMeshSource\b[^>]*?(/?)>")
    tag_close = re.compile(r"</CArtMeshSource>")
    while depth > 0:
        no = tag_open.search(xml, pos)
        nc = tag_close.search(xml, pos)
        if nc is None:
            return None
        if no is not None and no.start() < nc.start():
            # a nested element only counts if it is not self-closing
            if not no.group(1):
                depth += 1
            pos = no.end()
        else:
            depth -= 1
            pos = nc.end()
            if depth == 0:
                return (m.start(), nc.end())
    return None


def _array_spans(xml: str, lo: int, hi: int, tag: str, name: str):
    """All (open_start, inner_start, inner_end, full_end) for a given array."""
    out = []
    pat = re.compile(rf"<{re.escape(tag)}\b([^>]*?)>", re.S)
    pos = lo
    while pos < hi:
        m = pat.search(xml, pos)
        if not m or m.start() >= hi:
            break
        if m.group(1).rstrip().endswith("/"):
            pos = m.end()
            continue
        attrs = m.group(1)
        if f'xs.n="{name}"' not in attrs:
            pos = m.end()
            continue
        inner_start = m.end()
        close = xml.find(f"</{tag}>", inner_start)
        if close < 0 or close >= hi:
            break
        out.append((m.start(), inner_start, close, close + len(f"</{tag}>")))
        pos = close + len(f"</{tag}>")
    return out


def apply_edits(xml: bytes, edits: dict[str, dict[str, ArrayEdit]]) -> bytes:
    """Splice new array bodies into xml without re-serialising the document.

    `edits` maps mesh id to {array name -> ArrayEdit}. Names are matched inside
    that mesh's own byte range only.

    Array names map to element tags as follows:
        point, positions, uvs            -> float-array
        indices, pointUid                -> int-array
        edge                             -> short-array
        pointPriority, edgePriority      -> byte-array
    """
    text = xml.decode("utf-8")
    spans: list[tuple[int, int, str]] = []
    applied: dict[str, int] = {}

    TAG_FOR = {
        "point": "float-array",
        "positions": "float-array",
        "uvs": "float-array",
        "indices": "int-array",
        "pointUid": "int-array",
        "edge": "short-array",
        "pointPriority": "byte-array",
        "edgePriority": "byte-array",
    }

    for mesh_id, arrays in edits.items():
        rng = mesh_span(text, mesh_id)
        if rng is None:
            continue
        lo, hi = rng
        for name, edit in arrays.items():
            tag = TAG_FOR.get(name)
            if tag is None:
                continue

            body = edit.text()
            count = len(edit.values)
            found = _array_spans(text, lo, hi, tag, name)
            for open_start, inner_start, inner_end, full_end in found:
                spans.append((inner_start, inner_end, body))
                open_tag = text[open_start:inner_start]
                fixed = re.sub(r'count="\d+"', f'count="{count}"', open_tag, count=1)
                if fixed != open_tag:
                    spans.append((open_start, inner_start, fixed))
            applied[f"{mesh_id}:{name}"] = len(found)

    # apply back-to-front so earlier offsets stay valid
    spans.sort(key=lambda s: s[0], reverse=True)
    out = text
    last_start = None
    for start, end, replacement in spans:
        if last_start is not None and end > last_start:
            # overlapping span: skip, this would corrupt the document
            continue
        out = out[:start] + replacement + out[end:]
        last_start = start
    return out.encode("utf-8"), applied


def verify_preserved(original: bytes, updated: bytes) -> dict:
    """Report whether the parts Cubism depends on survived the edit."""
    a = original.decode("utf-8", "replace")
    b = updated.decode("utf-8", "replace")

    def directives(s: str) -> list[str]:
        return re.findall(r"<\?[^?]*\?>", s)

    da, db = directives(a), directives(b)
    return {
        "directives_original": len(da),
        "directives_updated": len(db),
        "directives_preserved": da == db,
        "missing": [d for d in da if d not in db][:5],
        "bytes_original": len(original),
        "bytes_updated": len(updated),
    }