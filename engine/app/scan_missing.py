"""Find ArtMeshes that still have the untouched default four-point quad."""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from caff import Archive
from cmo3_project import parse_project


def _named_array(node: ET.Element, name: str) -> list[int] | None:
    for item in node.iter():
        if item.tag in ("int-array", "intArray") and item.get("xs.n") == name:
            try:
                return [int(v) for v in (item.text or "").split()]
            except ValueError:
                return None
    return None


def _editable(node: ET.Element) -> ET.Element | None:
    return next((item for item in node.iter() if item.tag == "GEditableMesh2"), None)


def _rect_codes(values) -> list[int] | None:
    if len(values) != 4:
        return None
    xs = [float(p[0]) for p in values]
    ys = [float(p[1]) for p in values]
    if not all(__import__("math").isfinite(v) for v in xs + ys):
        return None
    lo_x, hi_x, lo_y, hi_y = min(xs), max(xs), min(ys), max(ys)
    if not (lo_x < hi_x and lo_y < hi_y):
        return None
    codes = []
    for x, y in zip(xs, ys):
        if x not in (lo_x, hi_x) or y not in (lo_y, hi_y):
            return None
        codes.append((1 if x == hi_x else 0) | (2 if y == hi_y else 0))
    return codes if set(codes) == {0, 1, 2, 3} else None


def _is_default_quad(mesh, node: ET.Element) -> bool:
    if len(mesh.points) != 4 or len(mesh.uvs) != 4 or len(mesh.triangles) != 2 or len(mesh.edges) != 5:
        return False
    editable = _editable(node)
    if editable is None or editable.get("nextPointUid") != "4":
        return False
    uids = _named_array(editable, "pointUid")
    if uids != [0, 1, 2, 3]:
        return False

    pos_codes = _rect_codes(mesh.points)
    uv_codes = _rect_codes(mesh.uvs)
    if pos_codes is None or uv_codes is None:
        return False

    faces = [set(map(int, tri)) for tri in mesh.triangles]
    if any(len(face) != 3 or min(face) < 0 or max(face) >= 4 for face in faces):
        return False
    if set.union(*faces) != {0, 1, 2, 3}:
        return False
    shared = faces[0] & faces[1]
    if len(shared) != 2:
        return False
    a, b = tuple(shared)
    if pos_codes[a] ^ pos_codes[b] != 3:
        return False

    expected_edges = set()
    for i, a in enumerate(pos_codes):
        for j in range(i + 1, 4):
            if (a ^ pos_codes[j]).bit_count() == 1:
                expected_edges.add((i, j))
    expected_edges.add(tuple(sorted(shared)))
    actual_edges = {tuple(sorted(map(int, edge))) for edge in mesh.edges}
    return len(expected_edges) == 5 and actual_edges == expected_edges


def scan(project: Path) -> dict:
    archive = Archive(project)
    xml = archive.read("main.xml")
    root = ET.fromstring(xml)
    nodes = {node.get("xs.id", ""): node for node in root.iter("CArtMeshSource") if not node.get("xs.ref")}
    meshes = parse_project(xml)
    candidates = []
    for mesh in meshes:
        node = nodes.get(mesh.mesh_id)
        if node is not None and _is_default_quad(mesh, node):
            candidates.append({"id": mesh.mesh_id, "name": mesh.name or mesh.mesh_id})
    return {"total": len(meshes), "count": len(candidates), "candidates": candidates}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--json", required=True, type=Path)
    args = parser.parse_args()
    try:
        result = scan(args.project)
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        return 0
    except Exception as exc:  # surfaced to the desktop log
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"error": str(exc)}, ensure_ascii=False), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
