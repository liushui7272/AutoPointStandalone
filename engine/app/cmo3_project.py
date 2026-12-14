"""Parse a .cmo3 project (main.xml, XStream) into ArtMesh records.

Each ArtMesh ("布点") lives in one `<CArtMeshSource>` element.  The layout below
was verified against real Cubism 5 projects (see notes/field-notes.md):

    ACDrawableSource/ACParameterControllableSource/s[@xs.n=localName]   name
    ACDrawableSource/ACParameterControllableSource/CPartGuid            parent part
    ACDrawableSource/CDeformerGuid                                      target deformer
    ACDrawableSource/ACParameterControllableSource/
        carray_list[@xs.n=_extensions]/CEditableMeshExtension/
            GEditableMesh2                       <-- NESTED, not a direct child
                float-array[@xs.n=point]         canvas xy   (x,y,x,y,...)
                short-array[@xs.n=edge]          edges        (a,b,a,b,...)
    int-array[@xs.n=indices]                     triangles    (a,b,c,...)
    float-array[@xs.n=uvs]                       texture uv   in LOGICAL space
    GTexture2D[@xs.n=texture] -> xs.ref -> GTexture2D
        CImageResource[@xs.n=srcImageResource] -> xs.ref -> CImageResource
            @width @height
            file[@xs.n=imageFileBuf]@path        archive entry name
        CAffine[@xs.n=transformImageResource01toLogical01]
            @m00 @m11 @m02 @m12                  image01 -> logical01

Coordinate spaces
-----------------
`point` is canvas pixels.  `uvs` is *logical* 0..1, NOT image 0..1.  The image
normalised space is recovered by inverting the texture's CAffine:

    image01_x = (uv_x - m02) / m00
    image01_y = (uv_y - m12) / m11
    pixel_x   = image01_x * width
    pixel_y   = image01_y * height

Verified on Lemo.cmo3: this inversion makes the mesh's uv bbox aspect ratio match
the canvas vertex bbox aspect ratio exactly (relative error 0.0 for all 263
meshes), whereas using `uvs` directly gives a median error of 9.4%.

XStream uses a global id/ref scheme: an element with `xs.id` is the definition,
an element with `xs.ref` points at it.  In a typical project only ~1/6 of
`CArtMeshSource` nodes are definitions — the rest are reference stubs.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np

# Element tags that carry the mesh payload.
TAG_POINTS = ("float-array", "point")
TAG_EDGES = ("short-array", "edge")
TAG_INDICES = ("int-array", "indices")
TAG_UVS = ("float-array", "uvs")

DEFAULT_KEYFORM_SAFE = 1


@dataclass
class ArtMesh:
    name: str
    points: np.ndarray          # (N, 2) float32, canvas pixels
    uvs: np.ndarray             # (N, 2) float32, logical space (CAffine applied)
    triangles: np.ndarray       # (M, 3) int32
    edges: np.ndarray           # (E, 2) int32
    mesh_id: str = ""           # e.g. "#2455"
    part_ref: str | None = None
    deformer_ref: str | None = None
    texture_ref: str | None = None
    image_path: str | None = None
    image_width: int = 0
    image_height: int = 0
    image_affine: tuple[float, float, float, float] | None = None   # m00, m11, m02, m12
    keyform_count: int = 0
    edge_tag: str = ""

    # --- derived -----------------------------------------------------------

    @property
    def uv_pixels(self) -> np.ndarray:
        """UVs mapped into image pixel space (N, 2)."""
        if self.image_width <= 0 or self.image_height <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        if self.image_affine is None:
            image01 = self.uvs
        else:
            m00, m11, m02, m12 = self.image_affine
            if abs(m00) < 1e-9 or abs(m11) < 1e-9:
                return np.zeros((0, 2), dtype=np.float32)
            image01 = np.stack(
                [(self.uvs[:, 0] - m02) / m00, (self.uvs[:, 1] - m12) / m11], axis=1)
        return (image01 * np.array([self.image_width, self.image_height],
                                   dtype=np.float32)).astype(np.float32)

    @property
    def can_rebuild_topology(self) -> bool:
        """True when it is safe to rewrite point/edge/indices (SPEC §4 mode B)."""
        return self.keyform_count <= DEFAULT_KEYFORM_SAFE


def _attr(el: ET.Element | None, name: str) -> str | None:
    return None if el is None else el.get(name)


def _floats(el: ET.Element | None) -> np.ndarray:
    if el is None or not (el.text or "").strip():
        return np.zeros(0, dtype=np.float32)
    return np.fromstring(el.text, sep=" ", dtype=np.float32)


def _ints(el: ET.Element | None) -> np.ndarray:
    if el is None or not (el.text or "").strip():
        return np.zeros(0, dtype=np.int32)
    return np.fromstring(el.text, sep=" ", dtype=np.int32)


def _array_ok(el: ET.Element | None) -> bool:
    """True when an array's `count` attribute agrees with its scalar count.

    Cubism writes `count` as the number of scalars, so a 70-vertex mesh has
    `count="140"`.  A mismatch means a write-back forgot to refresh it and the
    array is not trustworthy.
    """
    if el is None:
        return True
    declared = el.get("count")
    if declared is None:
        return True
    actual = len((el.text or "").split())
    try:
        return int(declared) == actual
    except ValueError:
        return False


def _child(el: ET.Element | None, tag: str, name: str | None = None) -> ET.Element | None:
    """First direct child matching tag (and xs.n when given)."""
    if el is None:
        return None
    for c in el:
        if c.tag == tag and (name is None or c.get("xs.n") == name):
            return c
    return None


def _descendant(el: ET.Element | None, tag: str, name: str | None = None) -> ET.Element | None:
    """First descendant (any depth) matching tag — used for the nested GEditableMesh2."""
    if el is None:
        return None
    for c in el.iter():
        if c is el:
            continue
        if c.tag == tag and (name is None or c.get("xs.n") == name):
            return c
    return None


def _index_by_id(root: ET.Element) -> dict[str, ET.Element]:
    by_id: dict[str, ET.Element] = {}
    for el in root.iter():
        ident = el.get("xs.id")
        if ident and ident not in by_id:
            by_id[ident] = el
    return by_id


def _resolve(el: ET.Element | None, by_id: dict[str, ET.Element]) -> ET.Element | None:
    if el is None:
        return None
    ref = el.get("xs.ref")
    return by_id.get(ref) if ref else el


def _parse_affine(tex: ET.Element | None) -> tuple[float, float, float, float] | None:
    affine = _child(tex, "CAffine", "transformImageResource01toLogical01")
    if affine is None:
        return None
    try:
        return (
            float(affine.get("m00", 1.0)),
            float(affine.get("m11", 1.0)),
            float(affine.get("m02", 0.0)),
            float(affine.get("m12", 0.0)),
        )
    except (TypeError, ValueError):
        return None


def _count_keyforms(node: ET.Element) -> int:
    holder = _child(node, "carray_list", "keyforms")
    if holder is None:
        return 0
    return sum(1 for _ in holder)


def _resolve_image(
    node: ET.Element, by_id: dict[str, ET.Element]
) -> tuple[str | None, int, int, tuple[float, float, float, float] | None]:
    """Follow texture -> GTexture2D -> CImageResource and return the image metadata."""
    texture = _child(node, "GTexture2D", "texture")
    tex_def = _resolve(texture, by_id)
    if tex_def is None:
        return None, 0, 0, None
    res = _resolve(_child(tex_def, "CImageResource", "srcImageResource"), by_id)
    if res is None:
        return None, 0, 0, _parse_affine(tex_def)
    # NB: never `a or b` on Elements — an Element with no children is falsy.
    file_el = _child(res, "file", "imageFileBuf")
    if file_el is None:
        file_el = _child(res, "file", "previewFileBuf")
    path = _attr(file_el, "path")
    try:
        width = int(_attr(res, "width") or 0)
        height = int(_attr(res, "height") or 0)
    except ValueError:
        width = height = 0
    return path, width, height, _parse_affine(tex_def)


def parse_project(xml_bytes: bytes) -> list[ArtMesh]:
    """Parse main.xml bytes into ArtMesh records (reference stubs are skipped)."""
    root = ET.fromstring(xml_bytes)
    by_id = _index_by_id(root)

    meshes: list[ArtMesh] = []
    for node in root.iter("CArtMeshSource"):
        if node.get("xs.ref"):          # reference stub, not a definition
            continue

        editable = _descendant(node, "GEditableMesh2")
        if editable is None:
            continue

        point_el = _child(editable, *TAG_POINTS)
        edge_el = _child(editable, *TAG_EDGES)
        index_el = _child(node, *TAG_INDICES)
        uv_el = _child(node, *TAG_UVS)
        if not (_array_ok(point_el) and _array_ok(edge_el)
                and _array_ok(index_el) and _array_ok(uv_el)):
            raise ValueError(
                f"array count mismatch on {node.get('xs.id')}: "
                f"point={_attr(point_el, 'count')}, edge={_attr(edge_el, 'count')}, "
                f"indices={_attr(index_el, 'count')}, uvs={_attr(uv_el, 'count')}")

        points = _floats(point_el).reshape(-1, 2)
        edges = _ints(edge_el).reshape(-1, 2)
        indices = _ints(index_el).reshape(-1, 3)
        uvs = _floats(uv_el).reshape(-1, 2)

        if len(points) < 3:
            continue
        if len(uvs) != len(points):
            continue
        if len(indices) == 0:
            continue

        name_el = node.find(
            "ACDrawableSource/ACParameterControllableSource/s[@xs.n='localName']")
        name = ((name_el.text or "").strip() if name_el is not None else "")
        part = node.find("ACDrawableSource/ACParameterControllableSource/CPartGuid")
        deformer = node.find("ACDrawableSource/CDeformerGuid")

        image_path, width, height, affine = _resolve_image(node, by_id)

        meshes.append(ArtMesh(
            name=name or node.get("xs.id", ""),
            points=points,
            uvs=uvs,
            triangles=indices,
            edges=edges,
            mesh_id=node.get("xs.id", ""),
            part_ref=_attr(part, "xs.ref"),
            deformer_ref=_attr(deformer, "xs.ref"),
            texture_ref=_attr(_child(node, "GTexture2D", "texture"), "xs.ref"),
            image_path=image_path,
            image_width=width,
            image_height=height,
            image_affine=affine,
            keyform_count=_count_keyforms(node),
            edge_tag=(edge_el.tag if edge_el is not None else ""),
        ))
    return meshes
