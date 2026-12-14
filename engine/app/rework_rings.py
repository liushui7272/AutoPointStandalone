"""Rework every ArtMesh in a Cubism project using the two-ring generator.

Mesh geometry comes from `rings_only.build_rings`: an outer row following the
silhouette and an inner row at the midpoints of the outer edges, pushed inward.
No interior filling — that matches the reference meshes the artist approved.

Three details elsewhere in this file were each responsible for a defect that
reached the artist, and are documented at their use sites:

  * main.xml is patched by text splice, never re-serialised, because it carries
    ~130 processing directives that Cubism requires;
  * `uvs` are written in LOGICAL space via the texture's CAffine inverse;
  * `pointUid` / `pointPriority` / `edgePriority` are regenerated with the new
    counts, otherwise Cubism cannot rebuild the topology.

Usage:
    python rework_rings.py --project "D:\\...\\ririzore.cmo3" --out out/x.cmo3
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from pathlib import Path

# Make the local dependency folder importable BEFORE numpy/PIL are imported.
# The tool ships its own scipy/numpy/Pillow in .pylibs so it runs on the bundled
# runtime; without this the module only works when PYTHONPATH happens to be set.
_WORKSPACE = Path(__file__).resolve().parent
for _p in (str(_WORKSPACE), str(_WORKSPACE / ".pylibs")):
    if Path(_p).is_dir() and _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from PIL import Image
WORKSPACE = _WORKSPACE
if str(WORKSPACE) not in sys.path:
    sys.path.insert(0, str(WORKSPACE))

import xml.etree.ElementTree as ET  # noqa: E402

from caff import Archive  # noqa: E402
from cmo3_project import parse_project  # noqa: E402
from mesh_coverage import clips_artwork  # noqa: E402
from rings_only import build_rings  # noqa: E402
from xmlpatch import ArrayEdit, apply_edits, verify_preserved  # noqa: E402
from writeback import (_compress_fast, _encode_byte, _encode_i32,  # noqa: E402
                       _encode_i64, _encode_meta_string, _xor)


def build_edges(tris: np.ndarray) -> np.ndarray:
    e = set()
    for a, b, c in tris:
        for u, v in ((a, b), (b, c), (c, a)):
            e.add((int(u), int(v)) if u < v else (int(v), int(u)))
    return np.array(sorted(e), dtype=np.int32) if e else np.zeros((0, 2), np.int32)


def prepare_geometry(res: dict, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    outer = np.asarray(res["outer"], dtype=np.float64)
    inner = np.asarray(res["inner"], dtype=np.float64)
    points = (np.asarray(res["points"], dtype=np.float64) if "points" in res
              else np.vstack([outer, inner]))
    tris = np.asarray(res["triangles"], dtype=np.int32).reshape(-1, 3)
    if len(outer) < 3 or not len(tris):
        return points[:0], tris[:0]
    return compact_geometry(points, tris, origin)


def xml_floats(points: np.ndarray) -> np.ndarray:
    # Match ArrayEdit.text() and Cubism's float32 arrays.
    return np.asarray([[float(f"{v:.7g}") for v in p] for p in points],
                      dtype=np.float32).astype(np.float64).reshape(-1, 2)


def compact_geometry(points: np.ndarray, tris: np.ndarray,
                     origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # Detect faces collapsing at actual XML/float precision, after canvas placement.
    written = xml_floats(points + origin)
    a, b, c = np.moveaxis(written[tris], 1, 0)
    ab, ac = b - a, c - a
    area2 = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]
    longest = np.maximum.reduce([np.linalg.norm(edge, axis=1) for edge in (ab, ac, c - b)])
    # Almost-collinear triples survive float parsing but Cubism cannot consistently
    # rebuild them as faces. The coverage pass below still checks every painted pixel.
    tris = tris[(longest > 0) & (np.abs(area2) > .002 * longest)]
    used = np.unique(tris)
    if len(used) < len(points):
        remap = np.full(len(points), -1, dtype=np.int64)
        remap[used] = np.arange(len(used))
        return points[used], remap[tris]
    return points, tris


def texture_mapping(alpha: np.ndarray, affine: tuple[float, float, float, float] | None):
    scale = np.array(alpha.shape[::-1], dtype=np.float64)
    m00, m11, m02, m12 = affine if affine is not None else (1., 1., 0., 0.)
    uv_scale, uv_offset = np.array([m00, m11]), np.array([m02, m12])

    def texture_map(p):
        uvs = p / scale * uv_scale + uv_offset
        written_px = (xml_floats(uvs) - uv_offset) / uv_scale * scale
        return uvs, written_px
    return texture_map if np.all(uv_scale != 0) else None


def uvs_and_clipping(alpha, old_pixels, old_faces, points, tris, affine):
    """Measure coverage loss without changing or rejecting the generated geometry."""
    texture_map = texture_mapping(alpha, affine)
    if texture_map is None:
        # Match the legacy UV transform even when the inverse is unavailable.
        return points / np.array(alpha.shape[::-1]) * np.array(affine[:2]) + affine[2:], None
    uv, written_px = texture_map(points)
    return uv, (clips_artwork(alpha, old_pixels, old_faces, written_px, tris)
                if len(old_pixels) and len(old_faces) else None)


def repack(project: Path, new_xml: bytes, textures: dict[str, bytes], out: Path) -> Path:
    archive = Archive(project)
    key = archive.key
    entries = []
    seen = set()
    for meta in archive.entries:
        raw = new_xml if meta.path == "main.xml" else archive.decode(meta)
        entries.append([meta.path, meta.tag, raw, meta.enabled, meta.compression])
        seen.add(meta.path)
    for name, data in textures.items():
        if name in seen:
            for e in entries:
                if e[0] == name:
                    e[2] = data
        else:
            entries.append([name, "PNG", data, 1, 33])

    encoded = [(p, t, (r if c != 33 else _compress_fast(r)), en, c)
               for p, t, r, en, c in entries]

    def build(base):
        t = bytearray(_encode_i32(len(encoded), key))
        offs, cur = [], base
        for path, tag, stored, en, comp in encoded:
            offs.append(cur)
            t += _encode_meta_string(path, key)
            t += _encode_meta_string(tag, key)
            t += _encode_i64(cur, key)
            t += _encode_i32(len(stored), key)
            t += _encode_byte(en, key)
            t += _encode_byte(comp, key)
            t += _xor(b"\x00" * 8, key)
            cur += len(stored)
        return bytes(t), offs

    table, _ = build(54)
    table, offs = build(54 + len(table))
    buf = bytearray(archive.data[:54]) + table
    for _, _, stored, _, _ in encoded:
        pass
    for (path, tag, stored, en, comp), off in zip(encoded, offs):
        assert len(buf) == off, (len(buf), off, path)
        buf += _xor(stored, key)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise PermissionError(
            f"无法创建输出目录 {out.parent}\n"
            f"该路径可能不存在、不可写，或位于未挂载的磁盘。\n"
            f"原始错误：{exc}"
        ) from exc

    # Writing can fail for three very different reasons, and the artist needs to know
    # which one it is:
    #   * the file is open in Cubism (Windows locks it)  -> close it, or we pick a
    #     free name automatically;
    #   * the folder is read-only / needs elevation;
    #   * antivirus blocks the write.
    # A bare PermissionError half-way through a 45 s build reads as "generation failed"
    # even though everything was computed. So try the requested name, then fall back to
    # a numbered variant, and only raise if every candidate is refused.
    written = out
    last_error: Exception | None = None
    for attempt in range(12):
        candidate = out if attempt == 0 else out.with_name(
            f"{out.stem}_{attempt}{out.suffix}")
        try:
            with open(candidate, "wb") as fh:
                fh.write(bytes(buf))
            written = candidate
            break
        except PermissionError as exc:
            last_error = exc
            continue
        except OSError as exc:
            last_error = exc
            continue
    else:
        raise PermissionError(
            f"无法写入 {out}（以及 11 个备选文件名）。\n"
            f"常见原因：\n"
            f"  1. 该文件正在 Cubism 里打开 —— 先关闭它\n"
            f"  2. 目标文件夹只读或需要管理员权限\n"
            f"  3. 杀毒软件拦截写入\n"
            f"原始错误：{last_error}"
        ) from last_error

    if written != out:
        print(f"注意：{out.name} 无法写入，已改存为 {written.name}")

    back = Archive(written)
    if back.read("main.xml") != new_xml:
        raise RuntimeError("repack lost main.xml")
    return written


def fix_next_point_uid(xml: bytes, next_uid: dict[str, int],
                       edits: dict[str, dict[str, ArrayEdit]]) -> bytes:
    """Set nextPointUid on every reworked mesh's GEditableMesh2 element.

    Cubism validates vertex ids against `nextPointUid`: ids must be below it. The
    placeholder meshes shipped with nextPointUid=4 and uids 0..3. After rewriting a mesh
    to n vertices its uids became 0..n-1 while the attribute still said 4, so Cubism saw
    out-of-range ids on every vertex and the editor refused to move any point — the exact
    failure the artist reported.

    Implementation walks the document once, in order, tracking each GEditableMesh2 and
    the pointUid array inside it. Iterating by position avoids matching two meshes that
    happen to have the same vertex count.
    """
    text = xml.decode("utf-8")
    out: list[str] = []
    cursor = 0
    updated = 0

    for m in re.finditer(r"<GEditableMesh2\b[^>]*>", text):
        tag = m.group(0)
        # the pointUid array belonging to THIS element sits before the next element
        nxt = text.find("<GEditableMesh2", m.end())
        window_end = nxt if nxt > 0 else len(text)
        sub = text[m.end():window_end]
        uid_match = re.search(r'<int-array xs\.n="pointUid" count="(\d+)">', sub)
        if not uid_match:
            continue
        n = int(uid_match.group(1))
        if 'nextPointUid="' in tag:
            new_tag = re.sub(r'nextPointUid="\d+"', f'nextPointUid="{n}"', tag)
        else:
            new_tag = tag.replace("<GEditableMesh2",
                                  f'<GEditableMesh2 nextPointUid="{n}"', 1)
        if new_tag != tag:
            out.append(text[cursor:m.start()])
            out.append(new_tag)
            cursor = m.end()
            updated += 1

    out.append(text[cursor:])
    print(f"nextPointUid updated on {updated} meshes")
    return "".join(out).encode("utf-8")


def main(argv: list[str], reports: list[dict] | None = None, *, target_ids: set[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-px", type=int, default=200)
    # Rebuild only one layer. The artist judges one layer at a time ("每次只改一个变量、
    # 只给他看一个图层，再全量"), and a single-layer file turns a 297-layer eyeball test
    # into a 10-second A/B in Cubism.
    ap.add_argument("--only", default="",
                    help="comma-separated mesh ids (#4794) or localName substrings")
    # Interior point density multiplier. 1.0 is the calibrated default (the artist's
    # Arm baseline); 2.0 roughly doubles the interior points per row, 0.5 halves them.
    # Only the INTERIOR grid is affected — the outer/inner rings follow the silhouette.
    ap.add_argument("--density", type=float, default=1.0,
                    help="interior density multiplier (default 1.0; 2.0 = denser)")
    # Artist-facing geometry knobs. Left unset they keep the calibrated defaults
    # (outer row adaptive, inner row 8 px) so existing behaviour is unchanged.
    ap.add_argument("--outer-margin", type=float, default=None,
                    help="outer row distance outside the silhouette, px (default: adaptive)")
    ap.add_argument("--inner-depth", type=float, default=None,
                    help="inner row push inward from the outline, px (default: 8.0)")
    # 外/内两圈的顶点疏密。原来的 50.0 是硬编码在调用处的，这里提出来做成参数。
    # step 是"最细允许值"：越小越密。默认 50.0 与历史行为完全一致。
    ap.add_argument("--ring-step", type=float, default=50.0,
                    help="outer/inner ring spacing upper bound in px (default 50.0; smaller = denser)")
    # 线稿（stroke / ribbon 两个分支）的三个旋钮。
    # 原来这两个分支的参数是写死的（ribbon: spacing=5.5*半宽, out_margin=1.5；
    # stroke: margin=STROKE_MARGIN），所以界面上那三个旋钮对线稿完全无效。
    ap.add_argument("--stroke-spacing", type=float, default=None,
                    help="线稿沿笔画方向的点间距 px，越小越密（默认按笔画半宽自适应）")
    ap.add_argument("--stroke-margin", type=float, default=None,
                    help="线稿外两排离墨迹的距离 px（默认 ribbon 1.5 / stroke 2.0）")
    ap.add_argument("--stroke-mid-offset", type=float, default=None,
                    help="线稿中间排沿法线的侧移 px（默认 0，即落在中心线上）")
    # 封闭线稿的准入门槛：半宽要小于它、实心度要小于它，才会按"包裹线稿"布线，
    # 否则回落成普通图层（填满内部）。默认 6.0 / 0.05 与原硬编码一致。
    ap.add_argument("--stroke-max-thickness", type=float, default=None,
                    help="判定为封闭线稿的最大笔画半宽 px（默认 6.0）")
    ap.add_argument("--stroke-max-solidity", type=float, default=None,
                    help="判定为封闭线稿的最大实心度（默认 0.05）")
    ap.add_argument("--legacy-closed-outline", action="store_true",
                    help="改用旧的线宽/实心度门槛判定封闭线稿；默认用自动的空洞判定")
    ap.add_argument("--closed-outline-spacing", type=float, default=None,
                    help="仅封闭线稿：沿轮廓的点间距 px（默认 max(12, ring_step*0.4)）")
    args = ap.parse_args(argv)

    proj = Path(args.project)
    archive = Archive(proj)
    xml = archive.read("main.xml")
    meshes = parse_project(xml)
    print(f"{proj.name}: {len(meshes)} meshes")

    edits: dict[str, dict[str, ArrayEdit]] = {}
    next_uid: dict[str, int] = {}
    if reports is None:
        reports = []
    textures: dict[str, bytes] = {}
    cache: dict[str, Image.Image] = {}
    done = skipped = 0
    t0 = time.perf_counter()

    for m in meshes:
        if target_ids is not None:
            if m.mesh_id not in target_ids:
                continue
        elif args.only:
            want = [s.strip() for s in args.only.split(",") if s.strip()]
            hit = any((w == m.mesh_id) or (w.lower() in (m.name or "").lower())
                      for w in want)
            if not hit:
                continue
        if not m.image_path:
            skipped += 1
            reports.append({"mesh": m.name, "mesh_id": m.mesh_id, "status": "no image"})
            continue
        meta = archive.find(m.image_path)
        if meta is None:
            skipped += 1
            reports.append({"mesh": m.name, "mesh_id": m.mesh_id, "status": "missing texture"})
            continue

        img = cache.get(m.image_path)
        if img is None:
            try:
                img = Image.open(io.BytesIO(archive.decode(meta))).convert("RGBA")
            except Exception as exc:                    # noqa: BLE001
                skipped += 1
                reports.append({"mesh": m.name, "mesh_id": m.mesh_id, "status": "decode failed", "detail": str(exc)})
                continue
            cache = {m.image_path: img}
        w, h = img.size
        if target_ids is None and w * h < args.min_px:
            skipped += 1
            reports.append({"mesh": m.name, "status": "tiny texture", "size": [w, h]})
            continue

        # canvas placement: the placeholder quad's uv starts one pixel outside the
        # texture, so the origin is mesh_min - uv_pixel_min (not mesh_min).
        px = m.uv_pixels
        origin = m.points.min(axis=0) - px.min(axis=0) if len(px) else m.points.min(axis=0)

        res = build_rings(img, step=args.ring_step, density=args.density,
                          outer_margin=args.outer_margin, inner_depth=args.inner_depth,
                          stroke_spacing=args.stroke_spacing, stroke_margin=args.stroke_margin,
                          stroke_mid_offset=args.stroke_mid_offset,
                          stroke_max_thickness=args.stroke_max_thickness,
                          stroke_max_solidity=args.stroke_max_solidity,
                          auto_closed_outline=not args.legacy_closed_outline,
                          closed_outline_spacing=args.closed_outline_spacing)
        allp, tris = prepare_geometry(res, origin)
        if not len(tris):
            skipped += 1
            reports.append({"mesh": m.name, "mesh_id": m.mesh_id,
                            "status": "generator produced nothing"})
            continue
        alpha = np.asarray(img)[:, :, 3]
        uvs, clipped = uvs_and_clipping(alpha, px, m.triangles, allp, tris, m.image_affine)

        edges = build_edges(tris)
        canvas_pts = allp + np.asarray(origin, dtype=np.float64)

        n_v = len(allp)
        n_e = len(edges)
        edits[m.mesh_id] = {
            "point": ArrayEdit(canvas_pts.reshape(-1).tolist(), True),
            "positions": ArrayEdit(canvas_pts.reshape(-1).tolist(), True),
            "uvs": ArrayEdit(uvs.reshape(-1).tolist(), True),
            "indices": ArrayEdit(tris.reshape(-1).tolist(), False),
            "edge": ArrayEdit(edges.reshape(-1).tolist(), False),
            # Point UIDs must start at 0 and stay below nextPointUid.
            #
            # This was the bug that made the generated meshes uneditable: the UIDs were
            # written as 1..n while `nextPointUid` kept the placeholder value 4. Cubism
            # treats any uid >= nextPointUid as invalid, so every mesh looked like it had
            # out-of-range vertex ids and the editor refused to move them. The reference
            # project uses 0,1,2,3 with nextPointUid=4, i.e. one past the largest uid.
            "pointUid": ArrayEdit(list(range(0, n_v)), False),
            "pointPriority": ArrayEdit([20] * n_v, False),
            "edgePriority": ArrayEdit([30] * n_e, False),
        }
        next_uid[m.mesh_id] = n_v

        reports.append({"mesh": m.name, "mesh_id": m.mesh_id, "status": "ok",
                        "texture_clipped": clipped,
                        "verts": int(n_v), "tris": int(len(tris)),
                        "tex": [w, h]})
        done += 1
        if done % 50 == 0:
            print(f"  [{done}] {m.name[:28]} v={n_v} ({time.perf_counter()-t0:.0f}s)",
                  flush=True)

    print(f"generated {done} meshes, skipped {skipped}")

    new_xml, applied = apply_edits(xml, edits)

    # Write nextPointUid for each reworked mesh. It must be one past the largest uid,
    # otherwise Cubism considers the vertex ids out of range and the mesh cannot be
    # edited. The attribute lives on the GEditableMesh2 element, which also carries the
    # owning mesh's child elements, so the replacement is scoped by the uid array we
    # just wrote for that mesh.
    new_xml = fix_next_point_uid(new_xml, next_uid, edits)

    rep = verify_preserved(xml, new_xml)
    print(f"xml: {rep['bytes_original']} -> {rep['bytes_updated']} bytes, "
          f"directives {rep['directives_updated']}/{rep['directives_original']}")
    if not rep["directives_preserved"]:
        print("ERROR: processing directives lost", file=sys.stderr)
        return 7

    check = ET.fromstring(new_xml)
    ids = {e.get("xs.id") for e in check.iter() if e.get("xs.id")}
    dangling = sum(1 for e in check.iter()
                   if e.get("xs.ref") and e.get("xs.ref") not in ids)
    reparsed = {x.mesh_id: x for x in parse_project(new_xml)}
    bad = [mid for mid in edits if mid not in reparsed or len(reparsed[mid].points) < 3]
    print(f"verify: {len(ids)} ids, {dangling} dangling, {len(bad)} bad meshes")

    out = repack(proj, new_xml, textures, Path(args.out))
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB)")
    print(f"OUTPUT_PATH={out}")

    ok = [r for r in reports if r.get("status") == "ok"]
    try:
        (out.parent / "rework_report.json").write_text(
            json.dumps(reports, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass                                  # report file is a nicety, never fatal
    if ok:
        v = np.array([r["verts"] for r in ok])
        print(f"\nmeshes ok {len(ok)}  verts median {np.median(v):.0f} "
              f"p90 {np.percentile(v,90):.0f} max {v.max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
