"""Builds a Blockbench-like test GLB: a textured cube with a node hierarchy and an embedded PNG."""
import io
import json
import struct
import sys

import numpy as np
from PIL import Image


def make_texture(n=128):
    y, x = np.mgrid[0:n, 0:n] / (n - 1)
    r = 0.5 + 0.5 * np.sin(x * 9.0)
    g = y
    b = 0.5 + 0.5 * np.cos((x + y) * 6.0)
    rng = np.random.default_rng(0)
    img = np.stack([r, g, b], -1) * 0.85 + rng.random((n, n, 1)) * 0.15
    a = np.ones((n, n, 1))
    a[: n // 8, : n // 8] = 0  # transparent corner
    return (np.clip(np.concatenate([img, a], -1), 0, 1) * 255).astype(np.uint8)


def cube():
    faces = [((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
             ((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
             ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1))]
    pos, nrm, uv, idx = [], [], [], []
    for fi, (n, u, v) in enumerate(faces):
        n, u, v = map(np.array, (n, u, v))
        col, row = fi % 3, fi // 3
        base = len(pos)
        for (a, b) in [(-1, -1), (1, -1), (1, 1), (-1, 1)]:
            pos.append(0.5 * (n + a * u + b * v))
            nrm.append(n)
            uv.append([(col + (a + 1) / 2) / 3, (row + (1 - (b + 1) / 2)) / 2])
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return (np.array(pos, np.float32), np.array(nrm, np.float32), np.array(uv, np.float32),
            np.array(idx, np.uint16))


def main(path):
    pos, nrm, uv, idx = cube()
    png = io.BytesIO()
    Image.fromarray(make_texture(), "RGBA").save(png, "PNG")
    png = png.getvalue()
    chunks, views, off = [], [], 0
    for data, target in [(pos.tobytes(), 34962), (nrm.tobytes(), 34962), (uv.tobytes(), 34962),
                         (idx.tobytes(), 34963), (png, None)]:
        pad = (4 - off % 4) % 4
        chunks.append(b"\0" * pad)
        off += pad
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        chunks.append(data)
        off += len(data)
    blob = b"".join(chunks)
    blob += b"\0" * ((4 - len(blob) % 4) % 4)
    js = {
        "asset": {"version": "2.0", "generator": "PixelH8tr test"},
        "scene": 0, "scenes": [{"nodes": [0]}],
        "nodes": [{"name": "root", "translation": [0, 0.5, 0], "children": [1]},
                  {"name": "cube", "mesh": 0, "rotation": [0, 0.3826834, 0, 0.9238795]}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3,
                                    "material": 0}]}],
        "materials": [{"name": "mat", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0},
                                                               "metallicFactor": 0, "roughnessFactor": 1},
                       "alphaMode": "MASK", "alphaCutoff": 0.05, "doubleSided": True}],
        "textures": [{"sampler": 0, "source": 0}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "images": [{"name": "texture", "mimeType": "image/png", "bufferView": 4}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
             "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
            {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
            {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
            {"bufferView": 3, "componentType": 5123, "count": len(idx), "type": "SCALAR"}],
        "bufferViews": views, "buffers": [{"byteLength": len(blob)}],
    }
    jb = json.dumps(js).encode()
    jb += b" " * ((4 - len(jb) % 4) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(jb) + 8 + len(blob))
    out += struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(blob), 0x004E4942) + blob
    open(path, "wb").write(out)
    print("wrote", path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test_cube.glb")


# ---------------------------------------------------------------- Blockbench-like flat-color box model

def _write_glb(path, pos, nrm, uv, idx, rgba):
    png = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(png, "PNG")
    png = png.getvalue()
    chunks, views, off = [], [], 0
    for data, target in [(pos.tobytes(), 34962), (nrm.tobytes(), 34962), (uv.tobytes(), 34962),
                         (idx.tobytes(), 34963), (png, None)]:
        pad = (4 - off % 4) % 4
        chunks.append(b"\0" * pad)
        off += pad
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        chunks.append(data)
        off += len(data)
    blob = b"".join(chunks)
    blob += b"\0" * ((4 - len(blob) % 4) % 4)
    js = {"asset": {"version": "2.0", "generator": "PixelH8tr test"}, "scene": 0, "scenes": [{"nodes": [0]}],
          "nodes": [{"name": "model", "mesh": 0}],
          "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2}, "indices": 3,
                                      "material": 0}]}],
          "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0},
                         "alphaMode": "MASK", "alphaCutoff": 0.05}],
          "textures": [{"sampler": 0, "source": 0}],
          "samplers": [{"magFilter": 9728, "minFilter": 9728, "wrapS": 33071, "wrapT": 33071}],
          "images": [{"name": "texture", "mimeType": "image/png", "bufferView": 4}],
          "accessors": [
              {"bufferView": 0, "componentType": 5126, "count": len(pos), "type": "VEC3",
               "min": pos.min(0).tolist(), "max": pos.max(0).tolist()},
              {"bufferView": 1, "componentType": 5126, "count": len(nrm), "type": "VEC3"},
              {"bufferView": 2, "componentType": 5126, "count": len(uv), "type": "VEC2"},
              {"bufferView": 3, "componentType": 5125, "count": len(idx), "type": "SCALAR"}],
          "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    jb = json.dumps(js).encode()
    jb += b" " * ((4 - len(jb) % 4) % 4)
    out = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(jb) + 8 + len(blob))
    out += struct.pack("<II", len(jb), 0x4E4F534A) + jb + struct.pack("<II", len(blob), 0x004E4942) + blob
    open(path, "wb").write(out)


def make_boxes(path, boxes, px_per_unit=16, tex_size=128):
    """boxes: list of (min xyz, max xyz, {face: hexcolor or default}). Flat colored, Blockbench-style
    per-face UV rectangles packed into one texture."""
    faces_def = {"north": ((0, 0, -1), 0, 1), "south": ((0, 0, 1), 0, 1), "east": ((1, 0, 0), 2, 1),
                 "west": ((-1, 0, 0), 2, 1), "up": ((0, 1, 0), 0, 2), "down": ((0, -1, 0), 0, 2)}
    tex = np.zeros((tex_size, tex_size, 4), np.uint8)
    pos, nrm, uv, idx = [], [], [], []
    cx = cy = row_h = 0
    for lo, hi, colors in boxes:
        lo, hi = np.array(lo, float), np.array(hi, float)
        for fname, (n, ua, va) in faces_def.items():
            n = np.array(n, float)
            size = hi - lo
            w = max(1, int(round(size[ua] * px_per_unit)))
            h = max(1, int(round(size[va] * px_per_unit)))
            if cx + w > tex_size:
                cx, cy, row_h = 0, cy + row_h, 0
            col = colors.get(fname, colors.get("default", "#808080")).lstrip("#")
            tex[cy:cy + h, cx:cx + w] = [int(col[i:i + 2], 16) for i in (0, 2, 4)] + [255]
            # face corners
            c = (lo + hi) / 2 + n * size / 2
            u = np.zeros(3); u[ua] = size[ua] / 2
            v = np.zeros(3); v[va] = size[va] / 2
            if np.dot(np.cross(u, v), n) < 0:
                u = -u
            base = len(pos)
            for a, b in [(-1, 1), (1, 1), (1, -1), (-1, -1)]:
                pos.append(c + a * u + b * v)
                nrm.append(n)
                uv.append([(cx + (a + 1) / 2 * w) / tex_size, (cy + (1 - (b + 1) / 2) * h) / tex_size])
            idx += [base, base + 2, base + 1, base, base + 3, base + 2]
            cx += w
            row_h = max(row_h, h)
    _write_glb(path, np.array(pos, np.float32), np.array(nrm, np.float32), np.array(uv, np.float32),
               np.array(idx, np.uint32), tex)
    print("wrote", path)


def make_table(path):
    wood, felt, dark = "#6b4226", "#1f7a2e", "#3a2414"
    boxes = [((-1.5, 0.9, -0.9), (1.5, 1.1, 0.9), {"default": wood, "up": felt}),     # top
             ((-1.6, 1.1, -1.0), (1.6, 1.2, -0.9), {"default": wood}),                # rim
             ((-1.6, 1.1, 0.9), (1.6, 1.2, 1.0), {"default": wood}),
             ((-1.6, 1.1, -0.9), (-1.5, 1.2, 0.9), {"default": wood}),
             ((1.5, 1.1, -0.9), (1.6, 1.2, 0.9), {"default": wood})]
    for x in (-1.3, 1.1):
        for z in (-0.7, 0.5):
            boxes.append(((x, 0, z), (x + 0.2, 0.9, z + 0.2), {"default": dark}))
    make_boxes(path, boxes, px_per_unit=16, tex_size=128)
