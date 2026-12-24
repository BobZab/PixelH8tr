"""Minimal, lossless glTF 2.0 / GLB reader+writer focused on swapping texture images.

Everything except the images we replace is carried through untouched (meshes, nodes, animations,
extensions, extras). Output is always a single binary .glb with all images embedded, which is what
Godot imports directly.
"""
import base64
import io
import json
import os
import struct

import numpy as np
from PIL import Image

GLB_MAGIC = 0x46546C67
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942
NEAREST = 9728
LINEAR = 9729

_COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
_NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}
_NORM_DIV = {5120: 127.0, 5121: 255.0, 5122: 32767.0, 5123: 65535.0}


def _pad4(b, fill=b"\x00"):
    return b + fill * ((4 - len(b) % 4) % 4)


class GltfDocument:
    def __init__(self, path):
        self.path = path
        self.base_dir = os.path.dirname(os.path.abspath(path))
        self.buffers = []
        with open(path, "rb") as f:
            data = f.read()
        if len(data) >= 12 and struct.unpack_from("<I", data, 0)[0] == GLB_MAGIC:
            self._read_glb(data)
        else:
            self.json = json.loads(data.decode("utf-8"))
            self._load_buffers(None)
        self.json.setdefault("asset", {"version": "2.0"})
        self.replaced = {}  # image index -> png bytes
        self.added = []     # (base color image index, role, png bytes) generated maps to embed

    # ------------------------------------------------------------------ reading
    def _read_glb(self, data):
        _, version, length = struct.unpack_from("<III", data, 0)
        off = 12
        self.json = None
        bin_chunk = None
        while off < length:
            clen, ctype = struct.unpack_from("<II", data, off)
            chunk = data[off + 8: off + 8 + clen]
            if ctype == CHUNK_JSON:
                self.json = json.loads(chunk.decode("utf-8"))
            elif ctype == CHUNK_BIN and bin_chunk is None:
                bin_chunk = chunk
            off += 8 + clen
        self._load_buffers(bin_chunk)

    def _load_buffers(self, bin_chunk):
        self.buffers = []
        for i, b in enumerate(self.json.get("buffers", [])):
            uri = b.get("uri")
            if uri is None:
                self.buffers.append(bytes(bin_chunk or b""))
            elif uri.startswith("data:"):
                self.buffers.append(base64.b64decode(uri.split(",", 1)[1]))
            else:
                with open(os.path.join(self.base_dir, _unquote(uri)), "rb") as f:
                    self.buffers.append(f.read())

    def view_bytes(self, vi):
        bv = self.json["bufferViews"][vi]
        buf = self.buffers[bv["buffer"]]
        o = bv.get("byteOffset", 0)
        return buf[o:o + bv["byteLength"]]

    def image_bytes(self, ii):
        if ii in self.replaced:
            return self.replaced[ii]
        im = self.json["images"][ii]
        if "bufferView" in im:
            return self.view_bytes(im["bufferView"])
        uri = im.get("uri", "")
        if uri.startswith("data:"):
            return base64.b64decode(uri.split(",", 1)[1])
        with open(os.path.join(self.base_dir, _unquote(uri)), "rb") as f:
            return f.read()

    def load_image(self, ii, original=False):
        b = self.image_bytes(ii) if not original else self._orig_image_bytes(ii)
        return np.asarray(Image.open(io.BytesIO(b)).convert("RGBA"))

    def _orig_image_bytes(self, ii):
        saved = self.replaced.pop(ii, None)
        try:
            return self.image_bytes(ii)
        finally:
            if saved is not None:
                self.replaced[ii] = saved

    def image_name(self, ii):
        im = self.json["images"][ii]
        return im.get("name") or os.path.basename(im.get("uri", "")) or f"image_{ii}"

    def image_roles(self):
        """Map image index -> set of material roles ('baseColor', 'normal', ...)."""
        roles = {}
        tex = self.json.get("textures", [])

        def add(info, role):
            if info and "index" in info and info["index"] < len(tex):
                src = tex[info["index"]].get("source")
                if src is not None:
                    roles.setdefault(src, set()).add(role)
        for m in self.json.get("materials", []):
            pbr = m.get("pbrMetallicRoughness", {})
            add(pbr.get("baseColorTexture"), "baseColor")
            add(pbr.get("metallicRoughnessTexture"), "metallicRoughness")
            add(m.get("normalTexture"), "normal")
            add(m.get("occlusionTexture"), "occlusion")
            add(m.get("emissiveTexture"), "emissive")
        for i in range(len(self.json.get("images", []))):
            roles.setdefault(i, {"baseColor"} if not roles else set())
        return roles

    def accessor(self, ai):
        a = self.json["accessors"][ai]
        dt = _COMP[a["componentType"]]
        nc = _NCOMP[a["type"]]
        count = a["count"]
        itemsize = np.dtype(dt).itemsize * nc
        if "bufferView" in a:
            bv = self.json["bufferViews"][a["bufferView"]]
            raw = self.view_bytes(a["bufferView"])
            stride = bv.get("byteStride", itemsize) or itemsize
            off = a.get("byteOffset", 0)
            csize = np.dtype(dt).itemsize
            arr = np.array(np.ndarray((count, nc), dtype=dt, buffer=raw, offset=off, strides=(stride, csize)))
        else:
            arr = np.zeros((count, nc), dt)
        if "sparse" in a:
            sp = a["sparse"]
            idx = np.frombuffer(self.view_bytes(sp["indices"]["bufferView"]), _COMP[sp["indices"]["componentType"]],
                                sp["count"], sp["indices"].get("byteOffset", 0))
            vals = np.frombuffer(self.view_bytes(sp["values"]["bufferView"]), dt, sp["count"] * nc,
                                 sp["values"].get("byteOffset", 0)).reshape(-1, nc)
            arr = arr.copy()
            arr[idx] = vals
        if a.get("normalized") and a["componentType"] in _NORM_DIV:
            arr = np.maximum(arr.astype(np.float32) / _NORM_DIV[a["componentType"]], -1.0)
        return arr

    # ------------------------------------------------------------------ meshes
    def meshes(self):
        """Flattened world-space triangle meshes: list of dicts with pos, nrm, uv, idx, image, material."""
        out = []
        js = self.json
        nodes = js.get("nodes", [])
        scenes = js.get("scenes", [])
        roots = scenes[js.get("scene", 0)]["nodes"] if scenes else [i for i in range(len(nodes))
                                                                       if not any(i in n.get("children", []) for n in nodes)]
        tex = js.get("textures", [])
        mats = js.get("materials", [])

        def walk(ni, parent):
            n = nodes[ni]
            m = parent @ _node_matrix(n)
            if "mesh" in n:
                for prim in js["meshes"][n["mesh"]]["primitives"]:
                    if prim.get("mode", 4) != 4 or "POSITION" not in prim["attributes"]:
                        continue
                    at = prim["attributes"]
                    pos = self.accessor(at["POSITION"]).astype(np.float32)
                    idx = self.accessor(prim["indices"]).reshape(-1).astype(np.uint32) if "indices" in prim \
                        else np.arange(len(pos), dtype=np.uint32)
                    uv = self.accessor(at["TEXCOORD_0"]).astype(np.float32) if "TEXCOORD_0" in at \
                        else np.zeros((len(pos), 2), np.float32)
                    nrm = self.accessor(at["NORMAL"]).astype(np.float32) if "NORMAL" in at else _flat_normals(pos, idx)
                    wp = (np.c_[pos, np.ones(len(pos))] @ m.T)[:, :3]
                    nm = np.linalg.inv(m[:3, :3]).T
                    wn = nrm @ nm.T
                    wn /= np.maximum(np.linalg.norm(wn, axis=1, keepdims=True), 1e-8)
                    image, mat_info = None, {}
                    if "material" in prim and prim["material"] < len(mats):
                        mat = mats[prim["material"]]
                        pbr = mat.get("pbrMetallicRoughness", {})
                        bct = pbr.get("baseColorTexture")
                        if bct and bct["index"] < len(tex):
                            image = tex[bct["index"]].get("source")
                        mat_info = {"alphaMode": mat.get("alphaMode", "OPAQUE"), "alphaCutoff": mat.get("alphaCutoff", 0.5),
                                    "baseColorFactor": pbr.get("baseColorFactor", [1, 1, 1, 1]),
                                    "doubleSided": mat.get("doubleSided", False)}
                    out.append(dict(pos=wp.astype(np.float32), nrm=wn.astype(np.float32), uv=uv, idx=idx,
                                    image=image, material=mat_info, node=ni))
            for c in n.get("children", []):
                walk(c, m)
        for r in roots:
            walk(r, np.eye(4))
        return out

    # ------------------------------------------------------------------ writing
    def replace_image(self, ii, rgba8):
        buf = io.BytesIO()
        Image.fromarray(rgba8, "RGBA").save(buf, "PNG", optimize=True)
        self.replaced[ii] = buf.getvalue()

    def clear_replacements(self):
        self.replaced = {}
        self.added = []

    def add_map(self, base_image, role, rgba8):
        """Embed a generated map for every material whose base color uses `base_image`.
        role: 'normal' | 'occlusion' | 'roughness'."""
        buf = io.BytesIO()
        Image.fromarray(rgba8, "RGBA" if rgba8.shape[2] == 4 else "RGB").save(buf, "PNG", optimize=True)
        self.added.append((base_image, role, buf.getvalue()))

    def _apply_added(self, js):
        if not self.added:
            return
        images = js.setdefault("images", [])
        textures = js.setdefault("textures", [])
        for base, role, png in self.added:
            name = (images[base].get("name") or f"image_{base}") if base < len(images) else f"image_{base}"
            images.append({"name": f"{name}_{role}", "mimeType": "image/png", "_bytes": png})
            ni = len(images) - 1
            base_tex = [t for t in textures if t.get("source") == base]
            tex = {"source": ni}
            if base_tex and "sampler" in base_tex[0]:
                tex["sampler"] = base_tex[0]["sampler"]
            textures.append(tex)
            ti = len(textures) - 1
            base_tex_ids = {i for i, t in enumerate(textures) if t.get("source") == base}
            for m in js.get("materials", []):
                pbr = m.setdefault("pbrMetallicRoughness", {})
                if pbr.get("baseColorTexture", {}).get("index") not in base_tex_ids:
                    continue
                if role == "normal":
                    m["normalTexture"] = {"index": ti}
                elif role == "occlusion":
                    m["occlusionTexture"] = {"index": ti}
                elif role == "roughness":
                    pbr["metallicRoughnessTexture"] = {"index": ti}
                    pbr["roughnessFactor"] = 1.0

    def save_glb(self, path, force_nearest=False, filter_mode=None):
        """filter_mode: 'Nearest' | 'Linear' | None (keep). force_nearest is the legacy flag."""
        if filter_mode is None and force_nearest:
            filter_mode = "Nearest"
        js = json.loads(json.dumps(self.json))  # deep copy
        self._apply_added(js)
        views = js.setdefault("bufferViews", [])
        images = js.get("images", [])
        # bytes for every existing bufferView
        payloads = [self.view_bytes(i) for i in range(len(views))]
        # images: route every image through a bufferView with (possibly replaced) bytes
        for ii, im in enumerate(images):
            fresh = im.pop("_bytes", None)
            data = fresh if fresh is not None else self.image_bytes(ii)
            if fresh is not None:
                views.append({"buffer": 0, "byteLength": 0})
                payloads.append(data)
                im["bufferView"] = len(views) - 1
                continue
            if ii in self.replaced or "bufferView" not in im:
                if "bufferView" in im and not _view_shared(js, im["bufferView"], ii):
                    payloads[im["bufferView"]] = data
                    vi = im["bufferView"]
                else:
                    views.append({"buffer": 0, "byteLength": 0})
                    payloads.append(data)
                    vi = len(views) - 1
                im.pop("uri", None)
                im["bufferView"] = vi
                im["mimeType"] = "image/png" if (ii in self.replaced or data[:4] == b"\x89PNG") else \
                    im.get("mimeType", "image/jpeg")
        # pack every view into a single binary buffer
        blob = bytearray()
        for vi, bv in enumerate(views):
            while len(blob) % 4:
                blob.append(0)
            bv["buffer"] = 0
            bv["byteOffset"] = len(blob)
            bv["byteLength"] = len(payloads[vi])
            if bv["byteOffset"] == 0:
                bv.pop("byteOffset")
            blob += payloads[vi]
        while len(blob) % 4:
            blob.append(0)
        if views:
            js["bufferViews"] = views
            js["buffers"] = [{"byteLength": len(blob)}]
        else:
            js.pop("buffers", None)
            js.pop("bufferViews", None)
        if filter_mode in ("Nearest", "Linear") and js.get("textures"):
            fval = NEAREST if filter_mode == "Nearest" else LINEAR
            samplers = js.setdefault("samplers", [])
            remap = {}
            for t in js["textures"]:
                old = t.get("sampler")
                if old not in remap:
                    base = dict(samplers[old]) if old is not None and old < len(samplers) else {}
                    base["magFilter"] = fval
                    base["minFilter"] = fval
                    samplers.append(base)
                    remap[old] = len(samplers) - 1
                t["sampler"] = remap[old]
            used = sorted({t["sampler"] for t in js["textures"]})
            # drop now-unused samplers and reindex
            new_index = {old: i for i, old in enumerate(used)}
            js["samplers"] = [samplers[i] for i in used]
            for t in js["textures"]:
                t["sampler"] = new_index[t["sampler"]]
        jb = _pad4(json.dumps(js, separators=(",", ":")).encode("utf-8"), b" ")
        out = bytearray()
        total = 12 + 8 + len(jb) + (8 + len(blob) if views else 0)
        out += struct.pack("<III", GLB_MAGIC, 2, total)
        out += struct.pack("<II", len(jb), CHUNK_JSON) + jb
        if views:
            out += struct.pack("<II", len(blob), CHUNK_BIN) + blob
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(out)
        os.replace(tmp, path)


def _view_shared(js, vi, ii):
    """True if bufferView vi is used by something other than image ii."""
    for i, im in enumerate(js.get("images", [])):
        if i != ii and im.get("bufferView") == vi:
            return True
    for a in js.get("accessors", []):
        if a.get("bufferView") == vi:
            return True
    return False


def _unquote(uri):
    from urllib.parse import unquote
    return unquote(uri)


def _quat_to_mat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _node_matrix(n):
    if "matrix" in n:
        return np.array(n["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4)
    s = np.array(n.get("scale", [1, 1, 1]))
    r = _quat_to_mat(n.get("rotation", [0, 0, 0, 1]))
    m[:3, :3] = r * s[None, :]
    m[:3, 3] = n.get("translation", [0, 0, 0])
    return m


def _flat_normals(pos, idx):
    n = np.zeros_like(pos)
    tri = idx.reshape(-1, 3)
    fn = np.cross(pos[tri[:, 1]] - pos[tri[:, 0]], pos[tri[:, 2]] - pos[tri[:, 0]])
    for k in range(3):
        np.add.at(n, tri[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
