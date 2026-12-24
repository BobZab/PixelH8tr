"""OpenGL 3D preview of the model with live-updating, nearest-filtered textures."""
import ctypes
import math

import numpy as np
from OpenGL import GL
from PySide6.QtCore import Qt, QPoint, Signal
from PySide6.QtOpenGLWidgets import QOpenGLWidget

VS = """
#version 330 core
layout(location=0) in vec3 aPos;
layout(location=1) in vec3 aNrm;
layout(location=2) in vec2 aUV;
layout(location=3) in vec4 aTan;
uniform mat4 uMVP;
out vec3 vNrm;
out vec2 vUV;
out vec4 vTan;
void main(){ vNrm = aNrm; vUV = aUV; vTan = aTan; gl_Position = uMVP * vec4(aPos, 1.0); }
"""

FS = """
#version 330 core
in vec3 vNrm;
in vec2 vUV;
in vec4 vTan;
uniform sampler2D uTex;
uniform sampler2D uNrmTex;
uniform int uHasNrm;
uniform int uHasTex;
uniform int uFilter;      // 0 nearest, 1 bilinear, 2 N64 3-point
vec4 sampleTex(vec2 uv) {
    if (uFilter == 0) return texture(uTex, uv);
    vec2 size = vec2(textureSize(uTex, 0));
    vec2 tc = uv * size - 0.5;
    vec2 f = fract(tc);
    vec2 px = 1.0 / size;
    vec2 b = (floor(tc) + 0.5) * px;
    vec4 A = texture(uTex, b);
    vec4 B = texture(uTex, b + vec2(px.x, 0.0));
    vec4 C = texture(uTex, b + vec2(0.0, px.y));
    vec4 D = texture(uTex, b + px);
    if (uFilter == 1) return mix(mix(A, B, f.x), mix(C, D, f.x), f.y);
    if (f.x + f.y <= 1.0) return A + f.x * (B - A) + f.y * (C - A);
    return D + (1.0 - f.x) * (C - D) + (1.0 - f.y) * (B - D);
}
uniform int uLit;
uniform int uAlphaMode;   // 0 opaque, 1 mask, 2 blend
uniform float uCutoff;
uniform vec4 uFactor;
uniform vec3 uLightDir;
out vec4 frag;
void main(){
    vec4 c = uFactor;
    if (uHasTex == 1) c *= sampleTex(vUV);
    if (uAlphaMode == 1 && c.a < uCutoff) discard;
    if (uAlphaMode == 0) c.a = 1.0;
    if (uLit == 1) {
        vec3 n = normalize(vNrm);
        if (uHasNrm == 1) {
            vec3 T = normalize(vTan.xyz - n * dot(n, vTan.xyz));
            vec3 B = cross(n, T) * vTan.w;
            vec3 tn = texture(uNrmTex, vUV).xyz * 2.0 - 1.0;
            n = normalize(T * tn.x + B * tn.y + n * tn.z);
        }
        if (!gl_FrontFacing) n = -n;
        float d = max(dot(n, normalize(uLightDir)), 0.0);
        float fill = max(dot(n, normalize(vec3(-0.6, 0.2, -0.4))), 0.0) * 0.25;
        c.rgb *= 0.35 + 0.75 * d + fill;
    }
    frag = c;
}
"""

GRID_VS = """
#version 330 core
layout(location=0) in vec3 aPos;
uniform mat4 uMVP;
void main(){ gl_Position = uMVP * vec4(aPos, 1.0); }
"""
GRID_FS = """
#version 330 core
uniform vec4 uColor;
out vec4 frag;
void main(){ frag = uColor; }
"""


def _compile(vs, fs):
    def sh(src, kind):
        s = GL.glCreateShader(kind)
        GL.glShaderSource(s, src)
        GL.glCompileShader(s)
        if not GL.glGetShaderiv(s, GL.GL_COMPILE_STATUS):
            raise RuntimeError(GL.glGetShaderInfoLog(s).decode())
        return s
    p = GL.glCreateProgram()
    GL.glAttachShader(p, sh(vs, GL.GL_VERTEX_SHADER))
    GL.glAttachShader(p, sh(fs, GL.GL_FRAGMENT_SHADER))
    GL.glLinkProgram(p)
    if not GL.glGetProgramiv(p, GL.GL_LINK_STATUS):
        raise RuntimeError(GL.glGetProgramInfoLog(p).decode())
    return p


def perspective(fovy, aspect, near, far):
    f = 1 / math.tan(math.radians(fovy) / 2)
    return np.array([[f / aspect, 0, 0, 0], [0, f, 0, 0],
                     [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)], [0, 0, -1, 0]], np.float32)


def look_at(eye, target, up=(0, 1, 0)):
    f = np.asarray(target, np.float32) - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, up)
    s /= max(np.linalg.norm(s), 1e-8)
    u = np.cross(s, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = s, u, -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


FILTERS = ["Nearest", "Bilinear", "N64 3-Point"]


class Viewport(QOpenGLWidget):
    # painting: (image index, u, v, phase 'press'|'move'|'release', alt held)
    paintRequest = Signal(int, float, float, str, bool)
    # click without dragging (Navigate tool): (mesh index or -1, Ctrl/Shift held)
    meshClicked = Signal(int, bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.paint_mode = False
        self.filter_mode = 0
        self._painting = False
        self._sub_dirty = {}
        self._pick_tris = None
        self._press_pos = None
        self.highlight = set()    # mesh indices outlined (selected groups)
        self.show_highlight = True
        self.setMinimumSize(300, 300)
        self.setFocusPolicy(Qt.StrongFocus)
        self.meshes = []
        self.images = {}          # source index -> uint8 RGBA to show
        self.normal_images = {}   # base color source index -> uint8 RGBA normal map
        self._dirty_tex = set()
        self._gl_tex = {}
        self._draws = []
        self._mesh_dirty = False
        self.lit = True
        self.yaw, self.pitch, self.dist = 35.0, 25.0, 3.0
        self.target = np.zeros(3, np.float32)
        self.radius = 1.0
        self.ground_y = 0.0
        self._last = QPoint()
        self.bg = (0.16, 0.17, 0.2)
        self.show_grid = True
        self.ok = True
        self.error = ""

    # ---------------------------------------------------------------- public api
    def set_meshes(self, meshes):
        self.meshes = meshes
        self._mesh_dirty = True
        self._pick_tris = None
        self.frame()

    def set_image_region(self, idx, rgba, rect):
        """Fast partial texture update while painting. rect = (y0, y1, x0, x1) in image pixels."""
        old = self.images.get(idx)
        self.images[idx] = rgba
        if old is None or old.shape != rgba.shape or idx not in self._gl_tex:
            self._dirty_tex.add(idx)
        else:
            self._sub_dirty.setdefault(idx, []).append(rect)
        self.update()

    def set_filter(self, mode):
        self.filter_mode = FILTERS.index(mode) if mode in FILTERS else 0
        self.update()

    # ---------------------------------------------------------------- picking (for painting on the model)
    def _ensure_pick(self):
        if self._pick_tris is not None:
            return
        tris, uvs, imgs, mids = [], [], [], []
        for mi, m in enumerate(self.meshes):
            t = m["idx"].reshape(-1, 3)
            tris.append(m["pos"][t])
            uvs.append(m["uv"][t])
            imgs.append(np.full(len(t), -1 if m["image"] is None else m["image"], np.int64))
            mids.append(np.full(len(t), mi, np.int64))
        if tris:
            self._pick_tris = (np.concatenate(tris).astype(np.float64), np.concatenate(uvs).astype(np.float64),
                               np.concatenate(imgs), np.concatenate(mids))
        else:
            self._pick_tris = (np.zeros((0, 3, 3)), np.zeros((0, 3, 2)), np.zeros(0, np.int64), np.zeros(0, np.int64))

    def pick(self, x, y):
        """Ray-cast the mouse position -> (image index, u, v) of the nearest textured surface, or None."""
        r = self._raycast(x, y, textured=True)
        if r is None:
            return None
        k, u, v = r
        _, uvt, img, _ = self._pick_tris
        uv = uvt[k, 0] * (1 - u - v) + uvt[k, 1] * u + uvt[k, 2] * v
        return int(img[k]), float(uv[0]), float(uv[1])

    def pick_mesh(self, x, y):
        """Ray-cast the mouse position -> index of the nearest mesh under it, or -1."""
        r = self._raycast(x, y, textured=False)
        return -1 if r is None else int(self._pick_tris[3][r[0]])

    def _raycast(self, x, y, textured):
        """Nearest triangle under the mouse -> (triangle index, barycentric u, v), or None."""
        self._ensure_pick()
        tri, uvt, img, _ = self._pick_tris
        if not len(tri):
            return None
        mvp, eye = self._camera()
        inv = np.linalg.inv(mvp.astype(np.float64))
        w, h = max(self.width(), 1), max(self.height(), 1)
        nx, ny = 2 * x / w - 1, 1 - 2 * y / h
        a = inv @ np.array([nx, ny, -1, 1])
        b = inv @ np.array([nx, ny, 1, 1])
        o = a[:3] / a[3]
        d = b[:3] / b[3] - o
        d /= np.linalg.norm(d)
        v0 = tri[:, 0]
        e1, e2 = tri[:, 1] - v0, tri[:, 2] - v0
        pv = np.cross(d, e2)
        det = np.sum(e1 * pv, 1)
        ok = np.abs(det) > 1e-12
        inv_det = np.where(ok, 1 / np.where(ok, det, 1), 0)
        tv = o - v0
        u = np.sum(tv * pv, 1) * inv_det
        qv = np.cross(tv, e1)
        v = np.sum(d * qv, 1) * inv_det
        t = np.sum(e2 * qv, 1) * inv_det
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        if textured:
            hit &= img >= 0
        if not hit.any():
            return None
        t = np.where(hit, t, np.inf)
        k = int(np.argmin(t))
        return k, float(u[k]), float(v[k])

    def set_highlight(self, meshes):
        self.highlight = set(meshes)
        self.update()

    def set_image(self, idx, rgba):
        self.images[idx] = rgba
        self._dirty_tex.add(idx)
        self.update()

    def set_normal_map(self, idx, rgba):
        if rgba is None:
            if idx in self.normal_images:
                del self.normal_images[idx]
                self._dirty_tex.add(("n", idx))
        else:
            self.normal_images[idx] = rgba
            self._dirty_tex.add(("n", idx))
        self.update()

    def set_lit(self, lit):
        self.lit = lit
        self.update()

    def frame(self):
        if self.meshes:
            allp = np.concatenate([m["pos"] for m in self.meshes])
            lo, hi = allp.min(0), allp.max(0)
            self.target = ((lo + hi) / 2).astype(np.float32)
            self.radius = float(max(np.linalg.norm(hi - lo) / 2, 1e-3))
            self.ground_y = float(lo[1])
        else:
            self.target[:] = 0
            self.radius = 1.0
            self.ground_y = 0.0
        self.dist = self.radius * 2.8
        self.update()

    # ---------------------------------------------------------------- gl
    def initializeGL(self):
        try:
            self.prog = _compile(VS, FS)
            self.gprog = _compile(GRID_VS, GRID_FS)
            self._build_grid()
        except Exception as e:  # keep the app usable without a 3D view
            self.ok = False
            self.error = str(e)

    def _build_grid(self):
        lines = []
        n = 10
        for i in range(-n, n + 1):
            lines += [[i, 0, -n], [i, 0, n], [-n, 0, i], [n, 0, i]]
        data = np.array(lines, np.float32) / n
        self.grid_count = len(data)
        self.gvao = GL.glGenVertexArrays(1)
        GL.glBindVertexArray(self.gvao)
        vbo = GL.glGenBuffers(1)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, data.nbytes, data, GL.GL_STATIC_DRAW)
        GL.glEnableVertexAttribArray(0)
        GL.glVertexAttribPointer(0, 3, GL.GL_FLOAT, False, 12, None)
        GL.glBindVertexArray(0)

    @staticmethod
    def _tangents(m):
        """Per-vertex tangents (xyz) + handedness (w) so that B = cross(N,T)*w points 'up' in the image."""
        pos, uv, nrm = m["pos"], m["uv"], m["nrm"]
        tri = m["idx"].reshape(-1, 3)
        t = np.zeros_like(pos)
        b = np.zeros_like(pos)
        p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        u0, u1, u2 = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
        e1, e2 = p1 - p0, p2 - p0
        d1, d2 = u1 - u0, u2 - u0
        den = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
        r = np.where(np.abs(den) > 1e-12, 1.0 / np.where(np.abs(den) > 1e-12, den, 1), 0)[:, None]
        ft = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
        fb = -(e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r  # negated: image V runs down, normal-map green is up
        for k in range(3):
            np.add.at(t, tri[:, k], ft)
            np.add.at(b, tri[:, k], fb)
        t = t - nrm * np.sum(nrm * t, 1, keepdims=True)
        bad = np.linalg.norm(t, axis=1) < 1e-8
        if bad.any():  # fallback: any perpendicular
            alt = np.cross(nrm[bad], np.array([0, 1, 0], np.float32))
            alt[np.linalg.norm(alt, axis=1) < 1e-6] = [1, 0, 0]
            t[bad] = alt
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-8)
        w = np.where(np.sum(np.cross(nrm, t) * b, 1) < 0, -1.0, 1.0)[:, None]
        return np.concatenate([t, w], 1).astype(np.float32)

    def _upload_meshes(self):
        for d in self._draws:
            GL.glDeleteVertexArrays(1, [d["vao"]])
            GL.glDeleteBuffers(2, [d["vbo"], d["ebo"]])
        self._draws = []
        for m in self.meshes:
            inter = np.ascontiguousarray(np.concatenate([m["pos"], m["nrm"], m["uv"], self._tangents(m)], 1)
                                         .astype(np.float32))
            idx = np.ascontiguousarray(m["idx"].astype(np.uint32))
            vao = GL.glGenVertexArrays(1)
            GL.glBindVertexArray(vao)
            vbo, ebo = GL.glGenBuffers(2)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, vbo)
            GL.glBufferData(GL.GL_ARRAY_BUFFER, inter.nbytes, inter, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ELEMENT_ARRAY_BUFFER, ebo)
            GL.glBufferData(GL.GL_ELEMENT_ARRAY_BUFFER, idx.nbytes, idx, GL.GL_STATIC_DRAW)
            for loc, size, off in ((0, 3, 0), (1, 3, 12), (2, 2, 24), (3, 4, 32)):
                GL.glEnableVertexAttribArray(loc)
                GL.glVertexAttribPointer(loc, size, GL.GL_FLOAT, False, 48, ctypes.c_void_p(off))
            GL.glBindVertexArray(0)
            self._draws.append(dict(vao=vao, vbo=vbo, ebo=ebo, count=len(idx), image=m["image"],
                                    material=m.get("material", {})))
        self._mesh_dirty = False

    def _upload_textures(self):
        for idx, rects in list(self._sub_dirty.items()):
            tex = self._gl_tex.get(idx)
            img = self.images.get(idx)
            if tex is None or img is None or idx in self._dirty_tex:
                continue
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            for (y0, y1, x0, x1) in rects:
                if y1 > y0 and x1 > x0:
                    GL.glTexSubImage2D(GL.GL_TEXTURE_2D, 0, int(x0), int(y0), int(x1 - x0), int(y1 - y0),
                                       GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, np.ascontiguousarray(img[y0:y1, x0:x1]))
        self._sub_dirty.clear()
        for idx in list(self._dirty_tex):
            if isinstance(idx, tuple):
                img = self.normal_images.get(idx[1])
                if img is None:
                    tex = self._gl_tex.pop(idx, None)
                    if tex is not None:
                        GL.glDeleteTextures(1, [tex])
                    continue
            else:
                img = self.images.get(idx)
            if img is None:
                continue
            tex = self._gl_tex.get(idx)
            if tex is None:
                tex = GL.glGenTextures(1)
                self._gl_tex[idx] = tex
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
            GL.glPixelStorei(GL.GL_UNPACK_ALIGNMENT, 1)
            h, w = img.shape[:2]
            GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE,
                            np.ascontiguousarray(img))
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_REPEAT)
            GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_REPEAT)
        self._dirty_tex.clear()

    def _camera(self):
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        eye = self.target + self.dist * np.array([math.cos(pitch) * math.sin(yaw), math.sin(pitch),
                                                  math.cos(pitch) * math.cos(yaw)], np.float32)
        w, h = max(self.width(), 1), max(self.height(), 1)
        proj = perspective(40, w / h, self.radius * 0.01, self.dist + self.radius * 20)
        return proj @ look_at(eye, self.target), eye

    def paintGL(self):
        GL.glClearColor(*self.bg, 1)
        GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
        if not self.ok:
            return
        if self._mesh_dirty:
            self._upload_meshes()
        if self._dirty_tex or self._sub_dirty:
            self._upload_textures()
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_CULL_FACE)
        mvp, eye = self._camera()
        if self.show_grid:
            GL.glUseProgram(self.gprog)
            s = self.radius * 3
            gm = np.eye(4, dtype=np.float32)
            gm[0, 0] = gm[1, 1] = gm[2, 2] = s
            gm[0, 3], gm[1, 3], gm[2, 3] = self.target[0], self.ground_y, self.target[2]
            GL.glUniformMatrix4fv(GL.glGetUniformLocation(self.gprog, "uMVP"), 1, GL.GL_TRUE, mvp @ gm)
            GL.glUniform4f(GL.glGetUniformLocation(self.gprog, "uColor"), 0.3, 0.32, 0.38, 1)
            GL.glBindVertexArray(self.gvao)
            GL.glDrawArrays(GL.GL_LINES, 0, self.grid_count)
        GL.glUseProgram(self.prog)
        loc = lambda n: GL.glGetUniformLocation(self.prog, n)  # noqa: E731
        GL.glUniformMatrix4fv(loc("uMVP"), 1, GL.GL_TRUE, mvp)
        GL.glUniform1i(loc("uLit"), 1 if self.lit else 0)
        fwd = eye - self.target
        fwd = fwd / max(np.linalg.norm(fwd), 1e-8)
        right = np.cross([0, 1, 0], fwd)
        right = right / max(np.linalg.norm(right), 1e-8)
        ld = fwd + np.array([0, 0.9, 0]) + right * 0.6  # key light above-left of the camera
        GL.glUniform3f(loc("uLightDir"), *[float(v) for v in ld])
        GL.glUniform1i(loc("uTex"), 0)
        GL.glUniform1i(loc("uNrmTex"), 1)
        GL.glUniform1i(loc("uFilter"), int(self.filter_mode))
        GL.glActiveTexture(GL.GL_TEXTURE0)
        blend = []
        for d in self._draws:
            if d["material"].get("alphaMode") == "BLEND":
                blend.append(d)
            else:
                self._draw(d, loc)
        if blend:
            GL.glEnable(GL.GL_BLEND)
            GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
            GL.glDepthMask(False)
            for d in blend:
                self._draw(d, loc)
            GL.glDepthMask(True)
            GL.glDisable(GL.GL_BLEND)
        if self.highlight and self.show_highlight:
            self._draw_outline(mvp)
        GL.glBindVertexArray(0)

    def _draw_outline(self, mvp):
        """Wireframe over the selected groups' meshes (drawn on top, slightly see-through)."""
        GL.glUseProgram(self.gprog)
        GL.glUniformMatrix4fv(GL.glGetUniformLocation(self.gprog, "uMVP"), 1, GL.GL_TRUE, mvp)
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_LINE)
        GL.glDepthFunc(GL.GL_LEQUAL)
        col = GL.glGetUniformLocation(self.gprog, "uColor")
        for passno, (alpha, depth) in enumerate(((0.25, False), (0.9, True))):
            # faint pass ignores depth (shows hidden parts), strong pass only where visible
            if depth:
                GL.glEnable(GL.GL_DEPTH_TEST)
            else:
                GL.glDisable(GL.GL_DEPTH_TEST)
            GL.glUniform4f(col, 0.95, 0.6, 0.35, alpha)
            for i, d in enumerate(self._draws):
                if i in self.highlight:
                    GL.glBindVertexArray(d["vao"])
                    GL.glDrawElements(GL.GL_TRIANGLES, d["count"], GL.GL_UNSIGNED_INT, None)
        GL.glPolygonMode(GL.GL_FRONT_AND_BACK, GL.GL_FILL)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDisable(GL.GL_BLEND)

    def _draw(self, d, loc):
        mat = d["material"]
        tex = self._gl_tex.get(d["image"])
        ntex = self._gl_tex.get(("n", d["image"]))
        GL.glUniform1i(loc("uHasNrm"), 1 if ntex is not None else 0)
        if ntex is not None:
            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, ntex)
            GL.glActiveTexture(GL.GL_TEXTURE0)
        GL.glUniform1i(loc("uHasTex"), 1 if tex is not None else 0)
        if tex is not None:
            GL.glBindTexture(GL.GL_TEXTURE_2D, tex)
        GL.glUniform1i(loc("uAlphaMode"), {"OPAQUE": 0, "MASK": 1, "BLEND": 2}.get(mat.get("alphaMode", "OPAQUE"), 0))
        GL.glUniform1f(loc("uCutoff"), float(mat.get("alphaCutoff", 0.5)))
        GL.glUniform4f(loc("uFactor"), *[float(v) for v in mat.get("baseColorFactor", [1, 1, 1, 1])])
        GL.glBindVertexArray(d["vao"])
        GL.glDrawElements(GL.GL_TRIANGLES, d["count"], GL.GL_UNSIGNED_INT, None)

    # ---------------------------------------------------------------- input
    def _emit_paint(self, e, phase):
        hit = self.pick(e.position().x(), e.position().y())
        alt = bool(e.modifiers() & Qt.AltModifier)
        if hit is not None:
            self.paintRequest.emit(hit[0], hit[1], hit[2], phase, alt)
        elif phase == "release":
            self.paintRequest.emit(-1, 0.0, 0.0, "release", alt)

    def mousePressEvent(self, e):
        self._last = e.position().toPoint()
        self._press_pos = self._last if (e.button() == Qt.LeftButton and not self.paint_mode) else None
        if self.paint_mode and e.button() == Qt.LeftButton:
            self._painting = True
            self._emit_paint(e, "press")

    def mouseReleaseEvent(self, e):
        if self._press_pos is not None and e.button() == Qt.LeftButton:
            d = e.position().toPoint() - self._press_pos
            self._press_pos = None
            if abs(d.x()) + abs(d.y()) <= 3:  # a click, not an orbit drag
                add = bool(e.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier))
                self.meshClicked.emit(self.pick_mesh(e.position().x(), e.position().y()), add)
        if self._painting and e.button() == Qt.LeftButton:
            self._painting = False
            self._emit_paint(e, "release")

    def mouseMoveEvent(self, e):
        p = e.position().toPoint()
        dx, dy = p.x() - self._last.x(), p.y() - self._last.y()
        if self._painting:
            # sample the stroke along the on-screen mouse path (every ~2 px) so fast strokes stay solid
            # without joining far-apart texture points
            alt = bool(e.modifiers() & Qt.AltModifier)
            x0, y0 = self._last.x(), self._last.y()
            n = max(1, int(max(abs(dx), abs(dy)) / 2))
            for k in range(1, n + 1):
                hit = self.pick(x0 + dx * k / n, y0 + dy * k / n)
                if hit is not None:
                    self.paintRequest.emit(hit[0], hit[1], hit[2], "move", alt)
            self._last = p
            return
        self._last = p
        if self.paint_mode and e.buttons() & Qt.RightButton:  # Blockbench style: right-drag orbits
            self.yaw -= dx * 0.4
            self.pitch = max(-89, min(89, self.pitch + dy * 0.4))
        elif e.buttons() & Qt.LeftButton and not (e.modifiers() & Qt.ShiftModifier):
            self.yaw -= dx * 0.4
            self.pitch = max(-89, min(89, self.pitch + dy * 0.4))
        elif e.buttons() & (Qt.MiddleButton | Qt.RightButton | Qt.LeftButton):
            yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
            right = np.array([math.cos(yaw), 0, -math.sin(yaw)], np.float32)
            up = np.array([-math.sin(pitch) * math.sin(yaw), math.cos(pitch), -math.sin(pitch) * math.cos(yaw)],
                          np.float32)
            k = self.dist * 0.0015
            self.target += (-dx * right + dy * up) * k
        self.update()

    def wheelEvent(self, e):
        self.dist *= 0.9 ** (e.angleDelta().y() / 120)
        self.dist = max(self.radius * 0.05, min(self.dist, self.radius * 50))
        self.update()

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_F:
            self.frame()
        else:
            super().keyPressEvent(e)


# --------------------------------------------------------------------------- preview meshes for plain images
PREVIEW_MESHES = ["Plane", "Cube", "Sphere"]


def preview_mesh(kind="Plane", aspect=1.0):
    mat = {"alphaMode": "MASK", "alphaCutoff": 0.5}
    if kind == "Cube":
        pos, nrm, uv, idx = [], [], [], []
        for n, u, v in [((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
                        ((1, 0, 0), (0, 0, -1), (0, 1, 0)), ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
                        ((0, 1, 0), (1, 0, 0), (0, 0, -1)), ((0, -1, 0), (1, 0, 0), (0, 0, 1))]:
            n, u, v = map(np.array, (n, u, v))
            base = len(pos)
            for a, b, tu, tv in [(-1, 1, 0, 0), (1, 1, 1, 0), (1, -1, 1, 1), (-1, -1, 0, 1)]:
                pos.append(n + a * u + b * v)
                nrm.append(n)
                uv.append([tu, tv])
            idx += [base, base + 2, base + 1, base, base + 3, base + 2]
        return [dict(pos=np.array(pos, np.float32), nrm=np.array(nrm, np.float32), uv=np.array(uv, np.float32),
                     idx=np.array(idx, np.uint32), image=0, material=mat)]
    if kind == "Sphere":
        nu, nv = 64, 32
        u = np.linspace(0, 1, nu + 1)
        v = np.linspace(0, 1, nv + 1)
        uu, vv = np.meshgrid(u, v)
        th, ph = uu * 2 * np.pi, vv * np.pi
        p = np.stack([np.sin(ph) * np.sin(th), np.cos(ph), np.sin(ph) * np.cos(th)], -1).reshape(-1, 3)
        idx = []
        for j in range(nv):
            for i in range(nu):
                a = j * (nu + 1) + i
                b = a + nu + 1
                idx += [a, b, a + 1, a + 1, b, b + 1]
        return [dict(pos=p.astype(np.float32), nrm=p.astype(np.float32),
                     uv=np.stack([uu.ravel() * 2, vv.ravel()], -1).astype(np.float32),
                     idx=np.array(idx, np.uint32), image=0, material=mat)]
    w = aspect
    pos = np.array([[-w, 2, 0], [w, 2, 0], [w, 0, 0], [-w, 0, 0]], np.float32)
    return [dict(pos=pos, nrm=np.tile([[0, 0, 1]], (4, 1)).astype(np.float32),
                 uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32),
                 idx=np.array([0, 3, 2, 0, 2, 1], np.uint32), image=0, material=mat)]
