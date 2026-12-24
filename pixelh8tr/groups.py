"""Per-group settings.

A model's groups are its glTF nodes that have children (Blockbench exports each outliner group as one). Each
group can override any filter setting; a group without its own value for a key inherits it from its parent
group, and top-level groups inherit from the whole-model settings. Settings that define the shared pixel grid
or the file as a whole (GLOBAL_KEYS) always come from the whole-model settings, so pixels line up across a
texture that several groups share.

Overrides are stored as {group path: {setting: value}}, with paths like "Head/Eyes/lefteye".
"""
from dataclasses import dataclass, field, asdict

from . import pipeline as PL

ROOT = ""  # path of the whole model

GLOBAL_KEYS = frozenset({
    # the pixel grid and working resolution (shared by every group on a texture)
    "pixelate", "size_mode", "pixel_w", "pixel_h", "grid_w", "grid_h", "lock_square",
    "working_res", "output_size", "output_mult",
    # texture-wide editing
    "seamless", "seamless_method", "seamless_width",
    # other glTF channels and generated maps follow the base color grid of the whole texture
    "normal_mode", "mr_mode", "occlusion_mode", "emissive_mode", "aux_levels",
    "maps_source", "nm_enable", "nm_strength", "nm_filter", "nm_invert_r", "nm_invert_g",
    "height_source", "height_contrast", "height_blur", "height_invert",
    "ao_map_enable", "ao_map_strength", "ao_map_radius", "rough_enable", "rough_base", "rough_contrast",
    "rough_invert", "maps_wrap", "embed_maps",
    # export / palette sharing
    "force_nearest", "gltf_filter", "gen_shared",
})

# settings that decide which palette a group quantizes to: groups that agree on these share one palette
PALETTE_KEYS = ("quant_mode", "lut_source", "lut_preset", "lut_path", "gen_count", "gen_init", "gen_iterations",
                "gen_space", "gen_luma_weight", "gen_seed", "gen_sort")


@dataclass
class Group:
    path: str
    name: str
    parent: str            # parent path (ROOT for top-level groups)
    depth: int
    children: list = field(default_factory=list)   # child group paths
    meshes: list = field(default_factory=list)     # indices into Project.meshes owned directly by this group


def build_tree(doc, meshes):
    """Group tree of a glTF document. Returns (groups: {path: Group} in outliner order, mesh_group: [path])."""
    js = doc.json if doc is not None else {}
    nodes = js.get("nodes", [])
    scenes = js.get("scenes", [])
    roots = scenes[js.get("scene", 0)]["nodes"] if scenes else \
        [i for i in range(len(nodes)) if not any(i in n.get("children", []) for n in nodes)]
    groups = {ROOT: Group(ROOT, "Whole Model", ROOT, 0)}
    node_group = {}

    def walk(ni, parent_path, depth):
        n = nodes[ni]
        kids = n.get("children", [])
        if kids:  # a group
            base = (n.get("name") or f"group {ni}").replace("/", "_")
            name, k = base, 2
            while (f"{parent_path}/{name}" if parent_path else name) in groups:
                name, k = f"{base} ({k})", k + 1
            path = f"{parent_path}/{name}" if parent_path else name
            groups[path] = Group(path, name, parent_path, depth + 1)
            groups[parent_path].children.append(path)
            node_group[ni] = path
            for c in kids:
                walk(c, path, depth + 1)
        else:
            node_group[ni] = parent_path

    for r in roots:
        walk(r, ROOT, 0)
    mesh_group = []
    for i, m in enumerate(meshes):
        path = node_group.get(m.get("node"), ROOT)
        mesh_group.append(path)
        groups[path].meshes.append(i)
    return groups, mesh_group


def ancestors(path):
    """Group paths from the top-level group down to `path` itself (ROOT excluded)."""
    if not path:
        return []
    parts = path.split("/")
    return ["/".join(parts[:i + 1]) for i in range(len(parts))]


def subtree(groups, path):
    """`path` and every group below it."""
    out = [path]
    for c in groups[path].children if path in groups else []:
        out += subtree(groups, c)
    return out


def clean(overrides):
    """Drop empty entries and global keys (they always come from the whole-model settings)."""
    out = {}
    for path, d in (overrides or {}).items():
        d = {k: v for k, v in d.items() if k not in GLOBAL_KEYS}
        if path and d:
            out[path] = d
    return out


def resolve(base: PL.Settings, overrides, path):
    """Effective settings of a group: whole-model settings, then each ancestor's overrides, then its own."""
    if not overrides or not path:
        return base.copy()
    d = asdict(base)
    for p in ancestors(path):
        for k, v in overrides.get(p, {}).items():
            if k in d and k not in GLOBAL_KEYS:
                d[k] = v
    return PL.Settings.from_dict(d)


def own_value(overrides, path, key):
    """True if `path` sets `key` itself (rather than inheriting it)."""
    return key in (overrides or {}).get(path, {})


def palette_key(s: PL.Settings):
    return tuple(getattr(s, k) for k in PALETTE_KEYS)
