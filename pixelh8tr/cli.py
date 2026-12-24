"""Command line / batch processing.

  python -m pixelh8tr --cli model.glb -p preset.json -o out.glb
  python -m pixelh8tr --cli models_folder -p preset.json -o out_folder
"""
import argparse
import glob
import json
import os

from . import pipeline as PL
from .project import Project, MODEL_EXTS, IMAGE_EXTS


def load_settings(path):
    """-> (settings, per-group overrides). Group overrides only apply to models that have those groups."""
    if not path:
        return PL.Settings(), {}
    d = json.load(open(path))
    return PL.Settings.from_dict(d.get("settings", d)), d.get("groups", {}) if "settings" in d else {}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pixelh8tr", description="Pixel-art filter for glTF/GLB models and images.")
    ap.add_argument("inputs", nargs="+", help="Files, folders or glob patterns (.glb .gltf .png ...)")
    ap.add_argument("-p", "--preset", help="Settings JSON (saved from the app via Presets > Save Preset, or a "
                                           "<model>.pixelh8tr.json sidecar)")
    ap.add_argument("-o", "--output", help="Output file (single input) or folder (several inputs). "
                                           "Default: <name>_px.<ext> next to each input")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="Override a setting, e.g. --set pixel_w=8 --set quant_mode='Generate Palette'")
    a = ap.parse_args(argv)

    s, groups = load_settings(a.preset)
    for kv in a.set:
        k, v = kv.split("=", 1)
        if not hasattr(s, k):
            ap.error(f"unknown setting {k}")
        cur = getattr(s, k)
        setattr(s, k, (v.lower() in ("1", "true", "yes")) if isinstance(cur, bool) else type(cur)(v.strip("'\"")))

    files = []
    for inp in a.inputs:
        if os.path.isdir(inp):
            files += [os.path.join(inp, f) for f in sorted(os.listdir(inp)) if f.lower().endswith(MODEL_EXTS + IMAGE_EXTS)
                      and "_px." not in f]
        else:
            files += glob.glob(inp) or [inp]
    if not files:
        ap.error("no input files")
    multi = len(files) > 1 or (a.output and os.path.isdir(a.output))
    if multi and a.output:
        os.makedirs(a.output, exist_ok=True)

    for f in files:
        proj = Project(f)
        out = proj.process(s, groups=groups)
        if a.output and not multi:
            dst = a.output
        elif a.output:
            dst = os.path.join(a.output, os.path.basename(proj.default_output_path()))
        else:
            dst = proj.default_output_path()
        proj.save(out, dst, s)
        print(f"{f} -> {dst}  ({len(out.images)} texture(s), {out.colors} colors, {out.ms:.0f} ms)")
    return 0
