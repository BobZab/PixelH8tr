"""One-click 'look' presets: combinations of surface detail, lighting, palette and dither settings
that turn flat-color textures into finished retro pixel art. Applied on top of current settings
(only the listed keys change), so your pixel size and texture choices are kept unless a look sets them."""

_BASE_FX = dict(fx_enable=True, bake=True, working_res="Auto", pixelate=True, size_mode="Pixel Size",
                lock_square=True, alpha_mode="Cutout (Threshold)", output_size="Pixel Grid (True Res)",
                light_type="Directional", rim_amount=0.0, height_gradient=0.0, light_bands=0, scratch_amount=0.0,
                edge_wear=0.0, color_variation=0.08, edge_highlight=0.0)

LOOKS = {
    "Flat (No Effects)": dict(pixelate=False, fx_enable=False, bake=False, quant_mode="None", dither_mode="None",
                              seamless=False, brightness=0.0, contrast=0.0, saturation=0.0, hue_shift=0.0,
                              gamma=1.0, alpha_mode="Keep (Pixelated)", working_res="Auto",
                              output_size="Original Size (Blocky)"),

    "Worn Metal Prop": dict(_BASE_FX, pixel_w=2, resample="Nearest Softer", softness=0.5,
                            edge_width=1.0, edge_wear=0.4, wear_breakup=0.8,
                            wear_color="#cfcac0", noise_amount=0.28, noise_scale=1.5, color_variation=0.12,
                            scratch_amount=0.6, dirt_amount=0.55, dirt_color="#3a2a1c", dirt_height=0.4,
                            light_azimuth=35, light_elevation=50, light_intensity=1.05, ambient=0.5,
                            ambient_color="#8a94b0", ground_color="#3a3028", ao_amount=0.8, ao_distance=0.25,
                            shadow_amount=0.6, spec_amount=0.45, spec_power=18, shadow_tint_amount=0.2,
                            quant_mode="Generate Palette", gen_count=48, gen_space="Oklab", map_space="Oklab",
                            gen_init="K-Means++", dither_mode="Ordered (2-Color Blend)",
                            dither_pattern="Bayer 4x4", dither_strength=1.0),

    "PS1 Prop (Soft Light)": dict(_BASE_FX, pixel_w=2, resample="Area Average",
                                  edge_width=1.0, noise_amount=0.12, noise_scale=3.0,
                                  dirt_amount=0.35, dirt_color="#251d18", dirt_height=0.3,
                                  light_type="Point", light_azimuth=-30, light_elevation=45, light_distance=2.2,
                                  light_falloff=0.7, light_intensity=1.15, ambient=0.45, ambient_color="#7d86b8",
                                  ground_color="#3b302a", ao_amount=0.75, ao_distance=0.3, shadow_amount=0.55,
                                  spec_amount=0.35, spec_power=12, rim_amount=0.12, shadow_tint_amount=0.3,
                                  quant_mode="Per Channel", bits_r=5, link_bits=True,
                                  dither_mode="Ordered", dither_pattern="Bayer 4x4", dither_strength=1.0),

    "Painted Wood / Felt": dict(_BASE_FX, pixel_w=2, resample="Nearest Softer", softness=0.6,
                                edge_width=1.0, edge_wear=0.3, wear_breakup=0.85,
                                wear_color="#8a6a48", noise_amount=0.22, noise_scale=2.0, color_variation=0.18,
                                dirt_amount=0.45, dirt_color="#2a1f17", dirt_height=0.5,
                                light_azimuth=40, light_elevation=60, light_intensity=1.0, ambient=0.55,
                                ambient_color="#8c90a8", ground_color="#3a2e24", ao_amount=0.8, ao_distance=0.3,
                                shadow_amount=0.65, spec_amount=0.12, spec_power=8, shadow_tint_amount=0.25,
                                quant_mode="Generate Palette", gen_count=32, gen_space="Oklab", map_space="Oklab",
                                dither_mode="Ordered (2-Color Blend)", dither_pattern="Bayer 4x4",
                                dither_strength=0.9),

    "Dirty & Rusty": dict(_BASE_FX, pixel_w=2, resample="Nearest Softer", softness=0.5,
                          edge_width=1.5, edge_wear=0.55, wear_breakup=0.9,
                          wear_color="#8a4a22", noise_amount=0.35, noise_scale=1.5, color_variation=0.2,
                          scratch_amount=0.4, dirt_amount=0.8, dirt_color="#3b2615", dirt_height=0.8,
                          light_azimuth=30, light_elevation=45, ambient=0.5, ambient_color="#80869c",
                          ground_color="#3a2a1e", ao_amount=0.85, ao_distance=0.3, shadow_amount=0.6,
                          spec_amount=0.2, spec_power=10,
                          quant_mode="Generate Palette", gen_count=32, dither_mode="Ordered (2-Color Blend)",
                          dither_pattern="Bayer 4x4", dither_strength=1.0),

    "Toon Bands": dict(_BASE_FX, pixel_w=2, resample="Nearest Neighbor",
                       edge_width=1.0, noise_amount=0.0, color_variation=0.0,
                       dirt_amount=0.2, dirt_color="#20182a", dirt_height=0.0,
                       light_azimuth=40, light_elevation=55, light_intensity=1.0, ambient=0.55,
                       ambient_color="#6a70b0", ground_color="#3a2c40", ao_amount=0.5, shadow_amount=0.8,
                       shadow_softness=0.0, spec_amount=0.3, spec_power=30, light_bands=3,
                       shadow_tint_amount=0.45, rim_amount=0.0,
                       quant_mode="Lookup Table", lut_source="Preset", lut_preset="Hue-Shift Ramps 96",
                       map_space="Oklab", dither_mode="None"),

    "Handheld 4-Color": dict(_BASE_FX, pixel_w=2, resample="Area Average",
                             edge_width=1.0, noise_amount=0.1, noise_scale=3,
                             dirt_amount=0.3, ao_amount=0.7, shadow_amount=0.7, spec_amount=0.3,
                             quant_mode="Lookup Table", lut_source="Preset", lut_preset="Handheld Green 4",
                             map_space="Oklab", map_luma_weight=2.0, dither_mode="Ordered",
                             dither_pattern="Bayer 4x4", dither_strength=1.0),

    "Lit Only (Keep My Colors)": dict(_BASE_FX, fx_enable=False, pixel_w=1, ao_amount=0.7, shadow_amount=0.6,
                                      spec_amount=0.2, ambient=0.55, quant_mode="Generate Palette",
                                      gen_count=48, dither_mode="Ordered (2-Color Blend)",
                                      dither_pattern="Bayer 4x4", dither_strength=0.8),

    # ---- styles in the spirit of games textured with a pixel filter (our own settings and palettes, generated
    # from your texture: no game's actual palette is used)
    "ULTRAKILL-Style (Metal)": dict(_BASE_FX, pixel_w=2, resample="Dominant (Keep Lines)",
                                           contrast=0.15, saturation=0.1,
                                           edge_width=1.0, edge_wear=0.25, wear_breakup=0.85, wear_color="#b8b0a0",
                                           noise_amount=0.2, noise_scale=2.0, color_variation=0.1,
                                           scratch_amount=0.3, dirt_amount=0.5, dirt_color="#2a1410", dirt_height=0.4,
                                           light_azimuth=30, light_elevation=50, light_intensity=0.8,
                                           light_color="#ffe6cc", ambient=0.6, ambient_color="#8a7a78",
                                           ground_color="#3a2420", ao_amount=0.6, ao_distance=0.25,
                                           shadow_amount=0.3, shadow_softness=0.0, spec_amount=0.15, spec_power=16,
                                           shadow_tint_amount=0.15,
                                           quant_mode="Generate Palette", gen_count=32, gen_space="Oklab",
                                           map_space="Oklab", gen_init="K-Means++",
                                           dither_mode="Ordered (2-Color Blend)", dither_pattern="Bayer 4x4",
                                           dither_strength=0.5),

    "Megabonk-Style (Bright & Chunky)": dict(_BASE_FX, pixel_w=4, resample="Nearest Neighbor",
                                             brightness=0.05, contrast=0.1, saturation=0.3,
                                             edge_width=1.0, noise_amount=0.08, noise_scale=3.0, color_variation=0.12,
                                             dirt_amount=0.15, dirt_color="#3a2e2a", dirt_height=0.3,
                                             light_azimuth=40, light_elevation=60, light_intensity=1.1,
                                             light_color="#fff8e8", ambient=0.65, ambient_color="#9ab8ff",
                                             ground_color="#5a4a3a", ao_amount=0.5, ao_distance=0.3,
                                             shadow_amount=0.4, shadow_softness=0.1, spec_amount=0.1, spec_power=10,
                                             rim_amount=0.1, shadow_tint_amount=0.2,
                                             quant_mode="Generate Palette", gen_count=16, gen_space="Oklab",
                                             map_space="Oklab", dither_mode="None"),

    "Boomer Shooter (Metal)": dict(_BASE_FX, pixel_w=2, resample="Nearest Neighbor",
                                     contrast=0.2, saturation=-0.1,
                                     edge_width=1.0, edge_wear=0.4, wear_breakup=0.9, wear_color="#a09888",
                                     noise_amount=0.35, noise_scale=1.5, color_variation=0.15, scratch_amount=0.5,
                                     dirt_amount=0.7, dirt_color="#241a12", dirt_height=0.6,
                                     light_azimuth=25, light_elevation=55, light_intensity=1.0, ambient=0.4,
                                     ambient_color="#7a7470", ground_color="#2a2018", ao_amount=0.8,
                                     ao_distance=0.3, shadow_amount=0.7, shadow_softness=0.0, spec_amount=0.1,
                                     spec_power=8, quant_mode="Generate Palette", gen_count=64, gen_space="Oklab",
                                     map_space="Oklab", dither_mode="None"),

    "Clean Pixelate (Palette Only)": dict(pixelate=True, size_mode="Pixel Size", pixel_w=2, lock_square=True,
                                          resample="Nearest Softer", softness=0.5, fx_enable=False, bake=False,
                                          working_res="Auto", alpha_mode="Cutout (Threshold)",
                                          output_size="Pixel Grid (True Res)", quant_mode="Generate Palette",
                                          gen_count=32, gen_space="Oklab", map_space="Oklab",
                                          dither_mode="Ordered (2-Color Blend)", dither_pattern="Bayer 4x4",
                                          dither_strength=0.5),
}
# organic versions: no edge wear or scratches (they reveal a grey 'bare metal' wear color, which looks like grey
# lines on skin, cloth or wood); grime stays, tinted warmer, and surfaces are less shiny
_ORGANIC = dict(edge_wear=0.0, scratch_amount=0.0, spec_amount=0.06, spec_power=8)
LOOKS["ULTRAKILL-Style (Organic)"] = dict(LOOKS["ULTRAKILL-Style (Metal)"], **_ORGANIC, noise_amount=0.25,
                                          color_variation=0.15, dirt_color="#3a1810")
LOOKS["Boomer Shooter (Organic)"] = dict(LOOKS["Boomer Shooter (Metal)"], **_ORGANIC, noise_amount=0.3,
                                         color_variation=0.18, dirt_amount=0.6, dirt_color="#2e1c12")
# keep each organic version right after its metal one in the picker
_order = list(LOOKS)
for _metal in ("ULTRAKILL-Style (Metal)", "Boomer Shooter (Metal)"):
    _org = _metal.replace("(Metal)", "(Organic)")
    _order.remove(_org)
    _order.insert(_order.index(_metal) + 1, _org)
LOOKS = {k: LOOKS[k] for k in _order}

# one-line descriptions shown under the One-Shots picker
LOOK_NOTES = {
    "Flat (No Effects)": "Turns everything off: the original texture, untouched.",
    "Worn Metal Prop": "Chipped edges, scratches and grime with a 48-color palette. For metal props.",
    "PS1 Prop (Soft Light)": "Soft point light, 15-bit color and Bayer dithering, like a PS1 prop.",
    "Painted Wood / Felt": "Soft, warm and slightly worn. For painted or cloth surfaces.",
    "Dirty & Rusty": "Heavy dirt and rust-colored wear. For old, abandoned things.",
    "Toon Bands": "Hard 3-step toon lighting with a hue-shifted palette.",
    "Handheld 4-Color": "Four shades of handheld-console green.",
    "Lit Only (Keep My Colors)": "Lighting and AO only, with 1-texel pixels, keeping your painted colors.",
    "ULTRAKILL-Style (Metal)": "Crisp in-game-res pixels, a 32-color palette from your texture, chipped grey "
                               "edges, scratches, grime and light dither. Mild bake: the engine lights it at runtime.",
    "ULTRAKILL-Style (Organic)": "Same gritty ULTRAKILL look for skin, flesh, cloth and wood: no grey edge wear or "
                                 "scratches, warmer grime, less shine.",
    "Megabonk-Style (Bright & Chunky)": "Big chunky pixels, punchy saturated colors, 16-color palette, soft "
                                       "sky light, no dither.",
    "Boomer Shooter (Metal)": "Gritty 90s FPS: high contrast, hard shadows, worn grey edges, scratches and a "
                              "64-color palette with no dither.",
    "Boomer Shooter (Organic)": "The 90s FPS look for characters and organic props: no grey edge wear or "
                                "scratches, warmer grime, less shine.",
    "Clean Pixelate (Palette Only)": "Just pixelate + a 32-color palette + light dither. No lighting or "
                                     "surface effects.",
}


def apply_look(settings, name):
    for k, v in LOOKS[name].items():
        if hasattr(settings, k):
            setattr(settings, k, type(getattr(settings, k))(v))  # keep field types (e.g. -30 -> -30.0)
