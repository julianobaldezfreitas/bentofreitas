import math
import os
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler
from mathutils.bvhtree import BVHTree

# Dynamic workspace root (folder containing /scripts)
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_BLEND = os.path.join(ROOT_DIR, "Estadio_Bento_Freitas_Blender.blend")
OUTPUT_GLB = os.path.join(ROOT_DIR, "Estadio_Bento_Freitas_Blender.glb")

# ---------------------------------------------------------------------------
# Real-World Georeferencing (from OpenStreetMap + Google Maps Satellite/Street View)
# Pitch center: lat = -31.7710590, lon = -52.3324887 (Pelotas, RS, Brazil)
# True pitch long-axis azimuth: 19.585 deg clockwise from True North (+Y)
# World coordinates (meters): +X = East, +Y = North, +Z = Up
# Stadium local coordinates (u, v): u = ESE (across pitch), v = NNE (along pitch)
# ---------------------------------------------------------------------------
PITCH_AZIMUTH_DEG = 19.585
PITCH_AZIMUTH_RAD = math.radians(PITCH_AZIMUTH_DEG)
COS_AZ = math.cos(PITCH_AZIMUTH_RAD)
SIN_AZ = math.sin(PITCH_AZIMUTH_RAD)


def local_to_world(u, v):
    x = u * COS_AZ + v * SIN_AZ
    y = -u * SIN_AZ + v * COS_AZ
    return (x, y)


def world_to_local(x, y):
    u = x * COS_AZ - y * SIN_AZ
    v = x * SIN_AZ + y * COS_AZ
    return (u, v)


# Open-Meteo Elevation Heightfield (5x5 grid, 90m spacing around pitch center)
DEM_ELEV_GRID = np.array([
    [4.0, 4.0, 4.0, 3.0, 4.0],
    [4.0, 4.0, 3.0, 3.0, 4.0],
    [4.0, 4.0, 2.0, 2.0, 3.0],
    [4.0, 3.0, 5.0, 3.0, 3.0],
    [5.0, 4.0, 3.0, 2.0, 3.0],
], dtype=np.float32)

# Exact OSM Canal do Pepino centerline in world meters (x=East, y=North), clipped to North & South map cuts
CANAL_POLYLINE = [
    (92.24, 146.80),
    (93.2, 129.8),
    (95.6, 104.1),
    (107.7, -59.9),
    (114.9, -181.3),
    (117.88, -217.35),
]


def dist_point_to_polyline(px, py, poly):
    best_d = 1e9
    for i in range(len(poly) - 1):
        ax, ay = poly[i]
        bx, by = poly[i + 1]
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        t = 0.0 if l2 < 1e-9 else max(0.0, min(1.0, ((px - ax) * abx + (py - ay) * aby) / l2))
        cx, cy = ax + t * abx, ay + t * aby
        d = math.hypot(px - cx, py - cy)
        if d < best_d:
            best_d = d
    return best_d


def sample_dem_micro_relief(x, y):
    fx = max(0.0, min(3.999, (x + 180.0) / 90.0))
    fy = max(0.0, min(3.999, (y + 180.0) / 90.0))
    ix, iy = int(fx), int(fy)
    tx, ty = fx - ix, fy - iy
    e00 = DEM_ELEV_GRID[iy, ix]
    e10 = DEM_ELEV_GRID[iy, ix + 1]
    e01 = DEM_ELEV_GRID[iy + 1, ix]
    e11 = DEM_ELEV_GRID[iy + 1, ix + 1]
    elev = (e00 * (1 - tx) + e10 * tx) * (1 - ty) + (e01 * (1 - tx) + e11 * tx) * ty
    u, v = world_to_local(x, y)
    pad_dist = max(0.0, abs(u) - 148.0, abs(v) - 165.0)
    blend = min(1.0, pad_dist / 50.0)
    return float((elev - 3.0) * 0.18 * blend)


# ---------------------------------------------------------------------------
# Helpers: Materials & Procedural Street-View Textures
# ---------------------------------------------------------------------------

def make_material(name, color, roughness=0.8, metallic=0.0, emission=None, emission_strength=0.0, alpha=1.0):
    mat = bpy.data.materials.new(name=name)
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
    return mat


def _make_packed_tex_material(name, img_name, arr_rgba, roughness=0.85, metallic=0.0, emission_strength=0.0):
    h, w, _ = arr_rgba.shape
    img = bpy.data.images.new(img_name, width=w, height=h, alpha=False)
    img.pixels.foreach_set(arr_rgba.ravel())
    img.pack()
    mat = bpy.data.materials.new(name=name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if emission_strength > 0.0:
        if "Emission Color" in bsdf.inputs:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        elif "Emission" in bsdf.inputs:
            nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission"])
        if "Emission Strength" in bsdf.inputs:
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def _bilinear_noise(rng, gh, gw, out_h, out_w):
    """Fast vectorized bilinear-interpolated multi-scale noise in [-1, 1]."""
    grid = rng.uniform(-1.0, 1.0, size=(gh, gw)).astype(np.float32)
    ys = np.linspace(0.0, gh - 1.001, out_h, dtype=np.float32)
    xs = np.linspace(0.0, gw - 1.001, out_w, dtype=np.float32)
    yi = ys.astype(np.int32)
    xi = xs.astype(np.int32)
    yf = (ys - yi)[:, None]
    xf = (xs - xi)[None, :]
    g00 = grid[yi[:, None], xi[None, :]]
    g01 = grid[yi[:, None], xi[None, :] + 1]
    g10 = grid[yi[:, None] + 1, xi[None, :]]
    g11 = grid[yi[:, None] + 1, xi[None, :] + 1]
    return (g00 * (1.0 - xf) + g01 * xf) * (1.0 - yf) + (g10 * (1.0 - xf) + g11 * xf) * yf


def make_pitch_texture(width=4096, height=2048):
    """Generates a 4096x2048 uniform natural olive-green football pitch with organic turf texture & fine FIFA lines."""
    plane_w, plane_h = 116.0, 78.0
    pitch_w, pitch_h = 105.0, 68.0
    xs = np.linspace(-plane_w / 2.0, plane_w / 2.0, width, dtype=np.float32)
    ys = np.linspace(-plane_h / 2.0, plane_h / 2.0, height, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    rng = np.random.default_rng(42)
    # Multi-scale organic olive/moss turf mottling (no mowing stripes -> uniform turf color)
    macro = _bilinear_noise(rng, 44, 66, height, width) * 0.016
    meso = _bilinear_noise(rng, 160, 260, height, width) * 0.014
    blade = rng.normal(0.0, 0.016, size=(height, width)).astype(np.float32)
    mottle = macro + meso + blade

    # Uniform earthy olive-green palette matching Presidente Vargas / southern Brazil natural grass
    r = np.full((height, width), 0.156, dtype=np.float32) + mottle * 0.90 + macro * 0.40
    g = np.full((height, width), 0.263, dtype=np.float32) + mottle * 1.05
    b = np.full((height, width), 0.081, dtype=np.float32) + mottle * 0.45

    outside = (np.abs(X) > pitch_w / 2.0) | (np.abs(Y) > pitch_h / 2.0)
    r = np.where(outside, r * 0.96, r)
    g = np.where(outside, g * 0.97, g)
    b = np.where(outside, b * 0.96, b)

    # Fine anti-aliased off-white chalk lines (~9.5cm FIFA width matching reference!)
    hw, hh = pitch_w / 2.0, pitch_h / 2.0
    lw_pad = 0.06
    line_dist = np.full((height, width), 10.0, dtype=np.float32)

    def _upd(mask, d_expr):
        line_dist[mask] = np.minimum(line_dist[mask], d_expr[mask])

    _upd(np.abs(Y) <= hh + lw_pad, np.abs(np.abs(X) - hw))
    _upd(np.abs(X) <= hw + lw_pad, np.abs(np.abs(Y) - hh))
    _upd(np.abs(Y) <= hh, np.abs(X))
    dist_c = np.sqrt(X * X + Y * Y)
    line_dist = np.minimum(line_dist, np.abs(dist_c - 9.15))
    line_dist = np.minimum(line_dist, np.maximum(0.0, dist_c - 0.16))

    for side in (-1.0, 1.0):
        gx = side * hw
        px_edge = side * (hw - 16.5)
        gx_small = side * (hw - 5.5)
        pen_spot_x = side * (hw - 11.0)
        _upd(np.abs(Y) <= 20.16 + lw_pad, np.abs(X - px_edge))
        _upd((X - gx) * (X - px_edge) <= 0.0, np.abs(np.abs(Y) - 20.16))
        _upd(np.abs(Y) <= 9.16 + lw_pad, np.abs(X - gx_small))
        _upd((X - gx) * (X - gx_small) <= 0.0, np.abs(np.abs(Y) - 9.16))
        dist_p = np.sqrt((X - pen_spot_x) ** 2 + Y ** 2)
        line_dist = np.minimum(line_dist, np.maximum(0.0, dist_p - 0.14))
        outside_box = (X < px_edge) if side > 0 else (X > px_edge)
        _upd(outside_box, np.abs(dist_p - 9.15))
        for cy in (-hh, hh):
            dist_corner = np.sqrt((X - gx) ** 2 + (Y - cy) ** 2)
            inside_field = (np.abs(X) <= hw) & (np.abs(Y) <= hh)
            _upd(inside_field, np.abs(dist_corner - 1.0))

    line_alpha = np.clip(1.0 - (line_dist - 0.036) / 0.024, 0.0, 1.0)
    chalk_noise = blade * 0.30
    cr = np.clip(0.88 + chalk_noise, 0.76, 0.95)
    cg = np.clip(0.89 + chalk_noise, 0.77, 0.96)
    cb = np.clip(0.85 + chalk_noise, 0.73, 0.93)
    r = np.clip(r * (1.0 - line_alpha) + cr * line_alpha, 0.0, 1.0)
    g = np.clip(g * (1.0 - line_alpha) + cg * line_alpha, 0.0, 1.0)
    b = np.clip(b * (1.0 - line_alpha) + cb * line_alpha, 0.0, 1.0)
    rgba = np.stack([r, g, b, np.ones_like(r)], axis=-1).astype(np.float32)
    return _make_packed_tex_material("Mat_Pitch_Turf", "Pitch_FIFA_Texture", rgba, roughness=0.95)


def make_chair_steel_material():
    """Sun-aged satin brick-red painted steel texture matching Estádio Bento Freitas Pavilhão Social chairs."""
    w, h = 256, 256
    rng = np.random.default_rng(2026)
    arr = np.ones((h, w, 4), dtype=np.float32)
    micro = rng.normal(0.0, 0.016, size=(h, w)).astype(np.float32)
    streak = rng.normal(0.0, 0.014, size=(1, w)).astype(np.float32)
    # Subtle powder-coat / sun-weathered paint tonal modulation in authentic coral-crimson range
    base_r = np.clip(0.71 + micro + streak * 0.8, 0.58, 0.82)
    base_g = np.clip(0.22 + micro * 0.55 + streak * 0.4, 0.14, 0.31)
    base_b = np.clip(0.18 + micro * 0.45 + streak * 0.35, 0.11, 0.27)
    arr[:, :, 0] = base_r
    arr[:, :, 1] = base_g
    arr[:, :, 2] = base_b
    return _make_packed_tex_material("Mat_Social_SeatRed", "Pav_Chair_PaintedSteel_Tex", arr, roughness=0.40, metallic=0.22)


def make_solar_panel_material():
    w, h = 256, 256
    arr = np.zeros((h, w, 4), dtype=np.float32)
    arr[:, :, :3] = (0.04, 0.08, 0.19)
    arr[:, :, 3] = 1.0
    arr[::16, :, :3] = (0.45, 0.52, 0.62)
    arr[:, ::32, :3] = (0.50, 0.56, 0.65)
    return _make_packed_tex_material("Mat_Solar_Panel", "Solar_Panel_Tex", arr, roughness=0.18, metallic=0.55)


def make_cobblestone_material():
    """Pelotas basalt paralelepípedo cobblestone texture 512x512 (vectorized)."""
    w, h = 512, 512
    rng = np.random.default_rng(77)
    rows, cols = 16, 8
    rh, cw = h // rows, w // cols
    yy, xx = np.mgrid[0:h, 0:w]
    ry = yy // rh
    off = (ry % 2) * (cw // 2)
    cx = ((xx + off) % w) // cw
    lx = (xx + off) % cw
    ly = yy % rh
    cell_shade = rng.uniform(0.22, 0.36, size=(rows, cols)).astype(np.float32)
    cell_r = rng.uniform(0.94, 1.06, size=(rows, cols)).astype(np.float32)
    cell_b = rng.uniform(0.95, 1.08, size=(rows, cols)).astype(np.float32)
    grain = rng.normal(0.0, 0.020, size=(h, w)).astype(np.float32)
    shade = cell_shade[ry, cx] + grain
    seam = (lx < 3) | (ly < 3)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0] = np.where(seam, 0.13, np.clip(shade * cell_r[ry, cx], 0.08, 0.55))
    arr[:, :, 1] = np.where(seam, 0.13, np.clip(shade, 0.08, 0.55))
    arr[:, :, 2] = np.where(seam, 0.12, np.clip(shade * cell_b[ry, cx], 0.08, 0.55))
    return _make_packed_tex_material("Mat_Cobblestone", "Pelotas_Paralelepipedo_Tex", arr, roughness=0.92)


def make_ceramic_tile_material():
    """Beige square ceramic tile facade texture 512x512 (vectorized)."""
    w, h = 512, 512
    rng = np.random.default_rng(88)
    tile = 32
    nt = h // tile
    yy, xx = np.mgrid[0:h, 0:w]
    ry, cx = yy // tile, xx // tile
    var = rng.uniform(-0.028, 0.028, size=(nt, nt)).astype(np.float32)[ry, cx]
    micro = rng.normal(0.0, 0.008, size=(h, w)).astype(np.float32)
    seam = (xx % tile < 2) | (yy % tile < 2)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0] = np.where(seam, 0.40, np.clip(0.68 + var + micro, 0.45, 0.85))
    arr[:, :, 1] = np.where(seam, 0.36, np.clip(0.62 + var + micro, 0.40, 0.80))
    arr[:, :, 2] = np.where(seam, 0.31, np.clip(0.54 + var + micro, 0.35, 0.72))
    return _make_packed_tex_material("Mat_Beige_Tile", "Pelotas_BeigeTile_Tex", arr, roughness=0.68)


def make_white_square_tile_material():
    """Azulejo cerâmico branco quadrado 4x4 por tile com rejunte cinza escuro."""
    w, h = 512, 512
    rng = np.random.default_rng(188)
    tile = 128
    nt = h // tile
    yy, xx = np.mgrid[0:h, 0:w]
    ry, cx = yy // tile, xx // tile
    var = rng.uniform(-0.015, 0.015, size=(nt, nt)).astype(np.float32)[ry, cx]
    micro = rng.normal(0.0, 0.006, size=(h, w)).astype(np.float32)
    seam = (xx % tile < 4) | (yy % tile < 4)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0] = np.where(seam, 0.22, np.clip(0.84 + var + micro, 0.65, 0.94))
    arr[:, :, 1] = np.where(seam, 0.22, np.clip(0.83 + var + micro, 0.64, 0.93))
    arr[:, :, 2] = np.where(seam, 0.21, np.clip(0.79 + var + micro, 0.60, 0.90))
    return _make_packed_tex_material("Mat_Vest_Tile_Grid", "Vest_TileGrid_Tex", arr, roughness=0.22, metallic=0.05)


def make_white_pvc_ceiling_material():
    """Forro de PVC branco frisado/serrilhado com acabamento claro limpo."""
    w, h = 512, 512
    yy, _ = np.mgrid[0:h, 0:w]
    plank = 64
    phase = (yy % plank).astype(np.float32) / float(plank)
    groove = (phase < 0.06) | (phase > 0.94)
    shade = np.where(groove, 0.78, 0.95 - 0.03 * phase)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0] = shade
    arr[:, :, 1] = shade * 0.996
    arr[:, :, 2] = shade * 0.988
    return _make_packed_tex_material("Mat_Vest_PVC_Ceil", "Vest_PvcCeil_Tex", arr, roughness=0.45, metallic=0.04)


def make_brick_material():
    """Exposed orange/terracotta Pelotas brick wall texture 512x512 (vectorized)."""
    w, h = 512, 512
    rng = np.random.default_rng(99)
    rows, cols = 16, 8
    rh, cw = h // rows, w // cols
    yy, xx = np.mgrid[0:h, 0:w]
    ry = yy // rh
    off = (ry % 2) * (cw // 2)
    cx = ((xx + off) % w) // cw
    lx = (xx + off) % cw
    ly = yy % rh
    rc = rng.uniform(0.54, 0.72, size=(rows, cols)).astype(np.float32)[ry, cx]
    gc = rng.uniform(0.22, 0.34, size=(rows, cols)).astype(np.float32)[ry, cx]
    bc = rng.uniform(0.13, 0.21, size=(rows, cols)).astype(np.float32)[ry, cx]
    grain = rng.normal(0.0, 0.022, size=(h, w)).astype(np.float32)
    seam = (lx < 3) | (ly < 3)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0] = np.where(seam, 0.56, np.clip(rc + grain, 0.2, 0.88))
    arr[:, :, 1] = np.where(seam, 0.53, np.clip(gc + grain * 0.7, 0.1, 0.65))
    arr[:, :, 2] = np.where(seam, 0.48, np.clip(bc + grain * 0.5, 0.08, 0.55))
    return _make_packed_tex_material("Mat_Exposed_Brick", "Pelotas_Brick_Tex", arr, roughness=0.90)


def make_precast_panel_material():
    """Weathered horizontal modular precast concrete slab wall 512x512."""
    w, h = 512, 512
    rng = np.random.default_rng(101)
    arr = np.ones((h, w, 4), dtype=np.float32)
    noise = rng.normal(0.0, 0.026, size=(h, w)).astype(np.float32)
    streak = rng.normal(0.0, 0.024, size=(1, w)).astype(np.float32)
    base = np.clip(0.58 + noise + streak, 0.32, 0.76)
    arr[:, :, 0] = base
    arr[:, :, 1] = base * 0.99
    arr[:, :, 2] = base * 0.96
    for sy in range(0, h, 84):
        arr[sy:min(h, sy + 5), :, :3] *= 0.50
    return _make_packed_tex_material("Mat_Precast_Wall", "Precast_Panel_Tex", arr, roughness=0.93)


def make_dirt_road_material():
    """Unpaved sandy clay dirt road texture 512x512 for Rua João da Silva Silveira & Lot 694 access."""
    w, h = 512, 512
    rng = np.random.default_rng(144)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1, w - 1)
    v = yy / max(1, h - 1)
    patch = 0.032 * np.sin(u * 12.0 + v * 7.0) + 0.024 * np.cos(u * 23.0 - v * 17.0)
    pebble = rng.normal(0.0, 0.032, size=(h, w)).astype(np.float32)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0] = np.clip(0.45 + patch + pebble, 0.24, 0.66)
    arr[:, :, 1] = np.clip(0.34 + patch * 0.8 + pebble * 0.85, 0.18, 0.54)
    arr[:, :, 2] = np.clip(0.23 + patch * 0.6 + pebble * 0.70, 0.12, 0.42)
    return _make_packed_tex_material("Mat_Dirt_Road", "Pelotas_DirtRoad_Tex", arr, roughness=0.96)


def make_checker_paver_material():
    """Red-and-grey checkerboard concrete sidewalk pavers 512x512."""
    w, h = 512, 512
    rng = np.random.default_rng(202)
    sq = 64
    yy, xx = np.mgrid[0:h, 0:w]
    even = (((yy // sq) + (xx // sq)) % 2 == 0)
    grain = rng.normal(0.0, 0.018, size=(h, w)).astype(np.float32)
    seam = (xx % sq < 3) | (yy % sq < 3)
    arr = np.ones((h, w, 4), dtype=np.float32)
    r = np.where(even, 0.48, 0.56) + grain
    g = np.where(even, 0.22, 0.55) + grain
    b = np.where(even, 0.21, 0.52) + grain
    arr[:, :, 0] = np.where(seam, r * 0.65, np.clip(r, 0.1, 0.85))
    arr[:, :, 1] = np.where(seam, g * 0.65, np.clip(g, 0.1, 0.85))
    arr[:, :, 2] = np.where(seam, b * 0.65, np.clip(b, 0.1, 0.85))
    return _make_packed_tex_material("Mat_Checker_Paver", "BentoFreitas_CheckerPaver_Tex", arr, roughness=0.90)


def make_rollup_shutter_material():
    """Galvanized white corrugated metal roll-up shutter texture for entrance gates."""
    w, h = 256, 256
    rng = np.random.default_rng(303)
    yy, _ = np.mgrid[0:h, 0:w].astype(np.float32)
    rib = 0.86 + 0.07 * np.sin((yy / 10.0) * 2.0 * math.pi)
    noise = rng.normal(0.0, 0.014, size=(h, w)).astype(np.float32)
    v = np.clip(rib + noise, 0.68, 0.96)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0] = v
    arr[:, :, 1] = v
    arr[:, :, 2] = v * 0.98
    return _make_packed_tex_material("Mat_Shutter_White", "Entrance_Shutter_White_Tex", arr, roughness=0.48, metallic=0.35)


def make_entrance_wall_material():
    """Sun-weathered coral-red painted concrete texture for Estadio Bento Freitas main entrance."""
    w, h = 512, 256
    rng = np.random.default_rng(311)
    arr = np.ones((h, w, 4), dtype=np.float32)
    micro = rng.normal(0.0, 0.018, size=(h, w)).astype(np.float32)
    streak = rng.normal(0.0, 0.016, size=(1, w)).astype(np.float32)
    yy, _ = np.mgrid[0:h, 0:w].astype(np.float32)
    v_grad = 0.025 * (yy / max(1, h - 1))  # subtle brighter upper sun fade, darker lower splash
    arr[:, :, 0] = np.clip(0.75 + micro + streak + v_grad, 0.56, 0.88)
    arr[:, :, 1] = np.clip(0.24 + micro * 0.65 + streak * 0.5 + v_grad * 0.4, 0.14, 0.36)
    arr[:, :, 2] = np.clip(0.22 + micro * 0.60 + streak * 0.45 + v_grad * 0.4, 0.13, 0.33)
    return _make_packed_tex_material("Mat_Entrance_CoralRed", "Entrance_CoralRed_Tex", arr, roughness=0.84)


def make_pavilhao_window_material():
    """Realistic 4-pane sliding aluminum office window texture with vertical blinds & sky reflection."""
    w, h = 512, 160
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1, w - 1)
    v = yy / max(1, h - 1)  # 0 bottom .. 1 top

    # Cool sky-reflective dark interior glass gradient
    sky_refl = 0.08 + 0.18 * (v ** 1.35) + 0.04 * np.sin(u * 9.0 + v * 5.0)
    r = np.clip(0.08 + sky_refl * 0.55, 0.06, 0.34)
    g = np.clip(0.11 + sky_refl * 0.72, 0.09, 0.42)
    b = np.clip(0.15 + sky_refl * 0.92, 0.12, 0.54)

    # Vertical office blinds (persianas verticais) visible behind glass on side & right panes (as in Street View!)
    slat = 0.5 + 0.5 * np.sin(u * w * 0.65)
    blind_mask = (
        ((u >= 0.02) & (u <= 0.21))
        | ((u >= 0.56) & (u <= 0.97))
    ) & (v >= 0.05) & (v <= 0.95)
    blind_r = 0.56 + 0.09 * slat + 0.05 * v
    blind_g = 0.58 + 0.09 * slat + 0.06 * v
    blind_b = 0.61 + 0.08 * slat + 0.07 * v
    r = np.where(blind_mask, r * 0.32 + blind_r * 0.68, r)
    g = np.where(blind_mask, g * 0.32 + blind_g * 0.68, g)
    b = np.where(blind_mask, b * 0.32 + blind_b * 0.68, b)

    # Subtle internal pane sash overlap highlights (matches 4-leaf sliding windows)
    for pu in (0.245, 0.50, 0.755):
        stile = np.abs(u - pu) < 0.008
        r = np.where(stile, 0.76, r)
        g = np.where(stile, 0.78, g)
        b = np.where(stile, 0.80, b)

    # Top/bottom recessed track shadow
    track = (v < 0.05) | (v > 0.94)
    r = np.where(track, r * 0.42, r)
    g = np.where(track, g * 0.42, g)
    b = np.where(track, b * 0.42, b)

    arr = np.stack([r, g, b, np.ones_like(r)], axis=-1).astype(np.float32)
    return _make_packed_tex_material("Mat_Pavilhao_WinGlass", "Pavilhao_WinGlass_Tex", arr, roughness=0.14, metallic=0.22)


def make_frosted_glass_material():
    """Opaque whitish frosted glass texture for ground-floor Pavilhão Social ribbon windows."""
    w, h = 256, 128
    rng = np.random.default_rng(709)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    u = xx / max(1, w - 1)
    v = yy / max(1, h - 1)
    grain = rng.normal(0.0, 0.015, size=(h, w)).astype(np.float32)
    soft = 0.74 + 0.08 * (v ** 1.15) + 0.025 * np.sin(u * 10.0 + v * 4.0) + grain
    r = np.clip(soft - 0.01, 0.58, 0.90)
    g = np.clip(soft + 0.01, 0.60, 0.91)
    b = np.clip(soft + 0.03, 0.62, 0.93)
    border = (v < 0.04) | (v > 0.96)
    r = np.where(border, r * 0.78, r)
    g = np.where(border, g * 0.78, g)
    b = np.where(border, b * 0.78, b)
    arr = np.stack([r, g, b, np.ones_like(r)], axis=-1).astype(np.float32)
    return _make_packed_tex_material("Mat_Frosted_Glass", "Frosted_Glass_Tex", arr, roughness=0.46, metallic=0.06)


def _make_packed_asset_material(mat_name, img_name, rel_path, roughness=0.42, metallic=0.08):
    """Loads an asset image from scripts/assets/, packs it into .blend/.glb, and attaches Principled BSDF."""
    img_path = os.path.join(ROOT_DIR, "scripts", "assets", rel_path)
    if not os.path.isfile(img_path):
        return None
    img = bpy.data.images.load(img_path, check_existing=True)
    img.name = img_name
    img.pack()
    mat = bpy.data.materials.new(name=mat_name)
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def make_geb_crest_material():
    """Grêmio Esportivo Brasil (Xavante) official crest centered inside the black entrance plaque."""
    mat = _make_packed_asset_material("Mat_GEB_Crest", "GEB_Crest_Tex", "geb_crest_plaque.png", roughness=0.42, metallic=0.08)
    if mat is not None:
        return mat
    # Procedural fallback if asset PNG is ever missing
    w, h = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / (w - 1)) * 2.0 - 1.0
    ny = (yy / (h - 1)) * 2.0 - 1.0
    shield_w = np.where(ny >= 0.0, 0.74 * np.sqrt(np.clip(1.0 - np.maximum(0.0, ny - 0.58) * 1.4, 0.25, 1.0)), 0.74 * np.clip(np.maximum(0.0, 1.0 - (-ny) / 0.88) ** 1.35, 0.0, 1.0))
    inside_outer = (np.abs(nx) <= shield_w) & (ny <= 0.84) & (ny >= -0.84)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0:3] = 0.06
    arr[inside_outer, 0:3] = 0.76
    return _make_packed_tex_material("Mat_GEB_Crest", "GEB_Crest_Tex", arr, roughness=0.45, metallic=0.12)


def make_corner_flag_material():
    """Bandeira oficial do Grêmio Esportivo Brasil em atlas frente/verso (escudo legível e não espelhado nos dois lados)."""
    w, h_half = 768, 512
    h = h_half * 2

    def _render_flag_face(flip_crest_x=False):
        yy, xx = np.mgrid[0:h_half, 0:w].astype(np.float32)
        u = xx / float(w - 1)
        v = yy / float(h_half - 1)
        band = np.clip((v * 5.0).astype(np.int32), 0, 4)
        is_red = (band == 1) | (band == 3)
        weave = 0.012 * np.sin(xx * 0.9) * np.cos(yy * 0.9)

        face = np.ones((h_half, w, 4), dtype=np.float32)
        face[:, :, 0] = np.clip(np.where(is_red, 0.78, 0.035) + weave, 0.01, 0.98)
        face[:, :, 1] = np.clip(np.where(is_red, 0.055, 0.035) + weave * 0.5, 0.01, 0.98)
        face[:, :, 2] = np.clip(np.where(is_red, 0.065, 0.040) + weave * 0.5, 0.01, 0.98)

        # Bainha branca junto ao mastro (u <= 0.035 em ambos os lados!)
        hoist = u <= 0.035
        face[hoist, 0:3] = 0.91

        # Estrela branca de 5 pontas acima do escudo
        scx, scy = 0.515 * (w - 1), 0.805 * (h_half - 1)
        dx_s, dy_s = xx - scx, yy - scy
        rho = np.hypot(dx_s, dy_s)
        theta_top = (np.pi * 0.5 - np.arctan2(dy_s, dx_s)) % (2.0 * np.pi)
        ang = np.abs((theta_top % (2.0 * np.pi / 5.0)) - (np.pi / 5.0))
        r_out, r_in = 0.062 * h_half, 0.025 * h_half
        k_s = np.pi / 5.0
        denom = r_out * np.sin(k_s) * np.cos(ang) - (r_out * np.cos(k_s) - r_in) * np.sin(ang)
        r_max = (r_in * r_out * np.sin(k_s)) / np.maximum(denom, 1e-4)
        star_a = np.clip(1.0 - (rho - r_max) / 1.4, 0.0, 1.0)
        face[:, :, 0:3] = face[:, :, 0:3] * (1.0 - star_a[:, :, None]) + 0.96 * star_a[:, :, None]

        # Escudo oficial GEB centralizado (espelhado apenas no atlas do verso para ler GEB correto dos dois lados!)
        shield_path = os.path.join(ROOT_DIR, "public", "geb_crest_shield.png")
        if os.path.isfile(shield_path):
            sh_img = bpy.data.images.load(shield_path, check_existing=False)
            sw, sh = sh_img.size[0], sh_img.size[1]
            sh_arr = np.array(sh_img.pixels[:], dtype=np.float32).reshape((sh, sw, 4))
            bpy.data.images.remove(sh_img)
            crest_h = 0.54 * h_half
            crest_w = crest_h * (sw / float(max(1, sh)))
            ccx, ccy = 0.515 * (w - 1), 0.44 * (h_half - 1)
            if flip_crest_x:
                su = ((ccx + crest_w * 0.5) - xx) / crest_w * (sw - 1)
            else:
                su = (xx - (ccx - crest_w * 0.5)) / crest_w * (sw - 1)
            sv = (yy - (ccy - crest_h * 0.5)) / crest_h * (sh - 1)
            inside = (su >= 0.0) & (su <= sw - 1.001) & (sv >= 0.0) & (sv <= sh - 1.001)
            su_c = np.clip(su, 0.0, sw - 1.001)
            sv_c = np.clip(sv, 0.0, sh - 1.001)
            ix, iy = su_c.astype(np.int32), sv_c.astype(np.int32)
            fx, fy = (su_c - ix)[:, :, None], (sv_c - iy)[:, :, None]
            s_rgb_a = (
                sh_arr[iy, ix] * (1.0 - fx) * (1.0 - fy)
                + sh_arr[iy, ix + 1] * fx * (1.0 - fy)
                + sh_arr[iy + 1, ix] * (1.0 - fx) * fy
                + sh_arr[iy + 1, ix + 1] * fx * fy
            )
            ca = np.where(inside, s_rgb_a[:, :, 3], 0.0)[:, :, None]
            face[:, :, 0:3] = face[:, :, 0:3] * (1.0 - ca) + s_rgb_a[:, :, 0:3] * ca
        return face

    atlas = np.vstack([_render_flag_face(flip_crest_x=True), _render_flag_face(flip_crest_x=False)])
    mat = _make_packed_tex_material("Mat_CornerFlag", "GEB_CornerFlag_Tex", atlas, roughness=0.82, metallic=0.0)
    mat.use_backface_culling = True
    return mat


def make_chainlink_mesh_material():
    """Crisp dark galvanized diamond chain-link wire mesh (modelo tela/alambrado fino com abertura losangular)."""
    w, h = 512, 512
    arr = np.zeros((h, w, 4), dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cell = 64.0  # 8 diamond cells across 512px tile (losangos abertos e nítidos)
    d1 = np.abs(((xx + yy) % cell) - cell * 0.5)
    d2 = np.abs(((xx - yy) % cell) - cell * 0.5)
    dist = np.minimum(d1, d2)
    # Anti-aliased crisp thin gunmetal/iron wire (~7.5% fill, 100% transparent openings)
    wire_half_w = 2.3
    alpha = np.clip(1.0 - (dist - wire_half_w) / 1.15, 0.0, 1.0)
    core = np.clip(1.0 - dist / (wire_half_w + 0.5), 0.0, 1.0)
    shade = 0.12 + 0.15 * core
    arr[:, :, 0] = shade
    arr[:, :, 1] = shade * 1.02
    arr[:, :, 2] = shade * 1.05
    arr[:, :, 3] = alpha

    img = bpy.data.images.new("BentoFreitas_Chainlink_Tex", width=w, height=h, alpha=True)
    img.pixels.foreach_set(arr.ravel())
    img.pack()

    mat = bpy.data.materials.new(name="Mat_Chainlink_Mesh")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.45
    bsdf.inputs["Metallic"].default_value = 0.35
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    mat.use_backface_culling = False
    return mat


def make_goal_net_material():
    """Seamless 512x512 translucent square goal-net grid (fine light-gray nylon cords, 100% aligned corners)."""
    w, h = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cells = 4.0  # 4 cells per UV unit; paired with 1.7418 UV/m -> 14.35cm square cells (17x51x14 FIFA box)
    pitch = w / cells
    fx = np.mod(xx + pitch * 0.5, pitch) - pitch * 0.5
    fy = np.mod(yy + pitch * 0.5, pitch) - pitch * 0.5
    dist = np.minimum(np.abs(fx), np.abs(fy))

    cord_hw = 3.2
    alpha = 0.78 * np.clip(1.0 - (dist - cord_hw) / 2.2, 0.0, 1.0)
    core = np.clip(1.0 - dist / (cord_hw + 0.8), 0.0, 1.0)
    shade = 0.74 + 0.14 * core

    arr = np.zeros((h, w, 4), dtype=np.float32)
    arr[:, :, 0] = shade
    arr[:, :, 1] = shade
    arr[:, :, 2] = shade * 0.98
    arr[:, :, 3] = alpha

    img = bpy.data.images.new("BentoFreitas_GoalNet_Tex", width=w, height=h, alpha=True)
    img.pixels.foreach_set(arr.ravel())
    img.pack()

    mat = bpy.data.materials.new(name="Mat_Goal_Net")
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Metallic"].default_value = 0.0
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    mat.use_backface_culling = False
    return mat


def make_gate_sign_material(num_str):
    """Circular numbered gate emblem ('10', '11') painted on the precast concrete wall (Street View verified)."""
    w, h = 512, 512
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / (w - 1)) * 2.0 - 1.0
    ny = (yy / (h - 1)) * 2.0 - 1.0
    r = np.sqrt(nx * nx + ny * ny)

    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0:3] = (0.60, 0.59, 0.55)
    white_disc = r <= 0.86
    red_ring = (r >= 0.72) & (r <= 0.86)
    arr[white_disc, 0:3] = (0.93, 0.92, 0.90)
    arr[red_ring, 0:3] = (0.72, 0.11, 0.11)

    num_mask = np.zeros((h, w), dtype=bool)
    digit_centers = (-0.23, 0.23)
    for ch, cx in zip(num_str, digit_centers):
        if ch == "1":
            num_mask |= (np.abs(nx - cx) <= 0.085) & (ny >= -0.42) & (ny <= 0.42)
            num_mask |= (nx >= cx - 0.20) & (nx <= cx) & (ny >= 0.24) & (ny <= 0.42) & ((ny - 0.24) >= 0.45 * (cx - nx - 0.08))
            num_mask |= (np.abs(nx - cx) <= 0.15) & (ny >= -0.42) & (ny <= -0.32)
        elif ch == "0":
            outer = (((nx - cx) / 0.22) ** 2 + (ny / 0.42) ** 2) <= 1.0
            inner = (((nx - cx) / 0.10) ** 2 + (ny / 0.26) ** 2) <= 1.0
            num_mask |= outer & (~inner)
    arr[num_mask, 0:3] = (0.72, 0.11, 0.11)
    return _make_packed_tex_material(f"Mat_Gate{num_str}_Sign", f"Gate{num_str}_Sign_Tex", arr, roughness=0.86, metallic=0.0)


def make_rodoil_logo_material():
    """Circular yellow-and-red RodOil droplet emblem on crisp white fascia background."""
    w, h = 256, 256
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / (w - 1)) * 2.0 - 1.0
    ny = (yy / (h - 1)) * 2.0 - 1.0
    r = np.sqrt(nx * nx + ny * ny)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0:3] = (0.94, 0.94, 0.93)
    disc = r <= 0.88
    arr[disc, 0:3] = (0.95, 0.74, 0.08)
    # Iconic red inner crescent/droplet accent
    swoop = disc & (((nx - 0.18) ** 2 + (ny + 0.14) ** 2 <= 0.56 ** 2) | ((nx + 0.25) < -0.55 * ny - 0.15)) & (r >= 0.22)
    arr[swoop, 0:3] = (0.76, 0.11, 0.13)
    return _make_packed_tex_material("Mat_RodOil_Logo", "RodOil_Logo_Tex", arr, roughness=0.45, metallic=0.05)


def make_bus_stop_sign_material():
    """Standard regulatory blue bus-stop sign with white inner frame & crisp front-view bus pictogram."""
    w, h = 512, 640
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / (w - 1)) * 2.0 - 1.0
    ny = (yy / (h - 1)) * 2.0 - 1.0

    blue = (0.05, 0.22, 0.56)
    white = (0.95, 0.96, 0.97)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0:3] = blue

    in_outer = (np.abs(nx) <= 0.89) & (np.abs(ny) <= 0.91)
    in_inner = (np.abs(nx) <= 0.81) & (np.abs(ny) <= 0.84)
    border = in_outer & (~in_inner)

    body = (np.abs(nx) <= 0.44) & (ny >= -0.34) & (ny <= 0.46)
    top_corner = (np.abs(nx) > 0.30) & (ny > 0.32) & (((np.abs(nx) - 0.30) ** 2 + (ny - 0.32) ** 2) > 0.14 ** 2)
    body &= (~top_corner)
    bumper = (np.abs(nx) <= 0.46) & (ny >= -0.40) & (ny < -0.34)
    wheels = ((np.abs(nx) >= 0.21) & (np.abs(nx) <= 0.41)) & (ny >= -0.58) & (ny < -0.40)
    mirrors = ((np.abs(nx) >= 0.48) & (np.abs(nx) <= 0.57)) & (ny >= 0.14) & (ny <= 0.30)
    mirror_arms = ((np.abs(nx) >= 0.43) & (np.abs(nx) <= 0.49)) & (ny >= 0.20) & (ny <= 0.24)
    bus_white = body | bumper | wheels | mirrors | mirror_arms

    dest_bar = (np.abs(nx) <= 0.20) & (ny >= 0.34) & (ny <= 0.41)
    windshield = (np.abs(nx) <= 0.36) & (np.abs(nx) >= 0.025) & (ny >= 0.00) & (ny <= 0.28)
    hl_l = (((nx + 0.29) / 0.080) ** 2 + ((ny + 0.20) / 0.068) ** 2) <= 1.0
    hl_r = (((nx - 0.29) / 0.080) ** 2 + ((ny + 0.20) / 0.068) ** 2) <= 1.0
    grille = (np.abs(nx) <= 0.13) & (((ny >= -0.25) & (ny <= -0.21)) | ((ny >= -0.18) & (ny <= -0.14)))
    bus_cutout = dest_bar | windshield | hl_l | hl_r | grille

    arr[border | (bus_white & (~bus_cutout)), 0:3] = white
    return _make_packed_tex_material("Mat_BusStop_Sign", "BusStop_Sign_Tex", arr, roughness=0.45, metallic=0.05)


def make_hazard_plank_material():
    """High-contrast 45-deg yellow and black chevron warning stripe material for road sawhorses."""
    w, h = 256, 64
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    phase = ((xx + yy) / 32.0) % 2.0
    arr = np.ones((h, w, 4), dtype=np.float32)
    yellow = (0.95, 0.72, 0.06)
    black = (0.07, 0.07, 0.08)
    arr[:, :, 0:3] = black
    arr[phase < 1.0, 0:3] = yellow
    return _make_packed_tex_material("Mat_Hazard_Plank", "Hazard_Plank_Tex", arr, roughness=0.68, metallic=0.04)


def make_proibido_tape_material():
    """High-visibility yellow/black warning tape and signboard texture reading 'PROIBIDO PASSAR'."""
    w, h = 1024, 128
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    arr = np.ones((h, w, 4), dtype=np.float32)
    yellow = (0.96, 0.75, 0.06)
    black = (0.06, 0.06, 0.07)
    red = (0.78, 0.09, 0.10)
    arr[:, :, 0:3] = yellow

    # Diagonal yellow/black hazard borders along top & bottom edges of the tape
    border_band = (yy < 20) | (yy >= h - 20)
    stripe = (((xx + yy) / 22.0) % 2.0) < 1.0
    arr[border_band & (~stripe), 0:3] = black

    # Bold red separator circle / prohibition badge on left edge of repeating tile
    cy, cx_icon, r_out, r_in = h * 0.5, 68.0, 31.0, 21.0
    dist_ic = np.sqrt((xx - cx_icon) ** 2 + (yy - cy) ** 2)
    ring = (dist_ic <= r_out) & (dist_ic >= r_in)
    slash = (dist_ic <= r_out - 2.0) & (np.abs((xx - cx_icon) + (yy - cy)) <= 4.5)
    arr[ring | slash, 0:3] = red

    font_5x7 = {
        "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
        "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
        "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
        "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
        "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
        "D": ["11110", "10001", "10001", "10001", "10001", "10001", "11110"],
        "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
        "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
        " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    }
    text = "PROIBIDO PASSAR"
    px_scale, py_scale = 8, 9
    char_step = 6 * px_scale + 6  # 54 px per character -> 15 chars = 810 px
    x0_start = 132
    y_bot = int((h - 7 * py_scale) * 0.5)
    for ci, ch in enumerate(text):
        glyph = font_5x7[ch]
        cx0 = x0_start + ci * char_step
        for r_i, row_str in enumerate(glyph):
            # Bitmap row 0 is top of glyph -> higher image row index in Blender packed image
            y_hi = y_bot + (7 - r_i) * py_scale
            y_lo = y_hi - py_scale
            for c_i, bit in enumerate(row_str):
                if bit == "1":
                    x_lo = cx0 + c_i * px_scale
                    arr[y_lo:y_hi, x_lo:x_lo + px_scale, 0:3] = black

    return _make_packed_tex_material("Mat_Proibido_Tape", "Proibido_Tape_Tex", arr, roughness=0.55, metallic=0.04)


_SCOREBOARD_FONT_5X7 = {
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "I": ["11111", "00100", "00100", "00100", "00100", "00100", "11111"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "X": ["10001", "01010", "00100", "00100", "01010", "10001", "10001"],
    "0": ["01110", "10011", "10101", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "º": ["01100", "10010", "01100", "00000", "00000", "00000", "00000"],
    "a": ["00000", "00000", "01110", "00001", "01111", "10001", "01111"],
    "f": ["00110", "01001", "01000", "11110", "01000", "01000", "01000"],
    "m": ["00000", "00000", "11010", "10101", "10101", "10101", "10001"],
    "n": ["00000", "00000", "10110", "11001", "10001", "10001", "10001"],
    "o": ["00000", "00000", "01110", "10001", "10001", "10001", "01110"],
    "r": ["00000", "00000", "10110", "11001", "10000", "10000", "10000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
}


def _draw_bitmap_text(arr, text, x0, y_top, scale_x, scale_y, gap_x, color, skew_x=0.0, bulb_dots=False, core_color=None):
    h, w, _ = arr.shape
    step = int(5 * scale_x + gap_x)
    for ci, ch in enumerate(text):
        glyph = _SCOREBOARD_FONT_5X7.get(ch, _SCOREBOARD_FONT_5X7[" "])
        gx0 = x0 + ci * step
        for r_i, row_str in enumerate(glyph):
            y_hi = int(round(y_top - r_i * scale_y))
            y_lo = int(round(y_hi - scale_y))
            slant = int(round((6 - r_i) * scale_y * skew_x))
            for c_i, bit in enumerate(row_str):
                if bit != "1":
                    continue
                x_lo = max(0, int(round(gx0 + c_i * scale_x + slant)))
                x_hi = min(w, int(round(x_lo + scale_x)))
                yl_c = max(0, y_lo)
                yh_c = min(h, y_hi)
                if x_hi <= x_lo or yh_c <= yl_c:
                    continue
                if bulb_dots:
                    arr[yl_c:yh_c, x_lo:x_hi, 0:3] = color
                    if core_color is not None and (x_hi - x_lo) >= 4 and (yh_c - yl_c) >= 4:
                        px0, px1 = x_lo + 1, x_hi - 1
                        py0, py1 = yl_c + 1, yh_c - 1
                        arr[py0:py1, px0:px1, 0:3] = core_color
                else:
                    arr[yl_c:yh_c, x_lo:x_hi, 0:3] = color


def make_scoreboard_banner_material():
    """Weathered concrete header banner reading 'TIMESPORT   Informa' in bold cobalt blue."""
    w, h = 1024, 192
    rng = np.random.default_rng(771)
    n1 = _bilinear_noise(rng, 10, 40, h, w)
    n2 = _bilinear_noise(rng, 32, 128, h, w)
    arr = np.ones((h, w, 4), dtype=np.float32)
    base = np.clip(0.75 + 0.035 * n1 + 0.020 * n2, 0.62, 0.86)
    arr[:, :, 0] = base - 0.01
    arr[:, :, 1] = base
    arr[:, :, 2] = base + 0.015
    blue = (0.04, 0.20, 0.48)
    arr[:10, :, 0:3] = blue
    arr[h - 10:, :, 0:3] = blue
    arr[:, :10, 0:3] = blue
    arr[:, w - 10:, 0:3] = blue
    _draw_bitmap_text(arr, "TIMESPORT", 56, 146, scale_x=9.5, scale_y=15.0, gap_x=10, color=blue)
    _draw_bitmap_text(arr, "Informa", 648, 146, scale_x=8.0, scale_y=14.5, gap_x=8, color=blue, skew_x=0.22)
    return _make_packed_tex_material("Mat_Scoreboard_Banner", "Scoreboard_Banner_Tex", arr, roughness=0.72, metallic=0.05)


def make_scoreboard_matrix_material():
    """Illuminated amber-gold LED/bulb matrix scoreboard reading 'BRASIL x PEL / 1o TEMPO / 1 0 / A MAIOR E MAIS FIEL'."""
    w, h = 1024, 384
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.default_rng(772)
    n1 = _bilinear_noise(rng, 18, 48, h, w)
    arr = np.ones((h, w, 4), dtype=np.float32)
    dark = np.clip(0.036 + 0.008 * n1, 0.02, 0.06)
    arr[:, :, 0] = dark
    arr[:, :, 1] = dark + 0.004
    arr[:, :, 2] = dark + 0.010
    grid_line = ((xx % 12.0) < 1.2) | ((yy % 12.0) < 1.2)
    arr[grid_line, 0:3] = (0.022, 0.025, 0.030)

    amber = (0.98, 0.56, 0.10)
    core = (1.00, 0.88, 0.52)
    _draw_bitmap_text(arr, "BRASIL", 52, 344, scale_x=10.0, scale_y=14.0, gap_x=10, color=amber, bulb_dots=True, core_color=core)
    _draw_bitmap_text(arr, "X", 492, 326, scale_x=6.0, scale_y=7.0, gap_x=6, color=amber, bulb_dots=True, core_color=core)
    _draw_bitmap_text(arr, "1º TEMPO", 436, 260, scale_x=3.5, scale_y=4.5, gap_x=4, color=amber, bulb_dots=True, core_color=core)
    _draw_bitmap_text(arr, "PEL", 756, 344, scale_x=10.0, scale_y=14.0, gap_x=12, color=amber, bulb_dots=True, core_color=core)
    _draw_bitmap_text(arr, "1", 184, 212, scale_x=10.0, scale_y=13.5, gap_x=10, color=amber, bulb_dots=True, core_color=core)
    _draw_bitmap_text(arr, "0", 812, 212, scale_x=10.0, scale_y=13.5, gap_x=10, color=amber, bulb_dots=True, core_color=core)
    _draw_bitmap_text(arr, "A MAIOR E MAIS FIEL", 132, 90, scale_x=6.0, scale_y=8.0, gap_x=10, color=amber, bulb_dots=True, core_color=core)

    return _make_packed_tex_material("Mat_Scoreboard_Matrix", "Scoreboard_Matrix_Tex", arr, roughness=0.45, metallic=0.10, emission_strength=1.35)


def make_toilet_sign_material(is_female):
    """Restroom signage plate texture with male or female pictogram on brushed grey plaque."""
    w, h = 192, 384
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / (w - 1)) * 2.0 - 1.0
    ny = (yy / (h - 1)) * 2.0 - 1.0

    plate = (0.82, 0.84, 0.86)
    border = (0.38, 0.40, 0.43)
    glyph = (0.72, 0.08, 0.10) if is_female else (0.07, 0.07, 0.08)
    arr = np.ones((h, w, 4), dtype=np.float32)
    arr[:, :, 0:3] = plate

    frame = (np.abs(nx) > 0.86) | (np.abs(ny) > 0.92)
    arr[frame, 0:3] = border

    # Top occupancy/symbol header bar + gender pictogram centered cleanly
    head = (nx ** 2 + ((ny - 0.48) * 1.45) ** 2) <= (0.20 ** 2)
    arms_top = (ny >= 0.06) & (ny <= 0.28)
    legs = (np.abs(np.abs(nx) - 0.13) <= 0.065) & (ny >= -0.68) & (ny <= -0.18)
    if is_female:
        # Trapezoidal flared skirt + tapered waist/shoulders
        skirt_half = np.where((ny >= -0.26) & (ny <= 0.28), 0.18 + (0.28 - ny) * 0.44, 0.0)
        torso = (np.abs(nx) <= skirt_half) & (ny >= -0.26) & (ny <= 0.28)
        arms = (np.abs(nx) >= 0.20) & (np.abs(nx) <= 0.38) & (ny >= -0.02) & (ny <= 0.24)
        fig = head | torso | arms | legs
    else:
        torso = (np.abs(nx) <= 0.24) & (ny >= -0.20) & (ny <= 0.28)
        arms = (np.abs(nx) >= 0.25) & (np.abs(nx) <= 0.39) & (ny >= -0.10) & arms_top
        fig = head | torso | arms | legs

    arr[fig, 0:3] = glyph
    tag = "Fem" if is_female else "Masc"
    return _make_packed_tex_material(f"Mat_ToiletSign_{tag}", f"ToiletSign_{tag}_Tex", arr, roughness=0.45, metallic=0.10)



def add_mesh_panel(name, center, width_x, height_z, mat, uv_scale=2.2, parent=None, collection=None, uv_fit=False, segs_x=1):
    """Creates a clean double-sided vertical X-Z quad (optionally segmented for flags) with metric or 0..1 UVs."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    hw, hh = width_x * 0.5, height_z * 0.5
    u_max = 1.0 if uv_fit else (width_x * uv_scale)
    v_max = 1.0 if uv_fit else (height_z * uv_scale)
    cols = max(1, int(segs_x))
    for i in range(cols):
        t0, t1 = i / float(cols), (i + 1) / float(cols)
        x0, x1 = -hw + width_x * t0, -hw + width_x * t1
        u0, u1 = u_max * t0, u_max * t1
        v0 = bm.verts.new((x0, 0.0, -hh))
        v1 = bm.verts.new((x1, 0.0, -hh))
        v2 = bm.verts.new((x1, 0.0, +hh))
        v3 = bm.verts.new((x0, 0.0, +hh))
        f = bm.faces.new((v0, v1, v2, v3))
        for loop, uv in zip(f.loops, [(u0, 0.0), (u1, 0.0), (u1, v_max), (u0, v_max)]):
            loop[uv_layer].uv = uv
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_double_flag_panel(name, center, width_x, height_z, mat, segs_x=8, parent=None, collection=None):
    """Bandeira dupla face (-Y e +Y) com UV u=0 no mastro nos dois lados e atlas frente/verso sem espelhar o escudo."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    hw, hh = width_x * 0.5, height_z * 0.5
    cols = max(1, int(segs_x))
    for i in range(cols):
        t0, t1 = i / float(cols), (i + 1) / float(cols)
        x0, x1 = -hw + width_x * t0, -hw + width_x * t1
        # Face frontal (-Y): metade superior do atlas (v = 0.502 .. 0.998)
        f0 = bm.verts.new((x0, -0.002, -hh))
        f1 = bm.verts.new((x1, -0.002, -hh))
        f2 = bm.verts.new((x1, -0.002, +hh))
        f3 = bm.verts.new((x0, -0.002, +hh))
        ff = bm.faces.new((f0, f1, f2, f3))
        for loop, uv in zip(ff.loops, [(t0, 0.502), (t1, 0.502), (t1, 0.998), (t0, 0.998)]):
            loop[uv_layer].uv = uv
        # Face traseira (+Y): metade inferior do atlas (v = 0.002 .. 0.498), u=0 mantido no mastro para onda sincronizada
        b0 = bm.verts.new((x0, +0.002, -hh))
        b1 = bm.verts.new((x1, +0.002, -hh))
        b2 = bm.verts.new((x1, +0.002, +hh))
        b3 = bm.verts.new((x0, +0.002, +hh))
        bf = bm.faces.new((b1, b0, b3, b2))
        for loop, uv in zip(bf.loops, [(t1, 0.002), (t0, 0.002), (t0, 0.498), (t1, 0.498)]):
            loop[uv_layer].uv = uv
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_plaque_box(name, center, width_x, depth_y, height_z, mat, parent=None, collection=None, uv_rect=(0.0, 1.0, 0.0, 1.0)):
    """Creates a solid 3D front-facing plaque box with full UV rect on -Y face and solid edge UVs on sides/back."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    hw, hd, hh = width_x * 0.5, depth_y * 0.5, height_z * 0.5
    u0, u1, v0, v1 = uv_rect
    # Front (-Y): 0..3, Back (+Y): 4..7
    v0_v = bm.verts.new((-hw, -hd, -hh))
    v1_v = bm.verts.new((+hw, -hd, -hh))
    v2_v = bm.verts.new((+hw, -hd, +hh))
    v3_v = bm.verts.new((-hw, -hd, +hh))
    v4_v = bm.verts.new((-hw, +hd, -hh))
    v5_v = bm.verts.new((+hw, +hd, -hh))
    v6_v = bm.verts.new((+hw, +hd, +hh))
    v7_v = bm.verts.new((-hw, +hd, +hh))
    f_front = bm.faces.new((v0_v, v1_v, v2_v, v3_v))
    for loop, uv in zip(f_front.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
        loop[uv_layer].uv = uv
    side_faces = [
        bm.faces.new((v5_v, v4_v, v7_v, v6_v)),  # back (+Y)
        bm.faces.new((v4_v, v0_v, v3_v, v7_v)),  # left (-X)
        bm.faces.new((v1_v, v5_v, v6_v, v2_v)),  # right (+X)
        bm.faces.new((v3_v, v2_v, v6_v, v7_v)),  # top (+Z)
        bm.faces.new((v4_v, v5_v, v1_v, v0_v)),  # bottom (-Z)
    ]
    edge_uv = (u0 + 0.02 * (u1 - u0), v0 + 0.02 * (v1 - v0))
    for sf in side_faces:
        for loop in sf.loops:
            loop[uv_layer].uv = edge_uv
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_double_flag_panel(name, center, width_x, height_z, mat, segs_x=8, parent=None, collection=None):
    """Bandeira dupla face (-Y e +Y) com UV u=0 no mastro nos dois lados e atlas frente/verso sem espelhar o escudo."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    hw, hh = width_x * 0.5, height_z * 0.5
    cols = max(1, int(segs_x))
    for i in range(cols):
        t0, t1 = i / float(cols), (i + 1) / float(cols)
        x0, x1 = -hw + width_x * t0, -hw + width_x * t1
        # Face frontal (-Y): metade superior do atlas (v = 0.502 .. 0.998)
        f0 = bm.verts.new((x0, -0.002, -hh))
        f1 = bm.verts.new((x1, -0.002, -hh))
        f2 = bm.verts.new((x1, -0.002, +hh))
        f3 = bm.verts.new((x0, -0.002, +hh))
        ff = bm.faces.new((f0, f1, f2, f3))
        for loop, uv in zip(ff.loops, [(t0, 0.502), (t1, 0.502), (t1, 0.998), (t0, 0.998)]):
            loop[uv_layer].uv = uv
        # Face traseira (+Y): metade inferior do atlas (v = 0.002 .. 0.498), u=0 mantido no mastro para onda sincronizada
        b0 = bm.verts.new((x0, +0.002, -hh))
        b1 = bm.verts.new((x1, +0.002, -hh))
        b2 = bm.verts.new((x1, +0.002, +hh))
        b3 = bm.verts.new((x0, +0.002, +hh))
        bf = bm.faces.new((b1, b0, b3, b2))
        for loop, uv in zip(bf.loops, [(t1, 0.002), (t0, 0.002), (t0, 0.498), (t1, 0.498)]):
            loop[uv_layer].uv = uv
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_double_plaque_box(name, center, width_x, depth_y, height_z, mat, rot_z=0.0, parent=None, collection=None, u_repeat=1.0):
    """Creates a solid 3D double-sided sign box with full 0..u_repeat UVs on both -Y and +Y faces."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    hw, hd, hh = width_x * 0.5, depth_y * 0.5, height_z * 0.5
    v0 = bm.verts.new((-hw, -hd, -hh))
    v1 = bm.verts.new((+hw, -hd, -hh))
    v2 = bm.verts.new((+hw, -hd, +hh))
    v3 = bm.verts.new((-hw, -hd, +hh))
    v4 = bm.verts.new((-hw, +hd, -hh))
    v5 = bm.verts.new((+hw, +hd, -hh))
    v6 = bm.verts.new((+hw, +hd, +hh))
    v7 = bm.verts.new((-hw, +hd, +hh))
    f_front = bm.faces.new((v0, v1, v2, v3))
    f_back = bm.faces.new((v5, v4, v7, v6))
    for face in (f_front, f_back):
        for loop, uv in zip(face.loops, [(0.0, 0.0), (u_repeat, 0.0), (u_repeat, 1.0), (0.0, 1.0)]):
            loop[uv_layer].uv = uv
    for sf in (
        bm.faces.new((v4, v0, v3, v7)),
        bm.faces.new((v1, v5, v6, v2)),
        bm.faces.new((v3, v2, v6, v7)),
        bm.faces.new((v4, v5, v1, v0)),
    ):
        for loop in sf.loops:
            loop[uv_layer].uv = (0.02, 0.02)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    if abs(rot_z) > 1e-6:
        obj.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_pavilhao_window(prefix, center, width, height, num_panes, mats, rot_z=0.0, frame_mat=None, glass_mat=None, parent=None, collection=None):
    """Builds a 3D recessed framed sliding window (4 panes default) with vertical mullions and glazed pane."""
    cx, cy, cz = center
    c_rot, s_rot = math.cos(rot_z), math.sin(rot_z)
    f_mat = frame_mat if frame_mat is not None else mats["aluminum"]
    g_mat = glass_mat if glass_mat is not None else mats["pav_win_glass"]

    def place_off(dx, dy, dz):
        return (cx + dx * c_rot - dy * s_rot, cy + dx * s_rot + dy * c_rot, cz + dz)

    frame_t = min(0.065, height * 0.10)
    mullion_w = min(0.042, height * 0.07)
    frame_d = 0.095
    inner_w = max(0.20, width - frame_t * 2.0)
    inner_h = max(0.14, height - frame_t * 2.0)

    # Glass slab safely in front of wall face (-0.055) and behind 3D frame (-0.075)
    glass_loc = place_off(0.0, -0.050, 0.0)
    glass = add_plaque_box(f"{prefix}_Glass", glass_loc, inner_w + 0.02, 0.028, inner_h + 0.02, g_mat, parent=parent, collection=collection)
    if abs(rot_z) > 1e-4:
        glass.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")

    # 3D perimeter frame (sill, head, left/right stiles)
    add_box(f"{prefix}_FrameT", place_off(0.0, -0.055, height * 0.5 - frame_t * 0.5), (width, frame_d, frame_t), f_mat, rot_z=rot_z, parent=parent, collection=collection)
    add_box(f"{prefix}_FrameB", place_off(0.0, -0.062, -height * 0.5 + frame_t * 0.5), (width + 0.04, frame_d + 0.025, frame_t), f_mat, rot_z=rot_z, parent=parent, collection=collection)
    add_box(f"{prefix}_FrameL", place_off(-width * 0.5 + frame_t * 0.5, -0.055, 0.0), (frame_t, frame_d, inner_h), f_mat, rot_z=rot_z, parent=parent, collection=collection)
    add_box(f"{prefix}_FrameR", place_off(+width * 0.5 - frame_t * 0.5, -0.055, 0.0), (frame_t, frame_d, inner_h), f_mat, rot_z=rot_z, parent=parent, collection=collection)

    # Vertical sliding sash mullions dividing the window into num_panes panes (4 panes in real Pavilhão Social)
    n_p = max(2, int(num_panes))
    for mi in range(1, n_p):
        mx = -inner_w * 0.5 + (mi / float(n_p)) * inner_w
        add_box(f"{prefix}_Mullion_{mi}", place_off(mx, -0.060, 0.0), (mullion_w, 0.075, inner_h), f_mat, rot_z=rot_z, parent=parent, collection=collection)


def add_pavilhao_ac(prefix, center, mats, rot_z=0.0, is_window_ac=False, parent=None, collection=None):
    """Builds a compact exterior split condenser (with circular fan grille & brackets) or recessed window AC unit."""
    cx, cy, cz = center
    c_rot, s_rot = math.cos(rot_z), math.sin(rot_z)

    def place_off(dx, dy, dz):
        return (cx + dx * c_rot - dy * s_rot, cy + dx * s_rot + dy * c_rot, cz + dz)

    if is_window_ac:
        add_box(f"{prefix}_Body", place_off(0.0, -0.18, 0.0), (0.68, 0.34, 0.44), mats["building_cream"], rot_z=rot_z, parent=parent, collection=collection, bevel=0.015)
        add_box(f"{prefix}_Grille", place_off(0.0, -0.355, 0.0), (0.58, 0.03, 0.34), mats["concrete_dark"], rot_z=rot_z, parent=parent, collection=collection)
    else:
        add_box(f"{prefix}_Body", place_off(0.0, -0.22, 0.0), (0.76, 0.34, 0.50), mats["building_cream"], rot_z=rot_z, parent=parent, collection=collection, bevel=0.015)
        # Circular fan grille offset to the left side matching real split condensers in photo 1
        add_cylinder(
            f"{prefix}_Fan",
            place_off(-0.14, -0.395, 0.0),
            0.185,
            0.03,
            mats["steel_dark"],
            segments=12,
            rot=(math.pi / 2.0, 0.0, rot_z),
            parent=parent,
            collection=collection,
            smooth=False,
        )
        for sx in (-0.26, +0.26):
            add_box(f"{prefix}_BracketH_{sx:.2f}", place_off(sx, -0.20, -0.28), (0.045, 0.38, 0.05), mats["steel_dark"], rot_z=rot_z, parent=parent, collection=collection)
            add_box(f"{prefix}_BracketV_{sx:.2f}", place_off(sx, -0.02, -0.36), (0.045, 0.05, 0.18), mats["steel_dark"], rot_z=rot_z, parent=parent, collection=collection)
        # Conduit tube rising cleanly up to the window sill
        add_box(f"{prefix}_Pipe", place_off(0.32, -0.04, 0.42), (0.04, 0.04, 0.44), mats["white"], rot_z=rot_z, parent=parent, collection=collection)


# ---------------------------------------------------------------------------
# Helpers: Geometry Builders (with clean Box UV projection for textured walls!)
# ---------------------------------------------------------------------------

def _apply_box_uv(bm, scale=0.25):
    uv_layer = bm.loops.layers.uv.verify()
    for f in bm.faces:
        n = f.normal
        ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
        for loop in f.loops:
            co = loop.vert.co
            if az >= ax and az >= ay:
                loop[uv_layer].uv = (co.x * scale, co.y * scale)
            elif ax >= ay:
                loop[uv_layer].uv = (co.y * scale, co.z * scale)
            else:
                loop[uv_layer].uv = (co.x * scale, co.z * scale)


def add_box(name, center, size, mat, rot_z=0.0, rot_x=0.0, rot_y=0.0, parent=None, collection=None, uv_scale=0.0, bevel=0.0, bevel_segments=1):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0.0:
        max_b = min(size[0], size[1], size[2]) * 0.28
        b_off = min(bevel, max_b)
        if b_off > 0.002:
            bmesh.ops.bevel(bm, geom=list(bm.edges), offset=b_off, segments=bevel_segments, affect="EDGES")
    if uv_scale > 0.0:
        _apply_box_uv(bm, scale=uv_scale)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.rotation_euler = Euler((rot_x, rot_y, rot_z), "XYZ")
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_cylinder(name, center, radius, depth, mat, segments=12, rot=(0.0, 0.0, 0.0), parent=None, collection=None, radius2=None, smooth=True):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    r2 = radius if radius2 is None else radius2
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments,
        radius1=radius, radius2=r2, depth=depth,
    )
    if smooth:
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        for f in bm.faces:
            if len(f.verts) == 4:
                f.smooth = True
        sharp_e = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(42.0)]
        if sharp_e:
            bmesh.ops.split_edges(bm, edges=sharp_e)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.rotation_euler = Euler(rot, "XYZ")
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_icosphere(name, center, radius, mat, subdivisions=1, scale=(1.0, 1.0, 1.0), parent=None, collection=None, smooth=True):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
    if scale != (1.0, 1.0, 1.0):
        bmesh.ops.scale(bm, vec=Vector(scale), verts=bm.verts)
    if smooth:
        for f in bm.faces:
            f.smooth = True
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_double_flag_panel(name, center, width_x, height_z, mat, segs_x=8, parent=None, collection=None):
    """Bandeira dupla face (-Y e +Y) com UV u=0 no mastro nos dois lados e atlas frente/verso sem espelhar o escudo."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    hw, hh = width_x * 0.5, height_z * 0.5
    cols = max(1, int(segs_x))
    for i in range(cols):
        t0, t1 = i / float(cols), (i + 1) / float(cols)
        x0, x1 = -hw + width_x * t0, -hw + width_x * t1
        # Face frontal (-Y): metade superior do atlas (v = 0.502 .. 0.998)
        f0 = bm.verts.new((x0, -0.002, -hh))
        f1 = bm.verts.new((x1, -0.002, -hh))
        f2 = bm.verts.new((x1, -0.002, +hh))
        f3 = bm.verts.new((x0, -0.002, +hh))
        ff = bm.faces.new((f0, f1, f2, f3))
        for loop, uv in zip(ff.loops, [(t0, 0.502), (t1, 0.502), (t1, 0.998), (t0, 0.998)]):
            loop[uv_layer].uv = uv
        # Face traseira (+Y): metade inferior do atlas (v = 0.002 .. 0.498), u=0 mantido no mastro para onda sincronizada
        b0 = bm.verts.new((x0, +0.002, -hh))
        b1 = bm.verts.new((x1, +0.002, -hh))
        b2 = bm.verts.new((x1, +0.002, +hh))
        b3 = bm.verts.new((x0, +0.002, +hh))
        bf = bm.faces.new((b1, b0, b3, b2))
        for loop, uv in zip(bf.loops, [(t1, 0.002), (t0, 0.002), (t0, 0.498), (t1, 0.498)]):
            loop[uv_layer].uv = uv
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


_FONT_CACHE = {}

def add_3d_text(
    name, body, location, rotation, size, mat, extrude=0.06, align_x="CENTER",
    parent=None, collection=None, space_character=1.0, space_word=1.0, offset=0.0,
    target_width=None, target_height=None, font_path=None, outline_mat=None, outline_offset=0.032,
):
    font_obj = None
    if font_path and os.path.exists(font_path):
        font_obj = _FONT_CACHE.get(font_path)
        if font_obj is None:
            font_obj = bpy.data.fonts.load(font_path)
            _FONT_CACHE[font_path] = font_obj

    def _build_text_mesh(t_name, t_mat, t_extrude, t_offset, t_loc):
        curve = bpy.data.curves.new(name=f"{t_name}_curve", type="FONT")
        curve.body = body
        curve.size = size
        curve.extrude = t_extrude
        curve.offset = t_offset
        curve.space_character = space_character
        curve.space_word = space_word
        curve.resolution_u = 4
        curve.align_x = align_x
        curve.align_y = "CENTER"
        if font_obj is not None:
            curve.font = font_obj
        obj = bpy.data.objects.new(t_name, curve)
        (collection or bpy.context.scene.collection).objects.link(obj)
        obj.location = Vector(t_loc)
        obj.rotation_euler = Euler(rotation, "XYZ")
        obj.data.materials.append(t_mat)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.ops.object.convert(target="MESH")
        return bpy.context.active_object

    mesh_obj = _build_text_mesh(name, mat, extrude, offset, location)
    scale_params = None
    if (target_width is not None or target_height is not None) and len(mesh_obj.data.vertices) > 0:
        xs = [v.co.x for v in mesh_obj.data.vertices]
        ys = [v.co.y for v in mesh_obj.data.vertices]
        cx = (min(xs) + max(xs)) * 0.5
        cy = (min(ys) + max(ys)) * 0.5
        cur_w = max(1e-4, max(xs) - min(xs))
        cur_h = max(1e-4, max(ys) - min(ys))
        sx = (target_width / cur_w) if target_width is not None else 1.0
        sy = (target_height / cur_h) if target_height is not None else 1.0
        scale_params = (cx, cy, sx, sy)
        for v in mesh_obj.data.vertices:
            v.co.x = (v.co.x - cx) * sx
            v.co.y = (v.co.y - cy) * sy
        mesh_obj.data.update()
    if parent is not None:
        mesh_obj.parent = parent

    if outline_mat is not None and outline_offset > 0.0:
        # Place outline mesh slightly behind the white face along its local +Y (towards wall behind facing -Y)
        rot_m = Euler(rotation, "XYZ").to_matrix()
        back_vec = rot_m @ Vector((0.0, 0.0, -0.018))
        out_loc = (location[0] + back_vec.x, location[1] + back_vec.y, location[2] + back_vec.z)
        out_obj = _build_text_mesh(f"{name}_Outline", outline_mat, max(0.015, extrude * 0.85), offset + outline_offset, out_loc)
        if scale_params is not None and len(out_obj.data.vertices) > 0:
            cx, cy, sx, sy = scale_params
            for v in out_obj.data.vertices:
                v.co.x = (v.co.x - cx) * sx
                v.co.y = (v.co.y - cy) * sy
            out_obj.data.update()
        if parent is not None:
            out_obj.parent = parent

    return mesh_obj


def add_quad_prism(name, p0, p1, p2, p3, z_bot, z_top, mat, parent=None, collection=None, uv_scale=0.0):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    b0 = bm.verts.new((p0[0], p0[1], z_bot))
    b1 = bm.verts.new((p1[0], p1[1], z_bot))
    b2 = bm.verts.new((p2[0], p2[1], z_bot))
    b3 = bm.verts.new((p3[0], p3[1], z_bot))
    t0 = bm.verts.new((p0[0], p0[1], z_top))
    t1 = bm.verts.new((p1[0], p1[1], z_top))
    t2 = bm.verts.new((p2[0], p2[1], z_top))
    t3 = bm.verts.new((p3[0], p3[1], z_top))
    bm.faces.new((b3, b2, b1, b0))
    bm.faces.new((t0, t1, t2, t3))
    bm.faces.new((b0, b1, t1, t0))
    bm.faces.new((b1, b2, t2, t1))
    bm.faces.new((b2, b3, t3, t2))
    bm.faces.new((b3, b0, t0, t3))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if uv_scale > 0.0:
        _apply_box_uv(bm, scale=uv_scale)
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_sloped_wall_prism(name, x0, x1, y0, y1, zb0, zb1, zt0, zt1, mat, parent=None, collection=None):
    """Single-piece sloped wall prism along Y with smooth top/bottom ramps (avoids stepped layers and z-fighting)."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    b0 = bm.verts.new((x0, y0, zb0))
    b1 = bm.verts.new((x1, y0, zb0))
    b2 = bm.verts.new((x1, y1, zb1))
    b3 = bm.verts.new((x0, y1, zb1))
    t0 = bm.verts.new((x0, y0, zt0))
    t1 = bm.verts.new((x1, y0, zt0))
    t2 = bm.verts.new((x1, y1, zt1))
    t3 = bm.verts.new((x0, y1, zt1))
    bm.faces.new((b3, b2, b1, b0))
    bm.faces.new((t0, t1, t2, t3))
    bm.faces.new((b0, b1, t1, t0))
    bm.faces.new((b1, b2, t2, t1))
    bm.faces.new((b2, b3, t3, t2))
    bm.faces.new((b3, b0, t0, t3))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_sloped_quad_prism(name, f0, f1, b1, b0, zb0, zb1, zt0, zt1, mat, parent=None, collection=None):
    """Single-piece sloped radial/angled wall prism from front edge f0-f1 (zb0..zt0) to back edge b0-b1 (zb1..zt1)."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    vb = [
        bm.verts.new((f0[0], f0[1], zb0)),
        bm.verts.new((f1[0], f1[1], zb0)),
        bm.verts.new((b1[0], b1[1], zb1)),
        bm.verts.new((b0[0], b0[1], zb1)),
    ]
    vt = [
        bm.verts.new((f0[0], f0[1], zt0)),
        bm.verts.new((f1[0], f1[1], zt0)),
        bm.verts.new((b1[0], b1[1], zt1)),
        bm.verts.new((b0[0], b0[1], zt1)),
    ]
    bm.faces.new((vb[3], vb[2], vb[1], vb[0]))
    bm.faces.new(vt)
    for k in range(4):
        nk = (k + 1) % 4
        bm.faces.new((vb[k], vb[nk], vt[nk], vt[k]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_x_sloped_corner_wall(name, x0, x_mid, x1, y0, y1, zb0, zb1, zt0, zt1, mat, parent=None, collection=None):
    """Smooth X-sloped corner parapet wall ramping from (x0, zt0) to (x_mid, zt1) and continuing flat to x1."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    prof = ((x0, zb0), (x_mid, zb1), (x1, zb1), (x1, zt1), (x_mid, zt1), (x0, zt0))
    v_front = [bm.verts.new((px, y0, pz)) for px, pz in prof]
    v_back = [bm.verts.new((px, y1, pz)) for px, pz in prof]
    bm.faces.new(v_front)
    bm.faces.new(list(reversed(v_back)))
    n = len(prof)
    for idx_e in range(n):
        nxt_e = (idx_e + 1) % n
        bm.faces.new((v_front[idx_e], v_front[nxt_e], v_back[nxt_e], v_back[idx_e]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _apply_box_uv(bm, scale=0.35)
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_polygon_prism(name, pts_2d, z_bot, z_top, mat, parent=None, collection=None):
    if len(pts_2d) < 3:
        return None
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    bot_v = [bm.verts.new((p[0], p[1], z_bot)) for p in pts_2d]
    top_v = [bm.verts.new((p[0], p[1], z_top)) for p in pts_2d]
    try:
        bm.faces.new(list(reversed(bot_v)))
        bm.faces.new(top_v)
    except ValueError:
        pass
    n = len(pts_2d)
    for i in range(n):
        j = (i + 1) % n
        try:
            bm.faces.new((bot_v[i], bot_v[j], top_v[j], top_v[i]))
        except ValueError:
            pass
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_x_sloped_corner_wall(name, x0, x_mid, x1, y0, y1, zb0, zb1, zt0, zt1, mat, parent=None, collection=None):
    """Smooth X-sloped corner parapet wall ramping from (x0, zt0) to (x_mid, zt1) and continuing flat to x1."""
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    prof = ((x0, zb0), (x_mid, zb1), (x1, zb1), (x1, zt1), (x_mid, zt1), (x0, zt0))
    v_front = [bm.verts.new((px, y0, pz)) for px, pz in prof]
    v_back = [bm.verts.new((px, y1, pz)) for px, pz in prof]
    bm.faces.new(v_front)
    bm.faces.new(list(reversed(v_back)))
    n = len(prof)
    for idx_e in range(n):
        nxt_e = (idx_e + 1) % n
        bm.faces.new((v_front[idx_e], v_front[nxt_e], v_back[nxt_e], v_back[idx_e]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    _apply_box_uv(bm, scale=0.35)
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def build_iron_emergency_stair(prefix, ey, dir_y, x_wall, pitch_dir, land_z, mats, parent_root, collection):
    """
    Authentic open dark-iron pitch-access emergency stair (matching close-up photo of Bento Freitas!):
    - Slim dark-iron landing deck supported by slender vertical iron posts
    - Open iron picket balustrades (guarda-corpo vazado com barras verticais de ferro) on landing AND stairs
    - Open dark-iron treads resting on twin sloped side stringers (vigas laterais inclinadas)
    """
    mat_iron = mats["steel_dark"]
    land_d = 1.45
    land_w = 2.25
    land_x = x_wall + pitch_dir * 0.85  # +55.65 (Sul) ou -55.65 (Norte)
    outer_x = land_x + pitch_dir * (land_d * 0.46)
    inner_x = land_x - pitch_dir * (land_d * 0.46)

    # Plataforma metálica fina + 2 pilares esguios de ferro nas pontas externas
    add_box(f"{prefix}_LandDeck", (land_x, ey, land_z - 0.06), (land_d, land_w, 0.12), mat_iron, parent=parent_root, collection=collection)
    for py_off in (-land_w * 0.46, land_w * 0.46):
        add_box(f"{prefix}_Post_{py_off:+.1f}", (outer_x, ey + py_off, land_z * 0.5), (0.09, 0.09, land_z), mat_iron, parent=parent_root, collection=collection)

    # Helper para grade vazada horizontal no patamar (corrimão superior + barra inferior + balaústres verticais de ferro!)
    def add_open_picket_rail(tag, p0, p1, z_base, rail_h=1.04, spacing=0.26):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        mx, my = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5
        add_box(f"{tag}_Top", (mx, my, z_base + rail_h), (length + 0.04, 0.055, 0.055), mat_iron, rot_z=yaw, parent=parent_root, collection=collection)
        add_box(f"{tag}_Bot", (mx, my, z_base + 0.14), (length, 0.04, 0.04), mat_iron, rot_z=yaw, parent=parent_root, collection=collection)
        n_bars = max(2, int(round(length / spacing)))
        for bi in range(n_bars + 1):
            t = bi / float(n_bars)
            bx = p0[0] + dx * t
            by = p0[1] + dy * t
            is_end = (bi == 0 or bi == n_bars)
            thick = 0.055 if is_end else 0.028
            bh = rail_h if is_end else (rail_h - 0.14)
            bz = (z_base + rail_h * 0.5) if is_end else (z_base + 0.14 + bh * 0.5)
            add_box(f"{tag}_Picket_{bi:02d}", (bx, by, bz), (thick, thick, bh), mat_iron, parent=parent_root, collection=collection)

    # Proteção vazada frontal (voltada ao campo) e lateral fechada do patamar
    y_closed = ey - dir_y * (land_w * 0.48)
    y_open = ey + dir_y * (land_w * 0.48)
    add_open_picket_rail(f"{prefix}_FrontRail", (outer_x, y_closed), (outer_x, y_open), land_z)
    add_open_picket_rail(f"{prefix}_SideRail", (inner_x, y_closed), (outer_x, y_closed), land_z)

    # Escada vazada de ferro: 2 longarinas inclinadas + 10 degraus finos vazados + 2 guarda-corpos vazados com balaústres!
    n_esteps = 10
    run_len = 4.30
    stair_x = land_x + pitch_dir * 0.12
    stair_w = 1.22
    y_start = ey + dir_y * (land_w * 0.5)
    y_end = y_start + dir_y * run_len

    # Longarinas metálicas laterais inclinadas (sob os degraus)
    str_len = math.hypot(run_len, land_z)
    str_pitch = -math.atan2(land_z, run_len) * dir_y  # inclinação no plano Y-Z (rot_x: +Y desce quando dir_y=+1!)
    for sx_off in (-stair_w * 0.46, stair_w * 0.46):
        add_box(
            f"{prefix}_Stringer_{sx_off:+.2f}",
            (stair_x + sx_off, (y_start + y_end) * 0.5, land_z * 0.5 - 0.06),
            (0.055, str_len + 0.12, 0.16),
            mat_iron,
            rot_x=str_pitch,
            parent=parent_root,
            collection=collection,
        )

    # 10 degraus vazados finos de ferro
    for si in range(n_esteps):
        t1 = (si + 1) / float(n_esteps)
        tm = (si + 0.5) / float(n_esteps)
        sy = y_start + dir_y * (tm * run_len)
        sz_top = land_z * (1.0 - t1) + 0.06
        add_box(f"{prefix}_Step_{si:02d}", (stair_x, sy, sz_top - 0.035), (stair_w, run_len / n_esteps * 0.78, 0.07), mat_iron, parent=parent_root, collection=collection)

    # Guarda-corpos inclinados VAZADOS de ferro nos 2 lados da escada (corrimão + barra inferior + balaústres verticais!)
    rail_h = 1.04
    n_pickets = 15
    for sx_off in (-stair_w * 0.48, stair_w * 0.48):
        rx = stair_x + sx_off
        # Corrimão superior + barra paralela inferior acompanhando a rampa
        add_box(f"{prefix}_StairTop_{sx_off:+.2f}", (rx, (y_start + y_end) * 0.5, land_z * 0.5 + rail_h), (0.055, str_len + 0.08, 0.055), mat_iron, rot_x=str_pitch, parent=parent_root, collection=collection)
        add_box(f"{prefix}_StairBot_{sx_off:+.2f}", (rx, (y_start + y_end) * 0.5, land_z * 0.5 + 0.18), (0.04, str_len + 0.04, 0.04), mat_iron, rot_x=str_pitch, parent=parent_root, collection=collection)
        for pi in range(n_pickets + 1):
            t = pi / float(n_pickets)
            py = y_start + dir_y * (t * run_len)
            pz_base = land_z * (1.0 - t) + 0.04
            is_end = (pi == 0 or pi == n_pickets)
            thick = 0.055 if is_end else 0.028
            bh = rail_h if is_end else (rail_h - 0.16)
            bz = (pz_base + rail_h * 0.5) if is_end else (pz_base + 0.16 + bh * 0.5)
            add_box(f"{prefix}_StairPicket_{sx_off:+.2f}_{pi:02d}", (rx, py, bz), (thick, thick, bh), mat_iron, parent=parent_root, collection=collection)


def build_iron_emergency_stair_east(prefix, ex, dir_x, y_wall, land_z, mats, parent_root, collection):
    """
    Authentic open dark-iron pitch-access emergency stair along Arquibancada Leste ('Geral'):
    Exact same standard as South & North stairs, oriented along X with pitch in -Y direction!
    """
    mat_iron = mats["steel_dark"]
    land_d = 1.45
    land_w = 2.25
    land_y = y_wall - 0.85  # 38.15 (projetado para o gramado a partir de y_wall = 39.0)
    outer_y = land_y - land_d * 0.46
    inner_y = land_y + land_d * 0.46

    # Plataforma metálica fina + 2 pilares esguios de ferro nas pontas externas
    add_box(f"{prefix}_LandDeck", (ex, land_y, land_z - 0.06), (land_w, land_d, 0.12), mat_iron, parent=parent_root, collection=collection)
    for px_off in (-land_w * 0.46, land_w * 0.46):
        add_box(f"{prefix}_Post_{px_off:+.1f}", (ex + px_off, outer_y, land_z * 0.5), (0.09, 0.09, land_z), mat_iron, parent=parent_root, collection=collection)

    def add_open_picket_rail(tag, p0, p1, z_base, rail_h=1.04, spacing=0.26):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx)
        mx, my = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5
        add_box(f"{tag}_Top", (mx, my, z_base + rail_h), (length + 0.04, 0.055, 0.055), mat_iron, rot_z=yaw, parent=parent_root, collection=collection)
        add_box(f"{tag}_Bot", (mx, my, z_base + 0.14), (length, 0.04, 0.04), mat_iron, rot_z=yaw, parent=parent_root, collection=collection)
        n_bars = max(2, int(round(length / spacing)))
        for bi in range(n_bars + 1):
            t = bi / float(n_bars)
            bx = p0[0] + dx * t
            by = p0[1] + dy * t
            is_end = (bi == 0 or bi == n_bars)
            thick = 0.055 if is_end else 0.028
            bh = rail_h if is_end else (rail_h - 0.14)
            bz = (z_base + rail_h * 0.5) if is_end else (z_base + 0.14 + bh * 0.5)
            add_box(f"{tag}_Picket_{bi:02d}", (bx, by, bz), (thick, thick, bh), mat_iron, parent=parent_root, collection=collection)

    x_closed = ex - dir_x * (land_w * 0.48)
    x_open = ex + dir_x * (land_w * 0.48)
    add_open_picket_rail(f"{prefix}_FrontRail", (x_closed, outer_y), (x_open, outer_y), land_z)
    add_open_picket_rail(f"{prefix}_SideRail", (x_closed, inner_y), (x_closed, outer_y), land_z)

    n_esteps = 10
    run_len = 4.30
    stair_y = land_y - 0.12
    stair_w = 1.22
    x_start = ex + dir_x * (land_w * 0.5)
    x_end = x_start + dir_x * run_len

    # Longarinas metálicas laterais inclinadas (rot_y: +X desce quando dir_x = +1!)
    str_len = math.hypot(run_len, land_z)
    str_pitch = math.atan2(land_z, run_len) * dir_x
    for sy_off in (-stair_w * 0.46, stair_w * 0.46):
        add_box(
            f"{prefix}_Stringer_{sy_off:+.2f}",
            ((x_start + x_end) * 0.5, stair_y + sy_off, land_z * 0.5 - 0.06),
            (str_len + 0.12, 0.055, 0.16),
            mat_iron,
            rot_y=str_pitch,
            parent=parent_root,
            collection=collection,
        )

    # 10 degraus vazados finos de ferro
    for si in range(n_esteps):
        t1 = (si + 1) / float(n_esteps)
        tm = (si + 0.5) / float(n_esteps)
        sx = x_start + dir_x * (tm * run_len)
        sz_top = land_z * (1.0 - t1) + 0.06
        add_box(f"{prefix}_Step_{si:02d}", (sx, stair_y, sz_top - 0.035), (run_len / n_esteps * 0.78, stair_w, 0.07), mat_iron, parent=parent_root, collection=collection)

    # Guarda-corpos inclinados vazados de ferro nos 2 lados da escada
    rail_h = 1.04
    n_pickets = 15
    for sy_off in (-stair_w * 0.48, stair_w * 0.48):
        ry = stair_y + sy_off
        add_box(f"{prefix}_StairTop_{sy_off:+.2f}", ((x_start + x_end) * 0.5, ry, land_z * 0.5 + rail_h), (str_len + 0.08, 0.055, 0.055), mat_iron, rot_y=str_pitch, parent=parent_root, collection=collection)
        add_box(f"{prefix}_StairBot_{sy_off:+.2f}", ((x_start + x_end) * 0.5, ry, land_z * 0.5 + 0.18), (str_len + 0.04, 0.04, 0.04), mat_iron, rot_y=str_pitch, parent=parent_root, collection=collection)
        for pi in range(n_pickets + 1):
            t = pi / float(n_pickets)
            px = x_start + dir_x * (t * run_len)
            pz_base = land_z * (1.0 - t) + 0.04
            is_end = (pi == 0 or pi == n_pickets)
            thick = 0.055 if is_end else 0.028
            bh = rail_h if is_end else (rail_h - 0.16)
            bz = (pz_base + rail_h * 0.5) if is_end else (pz_base + 0.16 + bh * 0.5)
            add_box(f"{prefix}_StairPicket_{sy_off:+.2f}_{pi:02d}", (px, ry, bz), (thick, thick, bh), mat_iron, parent=parent_root, collection=collection)


def add_sloped_railing(name, p_start, p_end, mat_rail, height=1.1, post_spacing=2.0, parent=None, collection=None, include_mid=True, bar_thick=0.07, post_thick=0.06):
    v0 = Vector(p_start)
    v1 = Vector(p_end)
    delta = v1 - v0
    horiz_len = math.hypot(delta.x, delta.y)
    total_len = delta.length
    if total_len < 0.1:
        return
    yaw = math.atan2(delta.y, delta.x)
    pitch = -math.atan2(delta.z, horiz_len)
    mid = (v0 + v1) * 0.5
    rails = (("Top", height, bar_thick), ("Mid", height * 0.52, bar_thick * 0.72)) if include_mid else (("Top", height, bar_thick),)
    for tag, z_off, thick in rails:
        add_box(f"{name}_{tag}", (mid.x, mid.y, mid.z + z_off), (total_len + thick * 0.5, thick, thick), mat_rail, rot_y=pitch, rot_z=yaw, parent=parent, collection=collection)
    num_posts = max(2, int(math.ceil(total_len / post_spacing)) + 1)
    for k in range(num_posts):
        pt = v0.lerp(v1, k / (num_posts - 1))
        add_box(f"{name}_Post_{k}", (pt.x, pt.y, pt.z + height * 0.5), (post_thick, post_thick, height + bar_thick * 0.4), mat_rail, parent=parent, collection=collection)


# ---------------------------------------------------------------------------
# Stadium Architecture Builders
# ---------------------------------------------------------------------------

def add_open_iron_grille(name, p_start, p_end, z_base, height, mat_grille, bar_spacing=0.18, parent=None, collection=None):
    """Vazado vertical-bar iron security grille parapet (grade vazada com barras verticais) matching Bento Freitas North Stand & NW Curve."""
    x0, y0 = p_start[0], p_start[1]
    x1, y1 = p_end[0], p_end[1]
    dx, dy = x1 - x0, y1 - y0
    seg_len = math.hypot(dx, dy)
    if seg_len < 0.15:
        return
    yaw = math.atan2(dy, dx)
    mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    for tag, z_off, sz in (("TopRail", height - 0.03, 0.055), ("MidRail", height * 0.50, 0.042), ("BotRail", 0.05, 0.045)):
        add_box(f"{name}_{tag}", (mx, my, z_base + z_off), (seg_len, sz, sz), mat_grille, rot_z=yaw, parent=parent, collection=collection)
    n_bars = max(2, int(round(seg_len / bar_spacing)) + 1)
    for k in range(n_bars):
        t = k / (n_bars - 1)
        bx, by = x0 + dx * t, y0 + dy * t
        add_box(f"{name}_Bar_{k:03d}", (bx, by, z_base + height * 0.5), (0.028, 0.028, height), mat_grille, rot_z=yaw, parent=parent, collection=collection)


def add_curved_lower_wall_with_window(
    prefix, pt_fn, a0, a1, base_z, mat_wall, mat_frame, mat_glass,
    has_window=True, win_w=1.02, win_z0=1.60, win_z1=2.10, parent=None, collection=None,
):
    """Builds a curved lower black perimeter wall segment with a real see-through cutout window + 4-sided frame + clear glass."""
    p0_in, p1_in = pt_fn(a0, -0.5), pt_fn(a1, -0.5)
    p0_out, p1_out = pt_fn(a0, 0.05), pt_fn(a1, 0.05)
    chord_len = math.hypot(p1_in[0] - p0_in[0], p1_in[1] - p0_in[1])
    if (not has_window) or (chord_len < win_w + 0.45):
        add_quad_prism(prefix, p0_in, p1_in, p1_out, p0_out, 0.0, base_z, mat_wall, parent=parent, collection=collection)
        return

    def lerp_pt(pa, pb, u):
        return (pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u)

    half_u = (win_w * 0.5) / chord_len
    uL, uR = 0.5 - half_u, 0.5 + half_u
    # Muro preto sólido à esquerda e à direita da janela, mais peitoril (0..win_z0) e verga (win_z1..base_z)
    add_quad_prism(f"{prefix}_WallL", p0_in, lerp_pt(p0_in, p1_in, uL), lerp_pt(p0_out, p1_out, uL), p0_out, 0.0, base_z, mat_wall, parent=parent, collection=collection)
    add_quad_prism(f"{prefix}_WallR", lerp_pt(p0_in, p1_in, uR), p1_in, p1_out, lerp_pt(p0_out, p1_out, uR), 0.0, base_z, mat_wall, parent=parent, collection=collection)
    add_quad_prism(f"{prefix}_WallBot", lerp_pt(p0_in, p1_in, uL), lerp_pt(p0_in, p1_in, uR), lerp_pt(p0_out, p1_out, uR), lerp_pt(p0_out, p1_out, uL), 0.0, win_z0, mat_wall, parent=parent, collection=collection)
    add_quad_prism(f"{prefix}_WallTop", lerp_pt(p0_in, p1_in, uL), lerp_pt(p0_in, p1_in, uR), lerp_pt(p0_out, p1_out, uR), lerp_pt(p0_out, p1_out, uL), win_z1, base_z, mat_wall, parent=parent, collection=collection)

    # Moldura de concreto nos 4 lados atravessando toda a espessura do muro + vidro translúcido ao centro
    p0_fi, p1_fi = pt_fn(a0, -0.53), pt_fn(a1, -0.53)
    p0_fo, p1_fo = pt_fn(a0, 0.08), pt_fn(a1, 0.08)
    ft_u = 0.055 / chord_len
    add_quad_prism(f"{prefix}_WinSill", lerp_pt(p0_fi, p1_fi, uL), lerp_pt(p0_fi, p1_fi, uR), lerp_pt(p0_fo, p1_fo, uR), lerp_pt(p0_fo, p1_fo, uL), win_z0, win_z0 + 0.055, mat_frame, parent=parent, collection=collection)
    add_quad_prism(f"{prefix}_WinHead", lerp_pt(p0_fi, p1_fi, uL), lerp_pt(p0_fi, p1_fi, uR), lerp_pt(p0_fo, p1_fo, uR), lerp_pt(p0_fo, p1_fo, uL), win_z1 - 0.055, win_z1, mat_frame, parent=parent, collection=collection)
    add_quad_prism(f"{prefix}_WinJambL", lerp_pt(p0_fi, p1_fi, uL), lerp_pt(p0_fi, p1_fi, uL + ft_u), lerp_pt(p0_fo, p1_fo, uL + ft_u), lerp_pt(p0_fo, p1_fo, uL), win_z0 + 0.05, win_z1 - 0.05, mat_frame, parent=parent, collection=collection)
    add_quad_prism(f"{prefix}_WinJambR", lerp_pt(p0_fi, p1_fi, uR - ft_u), lerp_pt(p0_fi, p1_fi, uR), lerp_pt(p0_fo, p1_fo, uR), lerp_pt(p0_fo, p1_fo, uR - ft_u), win_z0 + 0.05, win_z1 - 0.05, mat_frame, parent=parent, collection=collection)
    p0_gi, p1_gi = pt_fn(a0, -0.24), pt_fn(a1, -0.24)
    p0_go, p1_go = pt_fn(a0, -0.21), pt_fn(a1, -0.21)
    add_quad_prism(f"{prefix}_WinGlass", lerp_pt(p0_gi, p1_gi, uL + ft_u), lerp_pt(p0_gi, p1_gi, uR - ft_u), lerp_pt(p0_go, p1_go, uR - ft_u), lerp_pt(p0_go, p1_go, uL + ft_u), win_z0 + 0.05, win_z1 - 0.05, mat_glass, parent=parent, collection=collection)


def build_stepped_stand(
    name, length, num_steps, step_depth, step_height, base_z,
    mat_concrete, mat_wall, mat_rail, mat_parapet, origin, rot_z=0.0,
    vomitory_positions=None, mat_yellow=None, mat_red=None, mat_dark=None,
    mat_back_ext=None, paint_red_tiers=False, open_back_frame=False, open_back_parapet_z=None,
    parapet_height=2.1, side_wall_left=True, side_wall_right=True,
    lower_door_positions=None, lower_door_w=1.48, lower_door_h=2.08,
    lower_win_positions=None, lower_win_w=1.05, lower_win_z0=1.60, lower_win_z1=2.10,
    mat_win_glass=None,
    parapet_grille_max_lx=None,
    inner_pillar_z0_span=None,
    parent_root=None, collection=None,
):
    parent = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(parent)
    parent.location = Vector(origin)
    parent.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")
    if parent_root is not None:
        parent.parent = parent_root

    def link_child(obj):
        obj.parent = parent
        return obj

    total_depth = num_steps * step_depth
    top_z = base_z + num_steps * step_height

    # 1. Lower black perimeter wall (with real walk-through doorway cutouts AND real see-through window cutouts!) + railing
    openings = []
    if lower_door_positions:
        for dx_d in lower_door_positions:
            openings.append((dx_d, lower_door_w, "door"))
    if lower_win_positions:
        for wx_w in lower_win_positions:
            openings.append((wx_w, lower_win_w, "win"))

    if openings:
        openings.sort(key=lambda item: item[0])
        cursor = -length / 2.0
        seg_idx = 0
        win_idx = 0
        for cx_o, ow, kind in openings:
            ol = max(cursor, cx_o - ow * 0.5)
            or_ = min(length / 2.0, cx_o + ow * 0.5)
            if ol - cursor > 0.04:
                link_child(add_box(f"{name}_LowerWall_s{seg_idx}", ((cursor + ol) * 0.5, -0.25, base_z / 2.0), (ol - cursor, 0.5, base_z), mat_wall, collection=collection))
                seg_idx += 1
            if kind == "door":
                # Verga superior do muro acima do vão da porta (z = lower_door_h .. base_z)
                lintel_h = max(0.12, base_z - lower_door_h)
                link_child(add_box(f"{name}_LowerDoorLintel_{seg_idx}", ((ol + or_) * 0.5, -0.25, lower_door_h + lintel_h * 0.5), (or_ - ol + 0.04, 0.5, lintel_h), mat_wall, collection=collection))
            else:
                # Janela real vazada de lado a lado (campo <-> interior da arquibancada!) com moldura nos 4 lados e vidro translúcido
                w_span = or_ - ol
                w_mid = (ol + or_) * 0.5
                win_h = lower_win_z1 - lower_win_z0
                link_child(add_box(f"{name}_WinWallBot_{win_idx}", (w_mid, -0.25, lower_win_z0 * 0.5), (w_span + 0.02, 0.5, lower_win_z0), mat_wall, collection=collection))
                top_h = max(0.08, base_z - lower_win_z1)
                link_child(add_box(f"{name}_WinWallTop_{win_idx}", (w_mid, -0.25, lower_win_z1 + top_h * 0.5), (w_span + 0.02, 0.5, top_h), mat_wall, collection=collection))
                # Moldura de concreto nos 4 lados atravessando toda a espessura do muro (visível por dentro e por fora!)
                ft = 0.055
                link_child(add_box(f"{name}_WinSill_{win_idx}", (w_mid, -0.25, lower_win_z0 + ft * 0.5), (w_span + 0.04, 0.56, ft), mat_concrete, collection=collection))
                link_child(add_box(f"{name}_WinHead_{win_idx}", (w_mid, -0.25, lower_win_z1 - ft * 0.5), (w_span + 0.04, 0.56, ft), mat_concrete, collection=collection))
                link_child(add_box(f"{name}_WinJambL_{win_idx}", (ol + ft * 0.5, -0.25, lower_win_z0 + win_h * 0.5), (ft, 0.56, win_h - ft * 1.6), mat_concrete, collection=collection))
                link_child(add_box(f"{name}_WinJambR_{win_idx}", (or_ - ft * 0.5, -0.25, lower_win_z0 + win_h * 0.5), (ft, 0.56, win_h - ft * 1.6), mat_concrete, collection=collection))
                if mat_win_glass is not None:
                    link_child(add_box(f"{name}_WinGlass_{win_idx}", (w_mid, -0.25, lower_win_z0 + win_h * 0.5), (max(0.1, w_span - ft * 2.0), 0.03, max(0.1, win_h - ft * 2.0)), mat_win_glass, collection=collection))
                win_idx += 1
            cursor = max(cursor, or_)
        if length / 2.0 - cursor > 0.04:
            link_child(add_box(f"{name}_LowerWall_s{seg_idx}", ((cursor + length / 2.0) * 0.5, -0.25, base_z / 2.0), (length / 2.0 - cursor, 0.5, base_z), mat_wall, collection=collection))
    else:
        link_child(add_box(f"{name}_LowerWall", (0.0, -0.25, base_z / 2.0), (length, 0.5, base_z), mat_wall, collection=collection))
    link_child(add_box(f"{name}_RailTop", (0.0, -0.08, base_z + 1.44), (length, 0.08, 0.08), mat_rail, collection=collection))
    link_child(add_box(f"{name}_RailMid", (0.0, -0.08, base_z + 0.75), (length, 0.06, 0.06), mat_rail, collection=collection))
    for px in np.arange(-length / 2.0 + 1.0, length / 2.0, 4.0):
        link_child(add_box(f"{name}_RailPost", (float(px), -0.08, base_z + 0.74), (0.08, 0.08, 1.48), mat_rail, collection=collection))

    # 2. Stepped tiers with open-top vomitory cutouts
    v_step_start = max(3, int(num_steps * 0.34))
    v_step_end = min(num_steps - 2, v_step_start + 3)
    vom_half_w = 1.65

    for i in range(num_steps):
        y_pos = (i + 0.5) * step_depth
        z_top = base_z + (i + 1) * step_height
        # Garante pé-direito livre (>= 2.22m) no 1º degrau quando há portas no muro inferior
        block_h = min(step_height + 0.55, z_top - 2.22) if (lower_door_positions and i == 0) else (step_height + 0.55)
        tier_mat = mat_red if (paint_red_tiers and mat_red is not None and i % 4 in (1, 2)) else mat_concrete

        t_depth = step_depth if (vomitory_positions and i == v_step_start - 1) else (step_depth + 0.04)
        if vomitory_positions and (v_step_start <= i < v_step_end):
            sorted_voms = sorted(vomitory_positions)
            cursor = -length / 2.0
            seg_idx = 0
            for vx in sorted_voms:
                gap_l = max(cursor, vx - vom_half_w)
                gap_r = min(length / 2.0, vx + vom_half_w)
                if gap_l - cursor > 0.1:
                    link_child(add_box(f"{name}_Tier_{i:02d}_s{seg_idx}", ((cursor + gap_l) * 0.5, y_pos, z_top - block_h / 2.0), (gap_l - cursor, t_depth, block_h), tier_mat, collection=collection))
                    seg_idx += 1
                cursor = max(cursor, gap_r)
            if length / 2.0 - cursor > 0.1:
                link_child(add_box(f"{name}_Tier_{i:02d}_s{seg_idx}", ((cursor + length / 2.0) * 0.5, y_pos, z_top - block_h / 2.0), (length / 2.0 - cursor, t_depth, block_h), tier_mat, collection=collection))
        else:
            link_child(add_box(f"{name}_Tier_{i:02d}", (0.0, y_pos, z_top - block_h / 2.0), (length, t_depth, block_h), tier_mat, collection=collection))

    # 3. Structural concrete pillar-beam frame underneath (visible from Rua Xavier Ferreira!)
    pillar_spacing = 7.5
    ext_mat = mat_back_ext or mat_concrete
    if lower_door_positions:
        # Piso contínuo de concreto sob toda a arquibancada (libera acesso real caminhável pelas portas!)
        link_child(add_box(f"{name}_UnderConcourseFloor", (0.0, total_depth * 0.5, -0.01), (length + 0.4, total_depth + 0.8, 0.08), mat_back_ext or mat_concrete, collection=collection))
    if vomitory_positions:
        # Laje contínua sólida de teto/piso na altura onde iniciam os vomitórios (flush com VomFloor, sem vãos ou escadas ao andar inferior!)
        v_z_front_c = base_z + v_step_start * step_height
        v_floor_zc = max(0.2, v_z_front_c - 2.3)
        ceil_i = max(1, int(math.floor((v_floor_zc + 0.55 - base_z) / step_height)))
        y_ceil0 = min(total_depth - 1.0, (ceil_i + 0.95) * step_depth)
        y_ceil1 = total_depth + 0.16
        z_ceil_bot = v_floor_zc - 0.11
        z_ceil_top = v_floor_zc + 0.11
        link_child(add_box(f"{name}_UnderCeiling", (0.0, (y_ceil0 + y_ceil1) * 0.5, (z_ceil_bot + z_ceil_top) * 0.5), (length + 0.2, y_ceil1 - y_ceil0, z_ceil_top - z_ceil_bot), ext_mat, collection=collection))
    for px in np.arange(-length / 2.0 + 2.0, length / 2.0, pillar_spacing):
        if vomitory_positions and any(abs(float(px) - vx) < 2.5 for vx in vomitory_positions):
            continue
        # Mantém apenas a linha de pilares intermediária (0.45) quando já existe BackColExt externo, removendo a coluna interna duplicada
        pillar_fracs = (0.45,) if (open_back_frame or open_back_parapet_z is not None) else (0.45, 0.96)
        for frac in pillar_fracs:
            py = frac * total_depth
            pz = base_z + frac * (top_z - base_z)
            pz0 = 0.0
            if (
                frac < 0.8
                and inner_pillar_z0_span is not None
                and inner_pillar_z0_span[0] <= float(px) <= inner_pillar_z0_span[1]
            ):
                pz0 = float(inner_pillar_z0_span[2])
            if pz > pz0 + 0.05:
                link_child(add_box(f"{name}_Pillar", (float(px), py, 0.5 * (pz0 + pz)), (0.65, 0.65, pz - pz0), ext_mat, collection=collection))
        if open_back_frame or open_back_parapet_z is not None:
            # Exposed horizontal tie-beam along back structural frame (Street View verified on East stand!)
            col_top_z = (top_z + 0.42) if (parapet_grille_max_lx is not None and float(px) <= parapet_grille_max_lx + 0.2) else (top_z + parapet_height)
            link_child(add_box(f"{name}_BackColExt", (float(px), total_depth + 0.45, col_top_z * 0.5), (0.65, 0.72, col_top_z), ext_mat, collection=collection))

    # 4. Back parapet wall (Street View: East stand exposes open 2-tier pillar-beam frame beneath upper parapet!)
    if open_back_frame:
        if parapet_grille_max_lx is not None:
            # Trecho Oeste em frente ao Studio Xavante (grade vazada com mureta baixa 0.42m + pilaretes pretos) + trecho Leste sólido!
            gx_min = -length * 0.5
            gx_split = float(parapet_grille_max_lx)
            gx_max = length * 0.5
            grille_span = gx_split - gx_min
            solid_span = gx_max - gx_split
            grille_h = min(2.2, parapet_height)
            add_box(f"{name}_BackParapet_BaseIn", ((gx_min + gx_split) * 0.5, total_depth + 0.14, (top_z - 0.35 + top_z + 0.42) * 0.5), (grille_span + 0.2, 0.28, 0.77), mat_parapet, parent=parent, collection=collection)
            add_box(f"{name}_BackParapet_BaseOut", ((gx_min + gx_split) * 0.5, total_depth + 0.42, (top_z - 0.35 + top_z + 0.42) * 0.5), (grille_span + 0.2, 0.28, 0.77), ext_mat, parent=parent, collection=collection)
            p_locs = list(np.linspace(gx_min + 0.3, gx_split, 6))
            for pi_g, px_p in enumerate(p_locs):
                add_box(f"{name}_ParapetPillar_{pi_g}", (float(px_p), total_depth + 0.18, top_z + grille_h * 0.5), (0.52, 0.54, grille_h), mat_parapet, parent=parent, collection=collection)
            for pi_g in range(len(p_locs) - 1):
                pa, pb = float(p_locs[pi_g]) + 0.26, float(p_locs[pi_g + 1]) - 0.26
                if pb > pa + 0.2:
                    add_open_iron_grille(f"{name}_ParapetGrille_{pi_g}", (pa, total_depth + 0.16), (pb, total_depth + 0.16), top_z + 0.42, grille_h - 0.46, mat_rail, bar_spacing=0.18, parent=parent, collection=collection)
            add_box(f"{name}_BackParapet_SolidIn", ((gx_split + gx_max) * 0.5, total_depth + 0.14, top_z + (parapet_height - 0.35) * 0.5), (solid_span + 0.2, 0.28, parapet_height + 0.35), mat_parapet, parent=parent, collection=collection)
            add_box(f"{name}_BackParapet_SolidOut", ((gx_split + gx_max) * 0.5, total_depth + 0.42, top_z + (parapet_height - 0.35) * 0.5), (solid_span + 0.2, 0.28, parapet_height + 0.35), ext_mat, parent=parent, collection=collection)
        else:
            # Upper black parapet inside + concrete backing only along top section, plus horizontal concrete tie-beams below!
            link_child(add_box(f"{name}_BackParapet_TopIn", (0.0, total_depth + 0.14, top_z + (parapet_height - 0.35) * 0.5), (length + 0.2, 0.28, parapet_height + 0.35), mat_parapet, collection=collection))
            link_child(add_box(f"{name}_BackParapet_TopOut", (0.0, total_depth + 0.42, top_z + (parapet_height - 0.35) * 0.5), (length + 0.2, 0.28, parapet_height + 0.35), ext_mat, collection=collection))
        for beam_z in (3.8, 7.4):
            link_child(add_box(f"{name}_TieBeam_{beam_z:.1f}", (0.0, total_depth + 0.40, beam_z), (length, 0.55, 0.65), ext_mat, collection=collection))
        if vomitory_positions:
            # Mureta de proteção na altura do pescoço do avatar (1.35m acima do piso dos vomitórios) mantendo embaixo e em cima vazados!
            v_z_front_g = base_z + v_step_start * step_height
            v_floor_zg = max(0.2, v_z_front_g - 2.3)
            g_z0 = v_floor_zg - 0.11
            g_z1 = v_floor_zg + 0.11 + 1.35
            link_child(add_box(f"{name}_BackGuard", (0.0, total_depth + 0.14, (g_z0 + g_z1) * 0.5), (length + 0.2, 0.28, g_z1 - g_z0), ext_mat, collection=collection))
    elif open_back_parapet_z is not None:
        # Parede de fundo apenas até a altura do pescoço do avatar no nível dos vomitórios (proteção); restante vazado para fora!
        link_child(add_box(f"{name}_BackParapet_LowIn", (0.0, total_depth + 0.14, open_back_parapet_z * 0.5), (length + 0.2, 0.28, open_back_parapet_z), mat_parapet, collection=collection))
        if mat_back_ext is not None:
            link_child(add_box(f"{name}_BackParapet_LowOut", (0.0, total_depth + 0.42, open_back_parapet_z * 0.5), (length + 0.2, 0.28, open_back_parapet_z), ext_mat, collection=collection))
        link_child(add_box(f"{name}_BackParapet_TopIn", (0.0, total_depth + 0.14, top_z + parapet_height * 0.5 - 0.30), (length + 0.2, 0.28, parapet_height + 0.60), mat_parapet, collection=collection))
        if mat_back_ext is not None:
            link_child(add_box(f"{name}_BackParapet_TopOut", (0.0, total_depth + 0.42, top_z + parapet_height * 0.5 - 0.30), (length + 0.2, 0.28, parapet_height + 0.60), ext_mat, collection=collection))
    else:
        link_child(add_box(f"{name}_BackParapet_In", (0.0, total_depth + 0.14, (top_z + parapet_height) / 2.0), (length + 0.2, 0.28, top_z + parapet_height), mat_parapet, collection=collection))
        if mat_back_ext is not None:
            link_child(add_box(f"{name}_BackParapet_Out", (0.0, total_depth + 0.42, (top_z + parapet_height) / 2.0), (length + 0.2, 0.28, top_z + parapet_height), ext_mat, collection=collection))
            for px in np.arange(-length / 2.0 + 3.0, length / 2.0 - 1.0, 8.0):
                link_child(add_box(f"{name}_BackRib", (float(px), total_depth + 0.68, (top_z + parapet_height) * 0.48), (0.55, 0.45, (top_z + parapet_height) * 0.96), ext_mat, collection=collection))

    if side_wall_left:
        add_sloped_railing(f"{name}_EndRail_L", (-length / 2.0 + 0.05, 0.0, base_z), (-length / 2.0 + 0.05, total_depth, top_z), mat_rail, height=1.1, parent=parent, collection=collection)
    if side_wall_right:
        add_sloped_railing(f"{name}_EndRail_R", (length / 2.0 - 0.05, 0.0, base_z), (length / 2.0 - 0.05, total_depth, top_z), mat_rail, height=1.1, parent=parent, collection=collection)

    # 5. Open-top recessed vomitories with walkable stairs (area interna <-> arquibancada!)
    if vomitory_positions:
        v_y0, v_y1 = v_step_start * step_depth, v_step_end * step_depth
        v_depth = v_y1 - v_y0
        v_cy = (v_y0 + v_y1) * 0.5
        v_z_front = base_z + v_step_start * step_height
        v_z_back = base_z + v_step_end * step_height
        v_floor_z = max(0.2, v_z_front - 2.3)
        v_floor_top = v_floor_z + 0.11
        door_top_z = v_floor_z + 2.93
        v_ceil_i = max(1, int(math.floor((v_floor_z + 0.55 - base_z) / step_height)))
        for idx, vx in enumerate(vomitory_positions):
            link_child(add_box(f"{name}_VomFloor_{idx}", (vx, v_cy, v_floor_z), (vom_half_w * 2.0, v_depth + 0.4, 0.22), ext_mat, collection=collection))
            # Fechamento lateral contínuo do piso interno até os degraus inferiores (elimina o vão aberto ao lado dos vomitórios)
            for fi in range(v_ceil_i + 1, v_step_start):
                fy0 = fi * step_depth
                fy1 = (fi + 1) * step_depth
                fcy = (fy0 + fy1) * 0.5
                f_tier_bot = base_z + fi * step_height - 0.55
                if f_tier_bot > v_floor_z + 0.05:
                    h_front = f_tier_bot - v_floor_z + 0.04
                    link_child(add_box(f"{name}_VomL_InFront_{idx}_{fi:02d}", (vx - vom_half_w - 0.11, fcy, v_floor_z + h_front * 0.5), (0.22, step_depth + 0.04, h_front), ext_mat, collection=collection))
                    link_child(add_box(f"{name}_VomR_InFront_{idx}_{fi:02d}", (vx + vom_half_w + 0.11, fcy, v_floor_z + h_front * 0.5), (0.22, step_depth + 0.04, h_front), ext_mat, collection=collection))
            # Escadaria caminhável em cimento puro dentro de cada vomitório (piso interno -> degrau frontal)
            n_vst = 10
            vst_y1 = v_y1 - 0.16
            vst_span = vst_y1 - v_y0
            vst_w = (vom_half_w - 0.06) * 2.0 - 0.02
            for vsi in range(n_vst):
                t0_v = vsi / float(n_vst)
                t1_v = (vsi + 1) / float(n_vst)
                vy_a = vst_y1 - t0_v * vst_span
                vy_b = vst_y1 - t1_v * vst_span
                vz_t = v_floor_top + t1_v * (v_z_front + 0.025 - v_floor_top)
                link_child(add_box(f"{name}_VomStair_{idx}_{vsi:02d}", (vx, (vy_a + vy_b) * 0.5, (v_floor_top + vz_t) * 0.5), (vst_w, (vy_a - vy_b) + 0.04, vz_t - v_floor_top), mat_concrete, collection=collection))
            wall_mat = mat_red or mat_concrete
            outer_mat = mat_dark or mat_rail
            vom_guard_h = step_height + 0.95
            vom_top_front = v_z_front + vom_guard_h
            vom_top_back = v_z_back + vom_guard_h
            v_tier_end_bot = base_z + v_step_end * step_height - 0.55
            v_back_z0 = min(door_top_z, v_tier_end_bot)
            # Fechamento em concreto no corredor interno abaixo dos degraus (apenas metade externa, sem invadir a escada vermelha)
            for seg in range(3):
                sy0 = v_y0 + (seg / 3.0) * v_depth
                sy1 = v_y0 + ((seg + 1) / 3.0) * v_depth
                scy = (sy0 + sy1) * 0.5
                s_tier_bot = base_z + (v_step_start + seg) * step_height - 0.55
                if s_tier_bot > v_floor_z + 0.05:
                    h_in = s_tier_bot - v_floor_z + 0.02
                    link_child(add_box(f"{name}_VomL_In_{idx}_{seg}", (vx - vom_half_w - 0.165, scy, v_floor_z + h_in * 0.5), (0.11, (sy1 - sy0) + 0.04, h_in), ext_mat, collection=collection))
                    link_child(add_box(f"{name}_VomR_In_{idx}_{seg}", (vx + vom_half_w + 0.165, scy, v_floor_z + h_in * 0.5), (0.11, (sy1 - sy0) + 0.04, h_in), ext_mat, collection=collection))
            # Paredes contínuas em U do vomitório (face interna 6cm à frente dos cortes dos degraus -> 100% vermelha mesmo com quantização Draco!)
            for side_s in (-1.0, 1.0):
                side_tag = "L" if side_s < 0 else "R"
                ix0 = (vx - vom_half_w - 0.11) if side_s < 0 else (vx + vom_half_w - 0.06)
                ix1 = (vx - vom_half_w + 0.06) if side_s < 0 else (vx + vom_half_w + 0.11)
                ox0 = (vx - vom_half_w - 0.22) if side_s < 0 else (vx + vom_half_w + 0.11)
                ox1 = (vx - vom_half_w - 0.11) if side_s < 0 else (vx + vom_half_w + 0.22)
                link_child(add_sloped_wall_prism(f"{name}_VomWallIn_{side_tag}_{idx}", ix0, ix1, v_y0, v_y1, v_floor_z, v_floor_z, vom_top_front, vom_top_back, wall_mat, collection=collection))
                link_child(add_sloped_wall_prism(f"{name}_VomWallOut_{side_tag}_{idx}", ox0, ox1, v_y0, v_y1, v_z_front - 0.25, v_z_back - 0.25, vom_top_front, vom_top_back, outer_mat, collection=collection))
                link_child(add_box(f"{name}_VomCornerIn_{side_tag}_{idx}", ((ix0 + ix1) * 0.5, v_y1 + 0.01, (v_back_z0 + vom_top_back) * 0.5), (ix1 - ix0, 0.14, vom_top_back - v_back_z0), wall_mat, collection=collection))
                link_child(add_box(f"{name}_VomCornerOut_{side_tag}_{idx}", ((ox0 + ox1) * 0.5, v_y1 + 0.15, (v_z_back - 0.25 + vom_top_back) * 0.5), (0.11, 0.14, vom_top_back - (v_z_back - 0.25)), outer_mat, collection=collection))
            # Parede de fechamento traseiro em U (face interna vermelha 6cm à frente do degrau traseiro; face externa preta acima dos degraus)
            link_child(add_box(f"{name}_VomBackWallIn_{idx}", (vx, v_y1 + 0.01, (v_back_z0 + vom_top_back) * 0.5), ((vom_half_w - 0.06) * 2.0 + 0.04, 0.14, vom_top_back - v_back_z0), wall_mat, collection=collection))
            link_child(add_box(f"{name}_VomBackWallOut_{idx}", (vx, v_y1 + 0.15, (v_z_back - 0.25 + vom_top_back) * 0.5), (vom_half_w * 2.0 + 0.22, 0.14, vom_top_back - (v_z_back - 0.25)), outer_mat, collection=collection))
            # Barra de proteção em ferro preto sobre o topo de toda a extensão em U do vomitório (imagem 1)
            vr_xl = vx - (vom_half_w + 0.08)
            vr_xr = vx + (vom_half_w + 0.08)
            vr_y0 = v_y0 + 0.04
            vr_y1 = v_y1 + 0.06
            add_sloped_railing(f"{name}_VomTopBarL_{idx}", (vr_xl, vr_y0, vom_top_front), (vr_xl, vr_y1, vom_top_back), outer_mat, height=0.26, post_spacing=1.0, parent=parent, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
            add_sloped_railing(f"{name}_VomTopBarR_{idx}", (vr_xr, vr_y0, vom_top_front), (vr_xr, vr_y1, vom_top_back), outer_mat, height=0.26, post_spacing=1.0, parent=parent, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
            add_sloped_railing(f"{name}_VomTopBarBack_{idx}", (vr_xl, vr_y1, vom_top_back), (vr_xr, vr_y1, vom_top_back), outer_mat, height=0.26, post_spacing=1.1, parent=parent, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
            if mat_yellow:
                for i in range(v_step_start):
                    zt_i = base_z + (i + 1) * step_height + 0.025
                    link_child(add_box(f"{name}_VomPathBot_{idx}_{i:02d}", (vx, (i + 0.5) * step_depth, zt_i - 0.025), (2.2, step_depth * 0.96, 0.05), mat_yellow, collection=collection))
                    if i >= 1:
                        zh_i = base_z + (i + 0.5) * step_height + 0.025
                        link_child(add_box(f"{name}_VomPathBotH_{idx}_{i:02d}", (vx, (i - 0.23) * step_depth, (base_z + i * step_height + zh_i) * 0.5), (2.2, step_depth * 0.48, zh_i - (base_z + i * step_height)), mat_yellow, collection=collection))
                for i in range(v_step_start, v_step_end):
                    zt_i = base_z + (i + 1) * step_height + 0.025
                    zh_i = base_z + (i + 0.5) * step_height + 0.025
                    for side_s in (-1.0, 1.0):
                        link_child(add_box(f"{name}_VomPathSide_{idx}_{i:02d}_{side_s}", (vx + side_s * (vom_half_w + 0.88), (i + 0.5) * step_depth, zt_i - 0.025), (1.3, step_depth * 0.96, 0.05), mat_yellow, collection=collection))
                        link_child(add_box(f"{name}_VomPathSideH_{idx}_{i:02d}_{side_s}", (vx + side_s * (vom_half_w + 0.88), (i - 0.23) * step_depth, (base_z + i * step_height + zh_i) * 0.5), (1.3, step_depth * 0.48, zh_i - (base_z + i * step_height)), mat_yellow, collection=collection))
                zh_end = base_z + (v_step_end + 0.5) * step_height + 0.025
                for side_s in (-1.0, 1.0):
                    link_child(add_box(f"{name}_VomPathSideH_{idx}_{v_step_end:02d}_{side_s}", (vx + side_s * (vom_half_w + 0.88), (v_step_end - 0.23) * step_depth, (base_z + v_step_end * step_height + zh_end) * 0.5), (1.3, step_depth * 0.48, zh_end - (base_z + v_step_end * step_height)), mat_yellow, collection=collection))
                for i in range(v_step_end, num_steps):
                    zt_i = base_z + (i + 1) * step_height + 0.025
                    zh_i = base_z + (i + 0.5) * step_height + 0.025
                    if i == v_step_end:
                        y_st0 = v_y1 + 0.24
                        y_st1 = (i + 1) * step_depth - step_depth * 0.02
                        link_child(add_box(f"{name}_VomPathTop_{idx}_{i:02d}", (vx, (y_st0 + y_st1) * 0.5, zt_i - 0.025), (2.2, max(0.2, y_st1 - y_st0), 0.05), mat_yellow, collection=collection))
                    else:
                        link_child(add_box(f"{name}_VomPathTop_{idx}_{i:02d}", (vx, (i + 0.5) * step_depth, zt_i - 0.025), (2.2, step_depth * 0.96, 0.05), mat_yellow, collection=collection))
                        link_child(add_box(f"{name}_VomPathTopH_{idx}_{i:02d}", (vx, (i - 0.23) * step_depth, (base_z + i * step_height + zh_i) * 0.5), (2.2, step_depth * 0.48, zh_i - (base_z + i * step_height)), mat_yellow, collection=collection))
            lintel_top_z = max(door_top_z + 0.12, v_tier_end_bot + 0.12)
            lintel_h = max(0.24, lintel_top_z - door_top_z)
            link_child(add_box(f"{name}_VomBackLintel_{idx}", (vx, v_y1 + 0.095, door_top_z + lintel_h * 0.5), ((vom_half_w - 0.06) * 2.0 + 0.44, 0.29, lintel_h), wall_mat, collection=collection))
            jamb_w, jamb_h = 0.10, door_top_z - v_floor_z
            jamb_x_in = vom_half_w - 0.06
            link_child(add_box(f"{name}_VomJambL_{idx}", (vx - jamb_x_in + jamb_w * 0.5, v_y1 + 0.095, v_floor_z + jamb_h * 0.5), (jamb_w, 0.29, jamb_h), wall_mat, collection=collection))
            link_child(add_box(f"{name}_VomJambR_{idx}", (vx + jamb_x_in - jamb_w * 0.5, v_y1 + 0.095, v_floor_z + jamb_h * 0.5), (jamb_w, 0.29, jamb_h), wall_mat, collection=collection))

    return parent


def build_continuous_corner(
    name, corner_inner, dir_a, dir_b, num_steps, step_depth, step_height,
    base_z, parapet_height, mat_concrete, mat_wall, mat_rail, mat_parapet,
    mat_dark, mat_red, mat_yellow, mat_back_ext=None, mat_win_glass=None, segments=3, r_inner=4.2,
    tunnel_opening=False, red_vomitory=False, open_back=False, close_ground_floor=False, parent_root=None, collection=None,
):
    cx, cy = corner_inner
    ax, ay = dir_a
    bx, by = dir_b
    ox = cx - r_inner * (ax + bx)
    oy = cy - r_inner * (ay + by)
    ang_a = math.atan2(ay, ax)
    ang_b = math.atan2(by, bx)
    diff = (ang_b - ang_a + math.pi) % (2.0 * math.pi) - math.pi

    def arc_pt(t, radial_offset):
        ang = ang_a + diff * t
        r = r_inner + radial_offset
        return (ox + math.cos(ang) * r, oy + math.sin(ang) * r)

    total_depth = num_steps * step_depth
    top_z = base_z + num_steps * step_height
    t_vals = [k / segments for k in range(segments + 1)]
    tunnel_seg = segments // 2
    tunnel_tiers = 8
    se_vom_tiers = 10  # 10 degraus abertos + 6 degraus superiores passando por cima (fiel à foto aérea da Curva SE!)

    for s in range(segments):
        t0, t1 = t_vals[s], t_vals[s + 1]
        if not (tunnel_opening and s == tunnel_seg):
            has_win = ((r_inner >= 8.0) or (s == tunnel_seg and not red_vomitory)) and (mat_win_glass is not None)
            add_curved_lower_wall_with_window(
                f"{name}_LowerWall_{s}", arc_pt, t0, t1, base_z,
                mat_wall, mat_concrete, mat_win_glass,
                has_window=has_win, parent=parent_root, collection=collection,
            )
            add_sloped_railing(f"{name}_FrontRail_{s}", (*arc_pt(t0, -0.08), base_z), (*arc_pt(t1, -0.08), base_z), mat_rail, height=1.44, post_spacing=2.2, parent=parent_root, collection=collection)
        for i in range(num_steps):
            if tunnel_opening and s == tunnel_seg and i < tunnel_tiers:
                continue
            if red_vomitory and s == tunnel_seg and (1 <= i < se_vom_tiers):
                continue
            r0, r1 = i * step_depth, (i + 1) * step_depth + 0.04
            z_top = base_z + (i + 1) * step_height
            add_quad_prism(f"{name}_Tier_{i:02d}_s{s}", arc_pt(t0, r0), arc_pt(t1, r0), arc_pt(t1, r1), arc_pt(t0, r1), z_top - (step_height + 0.55), z_top, mat_concrete, parent=parent_root, collection=collection)
        if open_back:
            z_par_in_bot = top_z - 0.35
            z_par_out_bot = top_z - 0.35
        else:
            z_par_in_bot = (top_z - 0.35) if (tunnel_opening and s == tunnel_seg) else 0.0
            z_par_out_bot = (base_z + tunnel_tiers * step_height - 0.9) if (tunnel_opening and s == tunnel_seg) else 0.0
        add_quad_prism(f"{name}_ParapetIn_{s}", arc_pt(t0, total_depth), arc_pt(t1, total_depth), arc_pt(t1, total_depth + 0.30), arc_pt(t0, total_depth + 0.30), z_par_in_bot, top_z + parapet_height, mat_parapet, parent=parent_root, collection=collection)
        if mat_back_ext is not None:
            add_quad_prism(f"{name}_ParapetOut_{s}", arc_pt(t0, total_depth + 0.28), arc_pt(t1, total_depth + 0.28), arc_pt(t1, total_depth + 0.58), arc_pt(t0, total_depth + 0.58), z_par_out_bot, top_z + parapet_height, mat_back_ext, parent=parent_root, collection=collection, uv_scale=0.35)

    # Piso térreo + teto contínuo na altura da base dos vomitórios nas curvas de ligação Sul <-> Leste <-> Norte (preservando vão do túnel da ambulância!)
    r_ceil0 = 1.95 * step_depth
    r_ceil1 = total_depth + 0.30
    z_c_bot, z_c_top = 2.44, 2.66
    for s in range(segments):
        if tunnel_opening and s == tunnel_seg:
            continue
        t0, t1 = t_vals[s], t_vals[s + 1]
        add_quad_prism(f"{name}_UnderConcourseFloor_{s}", arc_pt(t0, -0.2), arc_pt(t1, -0.2), arc_pt(t1, total_depth + 0.35), arc_pt(t0, total_depth + 0.35), -0.15, 0.03, mat_back_ext or mat_concrete, parent=parent_root, collection=collection, uv_scale=0.35)
        add_quad_prism(f"{name}_UnderCeiling_{s}", arc_pt(t0, r_ceil0), arc_pt(t1, r_ceil0), arc_pt(t1, r_ceil1), arc_pt(t0, r_ceil1), z_c_bot, z_c_top, mat_back_ext or mat_concrete, parent=parent_root, collection=collection, uv_scale=0.35)
        if open_back:
            if close_ground_floor:
                add_quad_prism(f"{name}_GroundWall_{s}", arc_pt(t0, total_depth), arc_pt(t1, total_depth), arc_pt(t1, total_depth + 0.30), arc_pt(t0, total_depth + 0.30), -0.05, z_c_bot + 0.04, mat_back_ext or mat_concrete, parent=parent_root, collection=collection, uv_scale=0.35)
            add_quad_prism(f"{name}_BackGuard_{s}", arc_pt(t0, total_depth), arc_pt(t1, total_depth), arc_pt(t1, total_depth + 0.30), arc_pt(t0, total_depth + 0.30), z_c_bot, z_c_top + 1.35, mat_back_ext or mat_concrete, parent=parent_root, collection=collection, uv_scale=0.35)
            add_quad_prism(f"{name}_TieBeam_{s}", arc_pt(t0, total_depth + 0.14), arc_pt(t1, total_depth + 0.14), arc_pt(t1, total_depth + 0.58), arc_pt(t0, total_depth + 0.58), 7.08, 7.72, mat_back_ext or mat_concrete, parent=parent_root, collection=collection, uv_scale=0.35)
    if open_back:
        for k, tv in enumerate(t_vals):
            bp = arc_pt(tv, total_depth + 0.43)
            col_h = top_z if (name == "Curva_Sudeste" and k == segments) else (top_z + parapet_height)
            add_box(f"{name}_BackCol_{k}", (bp[0], bp[1], col_h * 0.5), (0.65, 0.65, col_h), mat_back_ext or mat_concrete, parent=parent_root, collection=collection)

    if tunnel_opening:
        # Vomitório / Túnel da Curva Nordeste no mesmo padrão dos outros vomitórios:
        # paredes internas vermelhas, paredes externas pretas e barra preta de proteção no topo (passagem térrea aberta para ambulância)!
        t0, t1 = t_vals[tunnel_seg], t_vals[tunnel_seg + 1]
        r_tun = tunnel_tiers * step_depth
        z_tun_top = base_z + tunnel_tiers * step_height
        z_tun_ceil = z_tun_top - 0.90  # 5.39m de vão livre contínuo até o exterior
        vom_guard_h_ne = step_height + 0.95
        z_top_front_ne = base_z + vom_guard_h_ne
        z_top_back_ne = z_tun_top + vom_guard_h_ne
        vom_rail_mat_ne = mat_dark or mat_rail
        # Piso contínuo ao nível do chão atravessando do campo até o exterior
        add_quad_prism(f"{name}_TunnelDriveway", arc_pt(t0, -0.8), arc_pt(t1, -0.8), arc_pt(t1, total_depth + 3.0), arc_pt(t0, total_depth + 3.0), -0.10, 0.05, mat_concrete, parent=parent_root, collection=collection)
        # Paredes laterais em U na área aberta: face interna vermelha e externa preta até a altura padrão dos vomitórios
        add_quad_prism(f"{name}_TunnelCheekIn_L", arc_pt(t0, -0.45), arc_pt(t0 + 0.012, -0.45), arc_pt(t0 + 0.012, 0.0), arc_pt(t0, 0.0), 0.0, z_top_front_ne, mat_red, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelCheekOut_L", arc_pt(t0 - 0.010, -0.45), arc_pt(t0, -0.45), arc_pt(t0, 0.0), arc_pt(t0 - 0.010, 0.0), base_z - 0.02, z_top_front_ne, vom_rail_mat_ne, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelCheekIn_R", arc_pt(t1 - 0.012, -0.45), arc_pt(t1, -0.45), arc_pt(t1, 0.0), arc_pt(t1 - 0.012, 0.0), 0.0, z_top_front_ne, mat_red, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelCheekOut_R", arc_pt(t1, -0.45), arc_pt(t1 + 0.010, -0.45), arc_pt(t1 + 0.010, 0.0), arc_pt(t1, 0.0), base_z - 0.02, z_top_front_ne, vom_rail_mat_ne, parent=parent_root, collection=collection)

        add_sloped_quad_prism(f"{name}_TunnelWallIn_L", arc_pt(t0 - 0.001, 0.0), arc_pt(t0 + 0.012, 0.0), arc_pt(t0 + 0.012, r_tun + 0.12), arc_pt(t0 - 0.001, r_tun + 0.12), 0.0, 0.0, z_top_front_ne, z_top_back_ne, mat_red, parent=parent_root, collection=collection)
        add_sloped_quad_prism(f"{name}_TunnelWallOut_L", arc_pt(t0 - 0.010, 0.0), arc_pt(t0 - 0.001, 0.0), arc_pt(t0 - 0.001, r_tun + 0.12), arc_pt(t0 - 0.010, r_tun + 0.12), base_z - 0.25, z_tun_top - 0.25, z_top_front_ne, z_top_back_ne, vom_rail_mat_ne, parent=parent_root, collection=collection)
        add_sloped_quad_prism(f"{name}_TunnelWallIn_R", arc_pt(t1 - 0.012, 0.0), arc_pt(t1 + 0.001, 0.0), arc_pt(t1 + 0.001, r_tun + 0.12), arc_pt(t1 - 0.012, r_tun + 0.12), 0.0, 0.0, z_top_front_ne, z_top_back_ne, mat_red, parent=parent_root, collection=collection)
        add_sloped_quad_prism(f"{name}_TunnelWallOut_R", arc_pt(t1 + 0.001, 0.0), arc_pt(t1 + 0.010, 0.0), arc_pt(t1 + 0.010, r_tun + 0.12), arc_pt(t1 + 0.001, r_tun + 0.12), base_z - 0.25, z_tun_top - 0.25, z_top_front_ne, z_top_back_ne, vom_rail_mat_ne, parent=parent_root, collection=collection)

        # Paredes internas sob os degraus superiores até o pórtico externo (face interna do túnel em vermelho, externa ao corredor em concreto)
        add_quad_prism(f"{name}_TunnelInnerWallL", arc_pt(t0, r_tun + 0.12), arc_pt(t0 + 0.015, r_tun + 0.12), arc_pt(t0 + 0.015, total_depth + 0.30), arc_pt(t0, total_depth + 0.30), 0.0, z_tun_ceil + 0.4, mat_red, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelInnerWallConcL", arc_pt(t0 - 0.015, r_tun + 0.12), arc_pt(t0, r_tun + 0.12), arc_pt(t0, total_depth + 0.30), arc_pt(t0 - 0.015, total_depth + 0.30), 0.0, z_tun_ceil + 0.4, mat_concrete, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelInnerWallR", arc_pt(t1 - 0.015, r_tun + 0.12), arc_pt(t1, r_tun + 0.12), arc_pt(t1, total_depth + 0.30), arc_pt(t1 - 0.015, total_depth + 0.30), 0.0, z_tun_ceil + 0.4, mat_red, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelInnerWallConcR", arc_pt(t1, r_tun + 0.12), arc_pt(t1 + 0.015, r_tun + 0.12), arc_pt(t1 + 0.015, total_depth + 0.30), arc_pt(t1, total_depth + 0.30), 0.0, z_tun_ceil + 0.4, mat_concrete, parent=parent_root, collection=collection)

        # Verga / fechamento traseiro sobre a entrada do túnel (interno vermelho acima da verga; externo preto acima do 8º degrau)
        add_quad_prism(f"{name}_TunnelLintelIn", arc_pt(t0 - 0.001, r_tun - 0.22), arc_pt(t1 + 0.001, r_tun - 0.22), arc_pt(t1 + 0.001, r_tun + 0.12), arc_pt(t0 - 0.001, r_tun + 0.12), z_tun_ceil, z_top_back_ne, mat_red, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelLintelOut", arc_pt(t0 - 0.010, r_tun + 0.12), arc_pt(t1 + 0.010, r_tun + 0.12), arc_pt(t1 + 0.010, r_tun + 0.34), arc_pt(t0 - 0.010, r_tun + 0.34), z_tun_top - 0.25, z_top_back_ne, vom_rail_mat_ne, parent=parent_root, collection=collection)

        # Barra de proteção em ferro preto sobre o topo de toda a extensão em U
        add_sloped_railing(f"{name}_TunnelTopBarFrontL", (*arc_pt(t0 - 0.001, -0.45), z_top_front_ne), (*arc_pt(t0 - 0.001, 0.0), z_top_front_ne), vom_rail_mat_ne, height=0.26, post_spacing=0.45, parent=parent_root, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
        add_sloped_railing(f"{name}_TunnelTopBarFrontR", (*arc_pt(t1 + 0.001, -0.45), z_top_front_ne), (*arc_pt(t1 + 0.001, 0.0), z_top_front_ne), vom_rail_mat_ne, height=0.26, post_spacing=0.45, parent=parent_root, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
        add_sloped_railing(f"{name}_TunnelTopBarL", (*arc_pt(t0 - 0.001, 0.0), z_top_front_ne), (*arc_pt(t0 - 0.001, r_tun + 0.12), z_top_back_ne), vom_rail_mat_ne, height=0.26, post_spacing=1.0, parent=parent_root, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
        add_sloped_railing(f"{name}_TunnelTopBarR", (*arc_pt(t1 + 0.001, 0.0), z_top_front_ne), (*arc_pt(t1 + 0.001, r_tun + 0.12), z_top_back_ne), vom_rail_mat_ne, height=0.26, post_spacing=1.0, parent=parent_root, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
        add_sloped_railing(f"{name}_TunnelTopBarBack", (*arc_pt(t0 - 0.001, r_tun + 0.12), z_top_back_ne), (*arc_pt(t1 + 0.001, r_tun + 0.12), z_top_back_ne), vom_rail_mat_ne, height=0.26, post_spacing=1.1, parent=parent_root, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
        # Escadas amarelas laterais alinhadas à corda reta de seg0 e seg2 (sem vazar pela parede externa curva!)
        def tun_seg0_pt(u, rad):
            pa, pb = arc_pt(t0, rad), arc_pt(0.0, rad)
            return (pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u)

        def tun_seg2_pt(u, rad):
            pa, pb = arc_pt(t1, rad), arc_pt(1.0, rad)
            return (pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u)

        for side_tag, seg_fn in (("L", tun_seg0_pt), ("R", tun_seg2_pt)):
            for i in range(num_steps):
                r0_ts = i * step_depth + 0.02
                r1_ts = (total_depth - 0.04) if (i == num_steps - 1) else ((i + 1) * step_depth - 0.02)
                z_top = base_z + (i + 1) * step_height + 0.03
                add_quad_prism(f"{name}_TunnelStair_{side_tag}_{i:02d}", seg_fn(0.06, r0_ts), seg_fn(0.42, r0_ts), seg_fn(0.42, r1_ts), seg_fn(0.06, r1_ts), z_top - 0.05, z_top, mat_yellow, parent=parent_root, collection=collection)
                if i >= 1:
                    zh_ts = base_z + (i + 0.5) * step_height + 0.04
                    add_quad_prism(f"{name}_TunnelStairH_{side_tag}_{i:02d}", seg_fn(0.06, (i - 0.48) * step_depth), seg_fn(0.42, (i - 0.48) * step_depth), seg_fn(0.42, i * step_depth + 0.04), seg_fn(0.06, i * step_depth + 0.04), base_z + i * step_height, zh_ts, mat_yellow, parent=parent_root, collection=collection)

    if red_vomitory:
        # Vomitório real da Curva Sudeste no mesmo padrão dos outros vomitórios:
        # paredes em U com faces internas vermelhas, faces externas pretas e barra preta de proteção no topo!
        t0, t1 = t_vals[tunnel_seg], t_vals[tunnel_seg + 1]
        r_start = 1.0 * step_depth  # começa após o último degrau inferior (i == 0) livre para circulação!
        r_vom = se_vom_tiers * step_depth
        z_floor_se = base_z + step_height  # 2.93m (exatamente nivelado com o topo do degrau 0 de passagem!)
        z_vom_top = base_z + se_vom_tiers * step_height
        vom_guard_h_se = step_height + 0.95
        z_top_front_se = z_floor_se + vom_guard_h_se
        z_top_back_se = z_vom_top + vom_guard_h_se
        vom_rail_mat = mat_dark or mat_rail
        # Piso plano de concreto do vomitório nivelado com o degrau 0 de passagem até o interior do túnel
        add_quad_prism(f"{name}_RedVomFloor", arc_pt(t0, r_start), arc_pt(t1, r_start), arc_pt(t1, r_vom + 3.2), arc_pt(t0, r_vom + 3.2), z_floor_se - 0.45, z_floor_se, mat_concrete, parent=parent_root, collection=collection)
        # Paredes laterais em U: interna vermelha (desde o piso até o topo) e externa preta (acima dos degraus até o topo)
        add_sloped_quad_prism(f"{name}_RedVomWallIn_L", arc_pt(t0 - 0.001, r_start), arc_pt(t0 + 0.010, r_start), arc_pt(t0 + 0.010, r_vom + 0.12), arc_pt(t0 - 0.001, r_vom + 0.12), z_floor_se, z_floor_se, z_top_front_se, z_top_back_se, mat_red, parent=parent_root, collection=collection)
        add_sloped_quad_prism(f"{name}_RedVomWallOut_L", arc_pt(t0 - 0.010, r_start), arc_pt(t0 - 0.001, r_start), arc_pt(t0 - 0.001, r_vom + 0.12), arc_pt(t0 - 0.010, r_vom + 0.12), z_floor_se - 0.25, z_vom_top - 0.25, z_top_front_se, z_top_back_se, vom_rail_mat, parent=parent_root, collection=collection)
        add_sloped_quad_prism(f"{name}_RedVomWallIn_R", arc_pt(t1 - 0.010, r_start), arc_pt(t1 + 0.001, r_start), arc_pt(t1 + 0.001, r_vom + 0.12), arc_pt(t1 - 0.010, r_vom + 0.12), z_floor_se, z_floor_se, z_top_front_se, z_top_back_se, mat_red, parent=parent_root, collection=collection)
        add_sloped_quad_prism(f"{name}_RedVomWallOut_R", arc_pt(t1 + 0.001, r_start), arc_pt(t1 + 0.010, r_start), arc_pt(t1 + 0.010, r_vom + 0.12), arc_pt(t1 + 0.001, r_vom + 0.12), z_floor_se - 0.25, z_vom_top - 0.25, z_top_front_se, z_top_back_se, vom_rail_mat, parent=parent_root, collection=collection)
        # Fechamento traseiro sobre a passagem (interno vermelho acima da verga; externo preto acima do 10º degrau)
        add_quad_prism(f"{name}_RedVomLintelIn", arc_pt(t0 - 0.001, r_vom - 0.22), arc_pt(t1 + 0.001, r_vom - 0.22), arc_pt(t1 + 0.001, r_vom + 0.12), arc_pt(t0 - 0.001, r_vom + 0.12), z_vom_top - 0.92, z_top_back_se, mat_red, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_RedVomLintelOut", arc_pt(t0 - 0.010, r_vom + 0.12), arc_pt(t1 + 0.010, r_vom + 0.12), arc_pt(t1 + 0.010, r_vom + 0.34), arc_pt(t0 - 0.010, r_vom + 0.34), z_vom_top - 0.25, z_top_back_se, vom_rail_mat, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_RedVomBackStep", arc_pt(t0, r_vom + 3.2), arc_pt(t1, r_vom + 3.2), arc_pt(t1, r_vom + 3.8), arc_pt(t0, r_vom + 3.8), z_c_top - 0.05, (z_c_top + z_floor_se) * 0.5, mat_concrete, parent=parent_root, collection=collection)
        # Barra de proteção em ferro preto sobre o topo de toda a extensão em U do vomitório
        add_sloped_railing(f"{name}_RedVomTopBarL", (*arc_pt(t0 - 0.001, r_start), z_top_front_se), (*arc_pt(t0 - 0.001, r_vom + 0.12), z_top_back_se), vom_rail_mat, height=0.26, post_spacing=1.0, parent=parent_root, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
        add_sloped_railing(f"{name}_RedVomTopBarR", (*arc_pt(t1 + 0.001, r_start), z_top_front_se), (*arc_pt(t1 + 0.001, r_vom + 0.12), z_top_back_se), vom_rail_mat, height=0.26, post_spacing=1.0, parent=parent_root, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
        add_sloped_railing(f"{name}_RedVomTopBarBack", (*arc_pt(t0 - 0.001, r_vom + 0.12), z_top_back_se), (*arc_pt(t1 + 0.001, r_vom + 0.12), z_top_back_se), vom_rail_mat, height=0.26, post_spacing=1.1, parent=parent_root, collection=collection, include_mid=False, bar_thick=0.06, post_thick=0.055)
        # Escada amarela marcante alinhada nos dois lados do vomitório da Curva Sudeste (esquerdo em seg0 + direito em seg2)
        def seg0_pt(u, rad):
            pa, pb = arc_pt(t0, rad), arc_pt(0.0, rad)
            return (pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u)

        def seg2_pt(u, rad):
            pa, pb = arc_pt(t1, rad), arc_pt(1.0, rad)
            return (pa[0] + (pb[0] - pa[0]) * u, pa[1] + (pb[1] - pa[1]) * u)

        for side_tag, seg_fn in (("L", seg0_pt), ("", seg2_pt)):
            for i in range(num_steps):
                r0_y, r1_y = i * step_depth + 0.02, (i + 1) * step_depth - 0.02
                z_st = base_z + (i + 1) * step_height + 0.045
                add_quad_prism(f"{name}_RedVomYellowStair{side_tag}_{i:02d}", seg_fn(0.03, r0_y), seg_fn(0.36, r0_y), seg_fn(0.36, r1_y), seg_fn(0.03, r1_y), z_st - 0.06, z_st, mat_yellow, parent=parent_root, collection=collection)
                if i >= 1:
                    zh_st = base_z + (i + 0.5) * step_height + 0.045
                    add_quad_prism(f"{name}_RedVomYellowStair{side_tag}H_{i:02d}", seg_fn(0.03, (i - 0.48) * step_depth), seg_fn(0.36, (i - 0.48) * step_depth), seg_fn(0.36, i * step_depth + 0.04), seg_fn(0.03, i * step_depth + 0.04), base_z + i * step_height, zh_st, mat_yellow, parent=parent_root, collection=collection)


def build_goal(name, x_pos, facing_dir, mat_white, mat_net, mat_pole, parent_root=None, collection=None):
    """FIFA goalposts with smooth rounded corners, taut rectangular box net, and dark rear tension poles."""
    w, h, d, post_r = 7.32, 2.44, 2.01, 0.062
    add_cylinder(f"{name}_PostL", (x_pos, -w / 2.0, h / 2.0), post_r, h, mat_white, 16, parent=parent_root, collection=collection)
    add_cylinder(f"{name}_PostR", (x_pos, w / 2.0, h / 2.0), post_r, h, mat_white, 16, parent=parent_root, collection=collection)
    add_cylinder(f"{name}_Crossbar", (x_pos, 0.0, h), post_r, w, mat_white, 16, rot=(math.pi / 2.0, 0.0, 0.0), parent=parent_root, collection=collection)
    add_icosphere(f"{name}_JointL", (x_pos, -w / 2.0, h), post_r, mat_white, subdivisions=2, parent=parent_root, collection=collection)
    add_icosphere(f"{name}_JointR", (x_pos, w / 2.0, h), post_r, mat_white, subdivisions=2, parent=parent_root, collection=collection)

    x_front = x_pos - facing_dir * 0.045
    bx = x_front - facing_dir * d
    pole_x = bx - facing_dir * 0.045
    pole_h = h + 0.08
    for sy in (-w / 2.0, w / 2.0):
        add_cylinder(f"{name}_RearPole_{sy}", (pole_x, sy, pole_h * 0.5), 0.042, pole_h, mat_pole, 12, parent=parent_root, collection=collection)
        add_box(f"{name}_RearPoleCap_{sy}", (pole_x, sy, pole_h - 0.02), (0.12, 0.14, 0.04), mat_pole, parent=parent_root, collection=collection)

    # Single-sheet zero-thickness box net (4 quads) with exact 17x51x14 square cord alignment (0.1435m pitch)
    net_mesh = bpy.data.meshes.new(f"NoCollide_{name}_Net")
    net_obj = bpy.data.objects.new(f"NoCollide_{name}_Net", net_mesh)
    (collection or bpy.context.scene.collection).objects.link(net_obj)
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()
    u_w, u_d, v_h = 51.0 / 4.0, 14.0 / 4.0, 17.0 / 4.0  # 12.75, 3.50, 4.25 (exact multiples of 0.25 cord pitch)
    y0, y1 = -w * 0.5, w * 0.5
    quads = [
        ([(bx, y0, 0.0), (bx, y1, 0.0), (bx, y1, h), (bx, y0, h)], [(0.0, 0.0), (u_w, 0.0), (u_w, v_h), (0.0, v_h)]),
        ([(x_front, y0, h), (bx, y0, h), (bx, y1, h), (x_front, y1, h)], [(0.0, 0.0), (u_d, 0.0), (u_d, u_w), (0.0, u_w)]),
        ([(x_front, y0, 0.0), (bx, y0, 0.0), (bx, y0, h), (x_front, y0, h)], [(0.0, 0.0), (u_d, 0.0), (u_d, v_h), (0.0, v_h)]),
        ([(x_front, y1, 0.0), (bx, y1, 0.0), (bx, y1, h), (x_front, y1, h)], [(0.0, 0.0), (u_d, 0.0), (u_d, v_h), (0.0, v_h)]),
    ]
    for pts, uvs in quads:
        verts = [bm.verts.new(p) for p in pts]
        f = bm.faces.new(verts)
        for loop, uv in zip(f.loops, uvs):
            loop[uv_layer].uv = uv
    bm.to_mesh(net_mesh)
    bm.free()
    net_obj.data.materials.append(mat_net)
    if parent_root is not None:
        net_obj.parent = parent_root


def build_south_locker_room(
    mats, stadium_root, col,
    bowl_step_d, bowl_base_z, south_step_h, south_floor_bot,
):
    """Vestiário completo no 1º andar da Arquibancada Sul (corredor, banheiros, chuveiros, cadeiras e armários)."""
    z_fl = 0.030
    z_ceil = south_floor_bot  # 3.40m
    wall_mat = mats["vest_wall_grey"]
    tile_mat = mats["vest_tile"]
    epoxy_mat = mats["vest_epoxy_green"]
    white_mat = mats["white"]
    steel_mat = mats["steel_dark"]
    red_mat = mats["red_brasil"]
    black_mat = mats["black"]
    alum_mat = mats["aluminum"]

    def add_vwall(tag, x0, x1, y0, y1, z0=z_fl, z1=z_ceil, mat=wall_mat):
        add_box(tag, (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)), (abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)), mat, parent=stadium_root, collection=col)

    def add_stepped_end_wall(prefix, yc, thick=0.22):
        for si in range(4):
            sx0 = 56.48 if si == 0 else (56.5 + si * bowl_step_d)
            sx1 = 60.15 if si == 3 else (56.5 + (si + 1) * bowl_step_d)
            sz_top = 2.22 if si == 0 else min(z_ceil, bowl_base_z + (si + 1) * south_step_h - (south_step_h + 0.55))
            add_vwall(f"{prefix}_Step_{si:02d}", sx0, sx1, yc - thick * 0.5, yc + thick * 0.5, z_fl, sz_top, wall_mat)

    # 1. Pisos epóxi verde / cerâmico + forro branco + painéis de LED sempre acesos
    add_vwall("NoCollide_Vest_Floor_Corr", 56.48, 76.74, 25.46, 28.41, z_fl, z_fl + 0.008, epoxy_mat)
    add_vwall("NoCollide_Vest_Floor_E1Thresh", 56.22, 56.50, 26.78, 28.22, z_fl, z_fl + 0.008, epoxy_mat)
    add_vwall("NoCollide_Vest_Floor_HallA", 63.11, 76.74, 10.60, 20.32, z_fl, z_fl + 0.008, epoxy_mat)
    add_vwall("NoCollide_Vest_Floor_HallB", 63.11, 65.20, 20.32, 25.46, z_fl, z_fl + 0.008, epoxy_mat)
    add_vwall("NoCollide_Vest_Floor_Wet", 65.20, 76.74, 20.40, 25.40, z_fl, z_fl + 0.010, tile_mat)

    add_vwall("NoCollide_Vest_Ceil_Corr", 60.20, 76.72, 25.46, 28.40, z_ceil - 0.04, z_ceil - 0.01, white_mat)
    add_vwall("NoCollide_Vest_Ceil_Main", 63.05, 76.72, 10.55, 25.46, z_ceil - 0.04, z_ceil - 0.01, white_mat)
    led_coords = (
        (62.8, 27.0), (66.5, 27.0), (70.5, 27.0), (74.5, 27.0),
        (67.5, 22.87), (71.5, 22.87), (75.0, 22.87),
        (64.2, 22.5), (67.2, 16.5), (72.5, 16.5),
        (67.2, 12.8), (72.5, 12.8),
    )
    for li, (lx, ly) in enumerate(led_coords):
        add_box(f"NoCollide_Vest_LED_{li:02d}", (lx, ly, z_ceil - 0.055), (0.62, 1.24, 0.025), mats["vest_led"], parent=stadium_root, collection=col)

    # 2. Parede norte na linha da porta de entrada (x = 63.00) e parede oeste antes da segunda porta de acesso ao gramado E2 (y = 10.50)!
    add_vwall("Vest_FrontNorthWall", 62.89, 63.11, 10.40, 25.34, z_fl, z_ceil, wall_mat)
    add_vwall("Vest_WestWall_Main", 62.89, 76.74, 10.39, 10.61, z_fl, z_ceil, wall_mat)

    # 3. Corredor de acesso (y = 25.45..28.41, de SOUTH_EXT_E1 em x=76.88 até E1 em x=56.25) com nova porta abrível em x=61.60
    add_stepped_end_wall("Vest_CorrWall", 25.45, thick=0.22)
    add_vwall("Vest_CorrWall_A1", 60.15, 60.86, 25.34, 25.56, z_fl, z_ceil, wall_mat)
    add_vwall("Vest_CorrWall_A_Lintel", 60.84, 62.36, 25.34, 25.56, 2.08, z_ceil, wall_mat)
    add_vwall("Vest_CorrWall_A2", 62.34, 63.10, 25.34, 25.56, z_fl, z_ceil, wall_mat)
    add_box("Vest_CorrOutDoor_FrameL", (60.88, 25.45, 1.04), (0.08, 0.26, 2.08), steel_mat, parent=stadium_root, collection=col)
    add_box("Vest_CorrOutDoor_FrameR", (62.32, 25.45, 1.04), (0.08, 0.26, 2.08), steel_mat, parent=stadium_root, collection=col)
    add_box("Vest_CorrOutDoor_FrameT", (61.60, 25.45, 2.06), (1.52, 0.26, 0.08), steel_mat, parent=stadium_root, collection=col)
    add_vwall("NoCollide_Vest_Floor_OutThresh", 60.86, 62.34, 25.34, 25.46, z_fl, z_fl + 0.008, epoxy_mat)
    add_vwall("Vest_CorrWall_DoorLintel", 63.08, 65.12, 25.34, 25.56, 2.25, z_ceil, wall_mat)
    add_vwall("Vest_CorrWall_B", 65.10, 76.74, 25.34, 25.56, z_fl, z_ceil, wall_mat)
    add_box("Vest_CorrDoor_FrameL", (63.13, 25.45, 1.125), (0.06, 0.26, 2.25), steel_mat, parent=stadium_root, collection=col)
    add_box("Vest_CorrDoor_FrameR", (65.07, 25.45, 1.125), (0.06, 0.26, 2.25), steel_mat, parent=stadium_root, collection=col)
    add_box("Vest_CorrDoor_FrameT", (64.10, 25.45, 2.23), (2.00, 0.26, 0.06), steel_mat, parent=stadium_root, collection=col)
    # Placa SAIDA + interfone branco + rodapé preto + extintores no corredor
    add_box("NoCollide_Vest_ExitSign_Corr", (64.10, 25.31, 2.40), (0.48, 0.03, 0.20), mats["vest_exit_sign"], parent=stadium_root, collection=col)
    add_box("NoCollide_Vest_Intercom", (65.35, 25.31, 1.48), (0.24, 0.08, 0.30), white_mat, parent=stadium_root, collection=col)
    add_vwall("NoCollide_Vest_Baseboard_CorrE", 60.20, 76.70, 28.39, 28.41, z_fl, 0.16, black_mat)
    add_vwall("NoCollide_Vest_Baseboard_CorrW", 65.10, 76.70, 25.56, 25.58, z_fl, 0.16, black_mat)
    # Extintor no corredor
    add_cylinder("NoCollide_Vest_Extinguisher_Corr", (75.1, 28.28, 1.18), 0.085, 0.48, red_mat, 10, parent=stadium_root, collection=col)
    add_box("NoCollide_Vest_FireAlarm_Corr", (75.42, 28.28, 1.46), (0.14, 0.06, 0.18), red_mat, parent=stadium_root, collection=col)

    # 4. Parede frontal do banheiro rente ao batente da entrada (x = 65.30, y = 25.34 até a parede sul do banheiro y = 20.28, sem vão morto!)
    # Entrada do banheiro imediatamente à esquerda ao entrar no vestiário (y = 22.00..23.80)!
    add_vwall("Vest_WetWall_X_Top", 65.19, 65.41, 23.80, 25.34, z_fl, z_ceil, wall_mat)
    add_vwall("Vest_WetWall_DoorLintel", 65.19, 65.41, 21.98, 23.82, 2.25, z_ceil, wall_mat)
    add_vwall("Vest_WetWall_X", 65.19, 65.41, 20.28, 22.00, z_fl, z_ceil, wall_mat)
    add_vwall("Vest_WetWall_Y_South", 65.19, 76.74, 20.28, 20.46, z_fl, z_ceil, wall_mat)
    # Revestimento cerâmico das paredes laterais do corredor do banheiro e parede preta ao fundo com janela central (y = 21.92..23.82)
    add_vwall("Vest_WetTile_Left", 65.41, 76.68, 25.29, 25.34, z_fl, 2.82, tile_mat)
    add_vwall("Vest_WetTile_Right", 65.41, 76.68, 20.46, 20.51, z_fl, 2.82, tile_mat)
    add_vwall("Vest_WetBack_BlackL", 76.68, 76.74, 23.82, 25.34, z_fl, z_ceil, black_mat)
    add_vwall("Vest_WetBack_BlackR", 76.68, 76.74, 20.46, 21.92, z_fl, z_ceil, black_mat)
    add_vwall("Vest_WetBack_BlackBot", 76.68, 76.74, 21.90, 23.84, z_fl, 1.65, black_mat)
    add_vwall("Vest_WetBack_BlackTop", 76.68, 76.74, 21.90, 23.84, 2.25, z_ceil, black_mat)

    # 5. Ambiente frontal do banheiro (x = 65.41..69.92, entrando +X por y = 22.00..23.80):
    # A ESQUERDA (y = 25.29): Mictório inox menor (x = 65.42..67.22) -> 2 Sanitários (x = 67.24..69.92)
    ur_x0, ur_x1 = 65.42, 67.22
    ur_xc = 0.5 * (ur_x0 + ur_x1)
    ur_w = ur_x1 - ur_x0
    # Fundo inclinado em calha trapezoidal de aço inox + borda frontal + abas laterais + borda superior
    add_box("Vest_Urinal_BackPlate", (ur_xc, 25.27, 0.93), (ur_w, 0.035, 0.63), alum_mat, parent=stadium_root, collection=col)
    add_sloped_wall_prism("Vest_Urinal_SplashSlope", ur_x0 + 0.02, ur_x1 - 0.02, 25.08, 25.26, 0.62, 0.62, 0.66, 1.24, alum_mat, parent=stadium_root, collection=col)
    add_box("Vest_Urinal_TopLip", (ur_xc, 25.24, 1.235), (ur_w, 0.10, 0.045), alum_mat, parent=stadium_root, collection=col)
    add_box("Vest_Urinal_TroughBot", (ur_xc, 25.10, 0.625), (ur_w, 0.36, 0.045), alum_mat, parent=stadium_root, collection=col)
    add_box("Vest_Urinal_FrontLip", (ur_xc, 24.93, 0.685), (ur_w, 0.035, 0.12), alum_mat, parent=stadium_root, collection=col)
    add_box("Vest_Urinal_FrontRoll", (ur_xc, 24.93, 0.745), (ur_w, 0.050, 0.032), alum_mat, parent=stadium_root, collection=col)
    for ex_end in (ur_x0 + 0.015, ur_x1 - 0.015):
        add_sloped_wall_prism(f"Vest_Urinal_End_{ex_end:.2f}", ex_end - 0.015, ex_end + 0.015, 24.92, 25.28, 0.61, 0.61, 0.74, 1.25, alum_mat, collection=col, parent=stadium_root)
    for ux_p in (65.90, 66.74):
        add_cylinder(f"NoCollide_Vest_UrinalPipe_{ux_p:.1f}", (ux_p, 25.24, 1.36), 0.015, 0.24, alum_mat, 8, parent=stadium_root, collection=col)
        add_cylinder(f"NoCollide_Vest_UrinalValve_{ux_p:.1f}", (ux_p, 25.23, 1.48), 0.040, 0.05, alum_mat, 10, rot=(math.pi * 0.5, 0.0, 0.0), parent=stadium_root, collection=col)
    add_cylinder("NoCollide_Vest_UrinalDrainPVC", (67.02, 25.12, 0.32), 0.032, 0.58, white_mat, 8, parent=stadium_root, collection=col)

    # Divisórias e vasos dos 2 sanitários à esquerda (x = 67.24..69.92)
    stall_xs = (67.24, 68.58, 69.92)
    for sx_div in stall_xs:
        add_box(f"Vest_StallL_Div_{sx_div:.2f}", (sx_div, 24.58, 1.06), (0.05, 1.40, 1.92), white_mat, parent=stadium_root, collection=col)
    for ci_t in range(2):
        cx_t = 0.5 * (stall_xs[ci_t] + stall_xs[ci_t + 1])
        add_cylinder(f"Vest_ToiletLBase_{ci_t}", (cx_t, 24.82, 0.21), 0.17, 0.42, white_mat, 10, parent=stadium_root, collection=col)
        add_box(f"Vest_ToiletLSeat_{ci_t}", (cx_t, 24.78, 0.43), (0.36, 0.42, 0.05), white_mat, parent=stadium_root, collection=col)
        add_box(f"Vest_ToiletLTank_{ci_t}", (cx_t, 25.10, 0.68), (0.38, 0.18, 0.42), white_mat, parent=stadium_root, collection=col)

    # A DIREITA (y = 20.51): Balcão de granito preto + espelho encurtados até a parede divisória (x = 65.41..69.92) mantendo 4 pias
    van_x0, van_x1 = 65.41, 69.92
    van_xc = 0.5 * (van_x0 + van_x1)
    add_vwall("Vest_Vanity_Top", van_x0, van_x1, 20.51, 21.14, 0.78, 0.86, mats["vest_granite"])
    add_vwall("Vest_Vanity_Apron", van_x0, van_x1, 21.08, 21.14, 0.64, 0.78, mats["vest_granite"])
    for vx_leg in (65.50, 67.66, 69.82):
        add_box(f"Vest_Vanity_Leg_{vx_leg:.2f}", (vx_leg, 20.84, 0.38), (0.06, 0.50, 0.76), steel_mat, parent=stadium_root, collection=col)
    for si_s, sx_sink in enumerate((66.00, 67.12, 68.24, 69.36)):
        add_box(f"NoCollide_Vest_SinkRim_{si_s}", (sx_sink, 20.84, 0.865), (0.54, 0.40, 0.025), white_mat, parent=stadium_root, collection=col)
        add_box(f"NoCollide_Vest_SinkBasin_{si_s}", (sx_sink, 20.84, 0.88), (0.44, 0.30, 0.015), mats["concrete_dark"], parent=stadium_root, collection=col)
        add_cylinder(f"NoCollide_Vest_Faucet_{si_s}", (sx_sink, 20.62, 0.94), 0.016, 0.16, alum_mat, 8, parent=stadium_root, collection=col)
    add_box("NoCollide_Vest_Mirror", (van_xc, 20.525, 1.48), (van_x1 - van_x0 - 0.04, 0.02, 1.16), mats["vest_mirror"], parent=stadium_root, collection=col)
    add_box("NoCollide_Vest_MirrorFrame", (van_xc, 20.518, 1.48), (van_x1 - van_x0, 0.015, 1.22), black_mat, parent=stadium_root, collection=col)
    # Dispenser de papel toalha montado na parede frontal logo na entrada do banheiro (x = 65.47, y = 21.48)
    add_box("NoCollide_Vest_TowelDisp", (65.47, 21.48, 1.42), (0.12, 0.28, 0.36), white_mat, parent=stadium_root, collection=col)

    # Parede separando o ambiente dos sanitários/pia do ambiente dos chuveiros (x = 69.92..70.08, passagem central y = 22.00..23.80)
    add_vwall("Vest_ShowerDivWall_L", 69.92, 70.08, 23.80, 25.34, z_fl, z_ceil, wall_mat)
    add_vwall("Vest_ShowerDivWall_R", 69.92, 70.08, 20.46, 22.00, z_fl, z_ceil, wall_mat)
    add_vwall("Vest_ShowerDivWall_Lintel", 69.92, 70.08, 21.98, 23.82, 2.25, z_ceil, wall_mat)

    # 6. Área de Chuveiros separada (x = 70.08..76.68): 6 à esquerda (y=25.28) e 6 à direita (y=20.52) + ralo linear central
    add_box("NoCollide_Vest_ShowerDrain", (73.32, 22.87, z_fl + 0.013), (6.00, 0.14, 0.008), alum_mat, parent=stadium_root, collection=col)
    for sx_sh in (70.70, 71.75, 72.80, 73.85, 74.90, 75.95):
        for side_tag, y_w, face_dy in (("R", 20.52, 1.0), ("L", 25.28, -1.0)):
            add_box(f"NoCollide_Vest_Niche_{side_tag}_{sx_sh:.1f}", (sx_sh, y_w + face_dy * 0.02, 1.24), (0.38, 0.04, 0.38), black_mat, parent=stadium_root, collection=col)
            add_cylinder(f"NoCollide_Vest_ShowerValve_{side_tag}_{sx_sh:.1f}", (sx_sh, y_w + face_dy * 0.05, 1.00), 0.028, 0.08, alum_mat, 8, rot=(math.pi * 0.5, 0.0, 0.0), parent=stadium_root, collection=col)
            add_box(f"NoCollide_Vest_ShowerArm_{side_tag}_{sx_sh:.1f}", (sx_sh, y_w + face_dy * 0.14, 2.15), (0.03, 0.26, 0.03), alum_mat, parent=stadium_root, collection=col)
            add_cylinder(f"NoCollide_Vest_ShowerHead_{side_tag}_{sx_sh:.1f}", (sx_sh, y_w + face_dy * 0.26, 2.10), 0.065, 0.05, alum_mat, 10, rot=(face_dy * 0.35, 0.0, 0.0), parent=stadium_root, collection=col)

    # 7. Armários brancos dos atletas com cabideiro metálico, almofadas alternadas e identificação "G.E. BRASIL" numerada
    def add_athlete_locker_row(prefix, ox, oy, dir_x, dir_y, face_x, face_y, count, bay_w=0.96, start_num=1):
        bay_d = 0.62
        top_h = 2.36
        header_mat = mats.get("vest_locker_header", red_mat)
        plaque_yaw = math.atan2(face_x, -face_y)
        # Painel traseiro contínuo e divisor lateral final
        tot_w = count * bay_w
        cx_row = ox + dir_x * (tot_w * 0.5)
        cy_row = oy + dir_y * (tot_w * 0.5)
        sx_tot = abs(dir_x) * tot_w + abs(face_x) * 0.04
        sy_tot = abs(dir_y) * tot_w + abs(face_y) * 0.04
        add_box(f"{prefix}_Back", (cx_row + face_x * 0.02, cy_row + face_y * 0.02, top_h * 0.5 + z_fl), (max(0.04, sx_tot), max(0.04, sy_tot), top_h), white_mat, parent=stadium_root, collection=col)

        for bi in range(count + 1):
            px_d = ox + dir_x * (bi * bay_w) + face_x * (bay_d * 0.5)
            py_d = oy + dir_y * (bi * bay_w) + face_y * (bay_d * 0.5)
            sx_div = abs(dir_x) * 0.04 + abs(face_x) * bay_d
            sy_div = abs(dir_y) * 0.04 + abs(face_y) * bay_d
            add_box(f"{prefix}_Div_{bi:02d}", (px_d, py_d, top_h * 0.5 + z_fl), (sx_div, sy_div, top_h), white_mat, parent=stadium_root, collection=col)

        for bi in range(count):
            bx = ox + dir_x * ((bi + 0.5) * bay_w)
            by = oy + dir_y * ((bi + 0.5) * bay_w)
            inner_w = bay_w - 0.04
            sx_bay = abs(dir_x) * inner_w + abs(face_x) * (bay_d - 0.04)
            sy_bay = abs(dir_y) * inner_w + abs(face_y) * (bay_d - 0.04)
            # Base inferior do banco + almofada alternando vermelho/preto
            add_box(f"{prefix}_BenchBase_{bi:02d}", (bx + face_x * (bay_d * 0.5), by + face_y * (bay_d * 0.5), z_fl + 0.21), (sx_bay, sy_bay, 0.42), white_mat, parent=stadium_root, collection=col)
            cush_mat = red_mat if (bi % 2 == 0) else black_mat
            add_box(f"{prefix}_Cushion_{bi:02d}", (bx + face_x * (bay_d * 0.5), by + face_y * (bay_d * 0.5), z_fl + 0.455), (sx_bay - 0.02, sy_bay - 0.02, 0.07), cush_mat, parent=stadium_root, collection=col)
            # Compartimento fechado superior branco (z = 1.92..2.36) + placa vermelha "G.E. BRASIL / AVANTE COM TODO ESQUADRÃO / 01..24"
            add_box(f"{prefix}_UpperBox_{bi:02d}", (bx + face_x * (bay_d * 0.5), by + face_y * (bay_d * 0.5), z_fl + 2.14), (sx_bay, sy_bay, 0.44), white_mat, parent=stadium_root, collection=col)
            tile_idx = (start_num - 1 + bi) % 24
            col_t, row_t = tile_idx % 4, tile_idx // 4
            u0 = col_t / 4.0 + 0.0012
            u1 = (col_t + 1) / 4.0 - 0.0012
            v1 = 1.0 - row_t / 6.0 - 0.0018
            v0 = 1.0 - (row_t + 1) / 6.0 + 0.0018
            pl = add_plaque_box(
                f"NoCollide_{prefix}_Header_{bi:02d}",
                (bx + face_x * (bay_d + 0.012), by + face_y * (bay_d + 0.012), z_fl + 2.14),
                bay_w - 0.008,
                0.024,
                0.44,
                header_mat,
                parent=stadium_root,
                collection=col,
                uv_rect=(u0, u1, v0, v1),
            )
            pl.rotation_euler = Euler((0.0, 0.0, plaque_yaw), "XYZ")
            # Varão metálico cabideiro
            sx_rod = abs(dir_x) * inner_w + abs(face_x) * 0.03
            sy_rod = abs(dir_y) * inner_w + abs(face_y) * 0.03
            add_box(f"NoCollide_{prefix}_Rod_{bi:02d}", (bx + face_x * 0.30, by + face_y * 0.30, z_fl + 1.80), (sx_rod, sy_rod, 0.025), alum_mat, parent=stadium_root, collection=col)

    # Parede interna do fundo alinhada à parede externa (x = 76.68..76.74, y = 10.61..20.28) recortada ao redor de 2 janelas iguais à do banheiro
    vest_wins = ((12.10, 14.00), (15.10, 17.00))
    vest_win_z0, vest_win_z1 = 1.65, 2.25
    vb_y_cur = 10.61
    for wi_b, (wy0_b, wy1_b) in enumerate(vest_wins):
        add_vwall(f"Vest_BackWall_Pier{wi_b}", 76.68, 76.74, vb_y_cur, wy0_b, z_fl, z_ceil, wall_mat)
        add_vwall(f"Vest_BackWall_Sill{wi_b}", 76.68, 76.74, wy0_b, wy1_b, z_fl, vest_win_z0, wall_mat)
        add_vwall(f"Vest_BackWall_Lintel{wi_b}", 76.68, 76.74, wy0_b, wy1_b, vest_win_z1, z_ceil, wall_mat)
        vb_y_cur = wy1_b
    add_vwall("Vest_BackWall_PierEnd", 76.68, 76.74, vb_y_cur, 20.28, z_fl, z_ceil, wall_mat)

    # 2 alas laterais de armários encostando rente à parede do fundo (x = 76.68, sem vão nos cantos)
    add_athlete_locker_row("Vest_Lockers_West", 64.18, 10.65, 1.0, 0.0, 0.0, 1.0, count=13, start_num=1)
    add_athlete_locker_row("Vest_Lockers_East", 66.10, 20.24, 1.0, 0.0, 0.0, -1.0, count=11, start_num=14)


def add_hooded_reflector_lamp(tag, cx, cy, cz, parent, mats, collection=None, body_depth=0.14):
    """Builds a single hooded floodlight projector unit (ballast body + 4-sided aluminum hood + recessed lamp)."""
    mat_dark = mats["steel_dark"]
    mat_hood = mats["aluminum"]
    mat_lamp = mats["lamp"]
    add_box(f"{tag}_Body", (cx, cy + body_depth * 0.5 + 0.02, cz), (0.58, body_depth, 0.46), mat_dark, parent=parent, collection=collection)
    add_box(f"{tag}_HoodT", (cx, cy - 0.06, cz + 0.322), (0.88, 0.28, 0.036), mat_hood, parent=parent, collection=collection)
    add_box(f"{tag}_HoodB", (cx, cy - 0.06, cz - 0.322), (0.88, 0.28, 0.036), mat_hood, parent=parent, collection=collection)
    add_box(f"{tag}_HoodL", (cx - 0.422, cy - 0.06, cz), (0.036, 0.28, 0.61), mat_hood, parent=parent, collection=collection)
    add_box(f"{tag}_HoodR", (cx + 0.422, cy - 0.06, cz), (0.036, 0.28, 0.61), mat_hood, parent=parent, collection=collection)
    add_box(f"{tag}_Lamp", (cx, cy, cz), (0.80, 0.04, 0.60), mat_lamp, parent=parent, collection=collection)


def add_open_reflector_rack_4x4(name, head, mats, mat_frame, mat_crossbar_alt=None, collection=None):
    """Builds the 4x4 open crossbar reflector array (identical lamp assembly across tubular and lattice towers)."""
    for ux in (-1.35, 1.35):
        add_box(f"{name}_RackUpright_{ux:+.2f}", (ux, 0.22, 0.0), (0.11, 0.11, 4.00), mat_frame, parent=head, collection=collection)
    add_box(f"{name}_RackMountCore", (0.0, 0.24, -1.75), (2.80, 0.24, 0.18), mat_frame, parent=head, collection=collection)

    row_zs = (-1.50, -0.50, 0.50, 1.50)
    col_xs = (-1.71, -0.57, 0.57, 1.71)
    alt_mat = mat_crossbar_alt if mat_crossbar_alt is not None else mat_frame
    for ri, rz in enumerate(row_zs):
        add_box(f"{name}_Crossbar_{ri}", (0.0, 0.15, rz), (4.60, 0.08, 0.08), mat_frame if ri % 2 == 1 else alt_mat, parent=head, collection=collection)
        for ci, cx in enumerate(col_xs):
            add_hooded_reflector_lamp(f"{name}_R{ri}C{ci}", cx, -0.01, rz, head, mats, collection=collection)


def _add_truss_strut(name, p0, p1, thickness, mat, parent=None, collection=None):
    """Creates a structural bar connecting two 3D points with exact orientation."""
    a, b = Vector(p0), Vector(p1)
    vec = b - a
    length = vec.length
    if length < 1e-4:
        return None
    obj = add_box(name, tuple((a + b) * 0.5), (thickness, thickness, length), mat, parent=parent, collection=collection)
    obj.rotation_euler = vec.normalized().to_track_quat('Z', 'Y').to_euler()
    return obj


def build_floodlight_mast(name, x, y, height, yaw, mat_metal, mats, parent_root=None, collection=None):
    """Tapered galvanized steel X-truss floodlight tower (Rua Dr. João Pessoa) with intermediate platforms, top cantilever catwalk & spire."""
    parent = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(parent)
    parent.location = Vector((x, y, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    if parent_root is not None:
        parent.parent = parent_root

    mat_truss = mats.get("truss_steel", mat_metal)
    mat_dark = mats["steel_dark"]

    # 1. Tapered 4-chord open X-braced lattice shaft (base 3.00m -> top 1.16m)
    num_bays = 11
    z_levels = [0.0] + [0.6 + (height - 0.8) * (i / float(num_bays)) for i in range(1, num_bays + 1)]
    half_bot, half_top = 1.50, 0.58

    def _corners_at(z_val):
        f = max(0.0, min(1.0, z_val / height))
        h = half_bot * (1.0 - f) + half_top * f
        return ((-h, -h, z_val), (h, -h, z_val), (h, h, z_val), (-h, h, z_val))

    for sx in (-1, 1):
        for sy in (-1, 1):
            add_box(f"{name}_Pad_{sx}_{sy}", (sx * half_bot, sy * half_bot, 0.14), (0.42, 0.42, 0.36), mats["concrete_weathered"], parent=parent, collection=collection)
            _add_truss_strut(
                f"{name}_Leg_{sx}_{sy}",
                (sx * half_bot, sy * half_bot, 0.0),
                (sx * half_top, sy * half_top, z_levels[-1]),
                0.11, mat_truss, parent=parent, collection=collection,
            )

    for bi in range(num_bays):
        z0, z1 = z_levels[bi], z_levels[bi + 1]
        c0 = _corners_at(z0)
        c1 = _corners_at(z1)
        for face_i in range(4):
            nj = (face_i + 1) % 4
            # Horizontal ring bar at bay top + full X-diagonals on every face
            _add_truss_strut(f"NoCollide_{name}_Girt_{bi}_{face_i}", c1[face_i], c1[nj], 0.062, mat_truss, parent=parent, collection=collection)
            _add_truss_strut(f"NoCollide_{name}_DiagA_{bi}_{face_i}", c0[face_i], c1[nj], 0.048, mat_truss, parent=parent, collection=collection)
            _add_truss_strut(f"NoCollide_{name}_DiagB_{bi}_{face_i}", c0[nj], c1[face_i], 0.048, mat_truss, parent=parent, collection=collection)

    # 2. Two grated intermediate rest platforms + continuous interior vertical access ladder
    for pi_plat, bay_idx in enumerate((2, 6)):
        zp = z_levels[bay_idx]
        hp = half_bot * (1.0 - zp / height) + half_top * (zp / height)
        add_box(f"{name}_MidPlatform_{pi_plat}", (0.0, 0.0, zp), (hp * 1.96, hp * 1.96, 0.06), mat_dark, parent=parent, collection=collection)

    lad_x = -0.28
    for lr in (-0.18, 0.18):
        _add_truss_strut(f"NoCollide_{name}_LadRail_{lr:+.2f}", (lad_x + lr, 0.12, 0.4), (lad_x + lr, 0.12, z_levels[-1] + 0.15), 0.032, mat_dark, parent=parent, collection=collection)
    for rz in np.arange(0.60, z_levels[-1], 0.42):
        add_box(f"NoCollide_{name}_LadRung_{rz:.2f}", (lad_x, 0.12, float(rz)), (0.38, 0.028, 0.028), mat_dark, parent=parent, collection=collection)

    # 3. Signature elongated top cantilever maintenance catwalk & railed gantry cage (matches real tower silhouette)
    z_cat = z_levels[-1]
    cat_w, cat_d = 7.20, 1.90
    cat_yc = -0.20  # slightly cantilevered toward pitch (-Y)
    add_box(f"{name}_CatwalkDeck", (0.0, cat_yc, z_cat + 0.05), (cat_w, cat_d, 0.09), mat_dark, parent=parent, collection=collection)
    for sx_b in (-1.0, 1.0):
        # Diagonal under-truss knee braces supporting both cantilevered wings
        for sy_b in (-0.52, 0.52):
            _add_truss_strut(
                f"NoCollide_{name}_WingBrace_{sx_b:+.0f}_{sy_b:+.2f}",
                (sx_b * half_top, sy_b, z_levels[-2]),
                (sx_b * (cat_w * 0.46), cat_yc + sy_b * 1.15, z_cat + 0.04),
                0.075, mat_truss, parent=parent, collection=collection,
            )

    # Perimeter railed safety cage around the full 7.2m x 1.9m top catwalk
    y_cf, y_cb = cat_yc - cat_d * 0.48, cat_yc + cat_d * 0.48
    rail_h = 1.08
    post_xs = [-cat_w * 0.48, -cat_w * 0.32, -cat_w * 0.16, 0.0, cat_w * 0.16, cat_w * 0.32, cat_w * 0.48]
    for px_r in post_xs:
        for py_r in (y_cf, y_cb):
            add_box(f"NoCollide_{name}_CagePost_{px_r:+.2f}_{py_r:+.2f}", (px_r, py_r, z_cat + 0.08 + rail_h * 0.5), (0.04, 0.04, rail_h), mat_truss, parent=parent, collection=collection)
    for frac_h, htag in ((0.50, "Mid"), (1.00, "Top")):
        zr = z_cat + 0.08 + rail_h * frac_h
        add_box(f"NoCollide_{name}_RailF_{htag}", (0.0, y_cf, zr), (cat_w * 0.96, 0.04, 0.04), mat_truss, parent=parent, collection=collection)
        add_box(f"NoCollide_{name}_RailB_{htag}", (0.0, y_cb, zr), (cat_w * 0.96, 0.04, 0.04), mat_truss, parent=parent, collection=collection)
        for sx_e in (-cat_w * 0.48, cat_w * 0.48):
            add_box(f"NoCollide_{name}_RailS_{htag}_{sx_e:+.2f}", (sx_e, cat_yc, zr), (0.04, cat_d * 0.96, 0.04), mat_truss, parent=parent, collection=collection)

    # Central A-frame truss apex & vertical lightning rod spire rising above top cage
    apex_z = z_cat + 1.55
    for sx_a in (-0.58, 0.58):
        for sy_a in (y_cf + 0.15, y_cb - 0.15):
            _add_truss_strut(f"NoCollide_{name}_ApexLeg_{sx_a:+.2f}_{sy_a:+.2f}", (sx_a, sy_a, z_cat + 0.08), (0.0, cat_yc, apex_z), 0.055, mat_truss, parent=parent, collection=collection)
    add_cylinder(f"NoCollide_{name}_LightningRod", (0.0, cat_yc, apex_z + 0.85), 0.018, 1.70, mat_dark, segments=6, parent=parent, collection=collection)

    # 4. Quatro linhas/camadas horizontais de refletores com cúpula sob/diante da passarela mirando o campo
    head = bpy.data.objects.new(f"{name}_HeadPivot", None)
    (collection or bpy.context.scene.collection).objects.link(head)
    head.location = Vector((0.0, y_cf - 0.22, z_cat + 0.15))
    head.rotation_euler = Euler((math.radians(18.0), 0.0, 0.0), "XYZ")
    head.parent = parent

    row_zs = (-1.14, -0.38, 0.38, 1.14)
    col_xs = (-2.85, -1.71, -0.57, 0.57, 1.71, 2.85)
    for ux_r in (-2.28, 0.0, 2.28):
        add_box(f"{name}_RackUpright_{ux_r:+.2f}", (ux_r, 0.20, 0.0), (0.09, 0.09, 2.55), mat_truss, parent=head, collection=collection)
    for ri, rz in enumerate(row_zs):
        add_box(f"{name}_LightBar_R{ri}", (0.0, 0.16, rz), (6.50, 0.08, 0.08), mat_truss, parent=head, collection=collection)
        for ci, cx_l in enumerate(col_xs):
            add_hooded_reflector_lamp(f"{name}_R{ri}C{ci}", cx_l, -0.02, rz, head, mats, collection=collection)
    return parent


def build_juscelino_floodlight_mast(name, x, y, height, yaw, mats, parent_root=None, collection=None):
    """Poste tubular maciço escalonado com escada traseira, cesto de manutenção e 16 refletores individuais (Av. Juscelino)."""
    parent = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(parent)
    parent.location = Vector((x, y, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    if parent_root is not None:
        parent.parent = parent_root

    mat_red = mats["red_brasil"]
    mat_black = mats["black"]
    mat_dark = mats["steel_dark"]
    mat_hood = mats["aluminum"]
    mat_lamp = mats["lamp"]

    # Base de concreto + poste metálico tubular maciço em 3 seções com faixas alternadas VERMELHO e PRETO
    add_cylinder(f"{name}_BasePad", (0.0, 0.0, 0.20), 0.62, 0.40, mats["concrete_weathered"], segments=14, parent=parent, collection=collection)
    pole_bands = [
        (0.40, 3.15, 0.440, 0.437, mat_black),
        (3.15, 5.90, 0.437, 0.435, mat_red),
        (5.90, 8.65, 0.435, 0.432, mat_black),
        (8.65, 11.40, 0.432, 0.430, mat_red),
        (11.40, 12.60, 0.430, 0.340, mat_black),
        (12.60, 14.95, 0.340, 0.337, mat_red),
        (14.95, 17.30, 0.337, 0.335, mat_black),
        (17.30, 19.65, 0.335, 0.332, mat_red),
        (19.65, 22.00, 0.332, 0.330, mat_black),
        (22.00, 24.00, 0.280, 0.275, mat_red),
        (24.00, 26.00, 0.275, 0.270, mat_black),
        (26.00, 28.00, 0.270, 0.265, mat_red),
        (28.00, height, 0.265, 0.260, mat_black),
    ]
    for bi, (bz0, bz1, r1, r2, bmat) in enumerate(pole_bands):
        add_cylinder(f"{name}_Pole_Band_{bi:02d}", (0.0, 0.0, (bz0 + bz1) * 0.5), r1, bz1 - bz0, bmat, segments=16, radius2=r2, parent=parent, collection=collection)
    add_cylinder(f"{name}_Pole_Flange", (0.0, 0.0, 22.00), 0.37, 0.22, mat_black, segments=16, parent=parent, collection=collection)

    # Escada metálica externa no lado da rua (+Y) desde a base até a plataforma ampliada (NoCollide para subida fluida)
    lad_y = 0.54
    cage_z = height - 0.45
    lad_z0, lad_z1 = 0.42, cage_z + 1.05
    for sx in (-0.23, 0.23):
        add_cylinder(f"NoCollide_{name}_LadRail_{sx:+.2f}", (sx, lad_y, (lad_z0 + lad_z1) * 0.5), 0.022, lad_z1 - lad_z0, mat_dark, segments=8, parent=parent, collection=collection)
    for rz in np.arange(0.58, cage_z + 0.04, 0.38):
        add_cylinder(f"NoCollide_{name}_LadRung_{rz:.2f}", (0.0, lad_y, float(rz)), 0.015, 0.48, mat_dark, segments=6, rot=(0.0, math.pi * 0.5, 0.0), parent=parent, collection=collection)
    for bz in np.arange(2.00, cage_z - 0.20, 3.00):
        for sx in (-0.23, 0.23):
            add_box(f"NoCollide_{name}_LadBracket_{bz:.0f}_{sx:+.2f}", (sx, lad_y * 0.5 + 0.12, float(bz)), (0.04, max(0.18, lad_y - 0.20), 0.05), mat_dark, parent=parent, collection=collection)

    # Passarela / plataforma ampliada de manutenção atrás dos refletores (+Y, cabe o avatar com folga!)
    deck_w, deck_d, deck_cy = 2.80, 2.45, 1.545  # x in [-1.40..+1.40], y in [0.32..2.77]
    add_box(f"{name}_CageDeck", (0.0, deck_cy, cage_z), (deck_w, deck_d, 0.08), mat_dark, parent=parent, collection=collection)
    # Moldura visual da escotilha de chegada da escada
    add_box(f"NoCollide_{name}_HatchTrimL", (-0.42, 0.68, cage_z + 0.045), (0.05, 0.64, 0.02), mat_red, parent=parent, collection=collection)
    add_box(f"NoCollide_{name}_HatchTrimR", (0.42, 0.68, cage_z + 0.045), (0.05, 0.64, 0.02), mat_red, parent=parent, collection=collection)
    add_box(f"NoCollide_{name}_HatchTrimB", (0.0, 0.98, cage_z + 0.045), (0.89, 0.05, 0.02), mat_red, parent=parent, collection=collection)
    strut_dy, strut_dz = 2.16, 1.31
    strut_len = math.hypot(strut_dy, strut_dz)
    strut_ang = math.atan2(strut_dz, strut_dy)
    for sx in (-1.00, 1.00):
        add_box(f"{name}_CageStrut_{sx:+.2f}", (sx, 0.24 + strut_dy * 0.5, cage_z - 0.04 - strut_dz * 0.5), (0.08, strut_len, 0.08), mat_red, rot_x=strut_ang, parent=parent, collection=collection)

    rail_h = 1.12
    x_r, y_f, y_b = 1.34, 0.36, 2.71
    post_pts = (
        (-x_r, y_f), (-0.48, y_f), (0.48, y_f), (x_r, y_f),
        (-x_r, 1.54), (x_r, 1.54),
        (-x_r, y_b), (0.0, y_b), (x_r, y_b),
    )
    for cx_p, cy_p in post_pts:
        add_cylinder(f"{name}_CagePost_{cx_p:+.2f}_{cy_p:.2f}", (cx_p, cy_p, cage_z + rail_h * 0.5), 0.024, rail_h, mat_red, segments=6, parent=parent, collection=collection)
    for rz_off, tag_h in ((rail_h, "Top"), (rail_h * 0.50, "Mid")):
        rz_abs = cage_z + rz_off
        add_cylinder(f"{name}_Cage{tag_h}Back", (0.0, y_b, rz_abs), 0.022, x_r * 2.0, mat_red, segments=6, rot=(0.0, math.pi * 0.5, 0.0), parent=parent, collection=collection)
        for sx in (-x_r, x_r):
            add_cylinder(f"{name}_Cage{tag_h}Side_{sx:+.2f}", (sx, (y_f + y_b) * 0.5, rz_abs), 0.022, y_b - y_f, mat_red, segments=6, rot=(math.pi * 0.5, 0.0, 0.0), parent=parent, collection=collection)
        for fx0, fx1, ftag in ((-x_r, -0.48, "L"), (0.48, x_r, "R")):
            add_cylinder(f"{name}_Cage{tag_h}Front_{ftag}", ((fx0 + fx1) * 0.5, y_f, rz_abs), 0.022, fx1 - fx0, mat_red, segments=6, rot=(0.0, math.pi * 0.5, 0.0), parent=parent, collection=collection)

    # Cabeça inclinada 22° para o campo com quadro aberto + 16 refletores individuais em 4 linhas × 4 colunas
    head = bpy.data.objects.new(f"{name}_HeadPivot", None)
    (collection or bpy.context.scene.collection).objects.link(head)
    head.location = Vector((0.0, -0.24, height + 2.05))
    head.rotation_euler = Euler((math.radians(22.0), 0.0, 0.0), "XYZ")
    head.parent = parent

    add_open_reflector_rack_4x4(name, head, mats, mat_red, mat_crossbar_alt=mat_black, collection=collection)
    return parent


# ---------------------------------------------------------------------------
# Terrain, Canal do Pepino, Precast East Wall & Wooden Footbridge
# ---------------------------------------------------------------------------

def add_precast_wall_segment(p0, p1, height, mat_panel, mat_post, col, name="PrecastWall"):
    """Tall modular precast concrete slab wall with vertical H-posts (verified on R. Xavier Ferreira!)."""
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    length = math.hypot(dx, dy)
    if length < 0.5:
        return
    yaw = math.atan2(dy, dx)
    ux, uy = dx / length, dy / length
    cx, cy = (p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5
    add_box(f"{name}_Slabs", (cx, cy, height * 0.5), (length, 0.20, height), mat_panel, rot_z=yaw, collection=col, uv_scale=0.35)
    # Concrete H-posts every 3.0m
    n_posts = max(2, int(length / 3.0) + 1)
    for k in range(n_posts):
        d = (k / (n_posts - 1)) * length
        add_box(f"{name}_Post_{k}", (p0[0] + ux * d, p0[1] + uy * d, height * 0.5 + 0.05), (0.24, 0.34, height + 0.10), mat_post, rot_z=yaw, collection=col)


def add_chemical_toilet_unit(tag, world_xy, z_floor, facing_dir, body_mat, sign_mat, mats, col):
    """Walkable hollow portable chemical toilet (interior toilet bowl + toilet paper roll, open doorway for interactive JS door)."""
    nx_f, ny_f = facing_dir
    yaw = math.atan2(nx_f, -ny_f)
    parent = bpy.data.objects.new(tag, None)
    col.objects.link(parent)
    parent.location = Vector((world_xy[0], world_xy[1], z_floor))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")

    w, d, h_wall = 1.24, 1.42, 2.08
    wt = 0.06
    door_w, door_h = 0.94, 1.94
    y_f = -d * 0.5

    # 1. Floor pad (0..0.04m local -> flush walkable entrance) + 4 decorative corner skids
    add_box(f"{tag}_Floor", (0.0, 0.0, 0.02), (w - 0.04, d - 0.04, 0.04), mats["concrete_dark"], parent=parent, collection=col)
    for sx in (-0.54, 0.54):
        for sy in (-0.62, 0.62):
            add_box(f"NoCollide_{tag}_Foot_{sx:+.2f}_{sy:+.2f}", (sx, sy, 0.015), (0.12, 0.12, 0.03), mats["black"], parent=parent, collection=col)

    # 2. Hollow outer shell: back wall, left/right side walls, front jamb piers + header (leaves 0.94x1.94m clear doorway!)
    add_box(f"{tag}_WallBack", (0.0, d * 0.5 - wt * 0.5, h_wall * 0.5), (w, wt, h_wall), body_mat, parent=parent, collection=col)
    for sx_s in (-1.0, 1.0):
        add_box(f"{tag}_WallSide_{sx_s:+.0f}", (sx_s * (w * 0.5 - wt * 0.5), 0.0, h_wall * 0.5), (wt, d, h_wall), body_mat, parent=parent, collection=col)
        # Front pier flanking the 0.94m clear doorway (x in ±[0.47 .. 0.62])
        add_box(f"{tag}_FrontPier_{sx_s:+.0f}", (sx_s * (door_w * 0.5 + 0.075), y_f + wt * 0.5, h_wall * 0.5), (0.15, wt, h_wall), body_mat, parent=parent, collection=col)
        add_box(f"NoCollide_{tag}_CornerB_{sx_s:+.0f}", (sx_s * (w * 0.5 - 0.045), d * 0.5 - 0.045, h_wall * 0.5), (0.11, 0.11, h_wall), body_mat, parent=parent, collection=col)
        add_box(f"NoCollide_{tag}_CornerF_{sx_s:+.0f}", (sx_s * (w * 0.5 - 0.045), y_f + 0.045, h_wall * 0.5), (0.11, 0.11, h_wall), body_mat, parent=parent, collection=col)
        # Side-wall recessed geometric ribs
        sx_w = sx_s * (w * 0.5 + 0.004)
        for zr in (0.62, 1.56):
            add_box(f"NoCollide_{tag}_SideRibH_{sx_s:+.0f}_{zr:.2f}", (sx_w, 0.0, zr), (0.024, d - 0.32, 0.042), body_mat, parent=parent, collection=col)
        add_box(f"NoCollide_{tag}_SideRibD1_{sx_s:+.0f}", (sx_w, 0.0, 1.09), (0.024, 0.042, 0.94), body_mat, rot_x=math.radians(40.0), parent=parent, collection=col)
        add_box(f"NoCollide_{tag}_SideRibD2_{sx_s:+.0f}", (sx_w, 0.0, 1.09), (0.024, 0.042, 0.94), body_mat, rot_x=-math.radians(40.0), parent=parent, collection=col)

    add_box(f"{tag}_FrontHeader", (0.0, y_f + wt * 0.5, (door_h + h_wall) * 0.5), (door_w, wt, h_wall - door_h), body_mat, parent=parent, collection=col)

    # 3. Silver/aluminum arched door perimeter trim + thin threshold + right gender pictogram plaque
    for sx_f in (-door_w * 0.5, door_w * 0.5):
        add_box(f"NoCollide_{tag}_DoorTrimV_{sx_f:+.2f}", (sx_f, y_f - 0.010, 0.94), (0.036, 0.026, 1.76), mats["aluminum"], parent=parent, collection=col)
    add_box(f"NoCollide_{tag}_DoorTrimB", (0.0, y_f - 0.010, 0.046), (door_w + 0.04, 0.026, 0.024), mats["aluminum"], parent=parent, collection=col)
    arch_pts = [(-0.47, 1.81), (-0.38, 1.94), (-0.19, 2.00), (0.19, 2.00), (0.38, 1.94), (0.47, 1.81)]
    for ai in range(len(arch_pts) - 1):
        ax0, az0 = arch_pts[ai]
        ax1, az1 = arch_pts[ai + 1]
        seg_l = math.hypot(ax1 - ax0, az1 - az0) + 0.02
        tilt = math.atan2(az1 - az0, ax1 - ax0)
        add_box(f"NoCollide_{tag}_DoorTrimArch_{ai}", ((ax0 + ax1) * 0.5, y_f - 0.010, (az0 + az1) * 0.5), (seg_l, 0.026, 0.036), mats["aluminum"], rot_y=-tilt, parent=parent, collection=col)
    add_plaque_box(f"NoCollide_{tag}_GenderSign", (0.545, y_f - 0.016, 1.46), 0.11, 0.016, 0.24, sign_mat, parent=parent, collection=col)

    # 4. Translucent off-white barrel-vault domed roof above 2.08m headroom
    add_box(f"{tag}_RoofEave", (0.0, 0.0, h_wall + 0.022), (w + 0.07, d + 0.07, 0.045), mats["toilet_roof"], parent=parent, collection=col)
    add_box(f"NoCollide_{tag}_RoofTier1", (0.0, 0.0, h_wall + 0.072), (w - 0.08, d + 0.02, 0.065), mats["toilet_roof"], parent=parent, collection=col)
    add_box(f"NoCollide_{tag}_RoofTier2", (0.0, 0.0, h_wall + 0.122), (w - 0.34, d - 0.02, 0.055), mats["toilet_roof"], parent=parent, collection=col)
    add_box(f"NoCollide_{tag}_RoofCrown", (0.0, 0.0, h_wall + 0.165), (w - 0.64, d - 0.06, 0.04), mats["toilet_roof"], parent=parent, collection=col)

    # 5. Privada de tanque inteiriço ocupando toda a largura interna (parede a parede) SEM tampa (assento aberto vazado) + duto
    add_box(f"NoCollide_{tag}_ToiletTank", (0.0, 0.42, 0.22), (w - 2 * wt + 0.02, 0.48, 0.44), mats["concrete_dark"], parent=parent, collection=col)
    # Borda elevada e abertura oval escura sem tampa no centro da caixa inteiriça
    add_cylinder(f"NoCollide_{tag}_ToiletRimBase", (0.0, 0.40, 0.445), 0.195, 0.035, mats["concrete_dark"], segments=16, parent=parent, collection=col)
    add_cylinder(f"NoCollide_{tag}_ToiletPit", (0.0, 0.40, 0.456), 0.125, 0.030, mats["black"], segments=16, parent=parent, collection=col)
    # Anel branco do assento sanitário (oca em volta do furo escuro, sem tampa superior nem traseira!)
    for s_i in range(12):
        a0 = (s_i / 12.0) * math.pi * 2.0
        a1 = ((s_i + 1) / 12.0) * math.pi * 2.0
        am = (a0 + a1) * 0.5
        rx_s, ry_s = 0.155, 0.180
        sx_r = math.cos(am) * rx_s
        sy_r = 0.40 + math.sin(am) * ry_s
        seg_l = math.hypot((math.cos(a1) - math.cos(a0)) * rx_s, (math.sin(a1) - math.sin(a0)) * ry_s) + 0.012
        add_box(f"NoCollide_{tag}_SeatSeg_{s_i:02d}", (sx_r, sy_r, 0.468), (seg_l, 0.048, 0.022), mats["white"], rot_z=am + math.pi * 0.5, parent=parent, collection=col)
    add_cylinder(f"NoCollide_{tag}_VentPipe", (0.42, 0.56, 1.24), 0.040, 2.38, mats["black"], segments=8, parent=parent, collection=col)

    # Suporte e rolo de papel higiênico na parede direita ao lado da privada
    tp_x, tp_y, tp_z = 0.505, 0.24, 0.78
    add_box(f"NoCollide_{tag}_TPHolder", (0.555, tp_y, tp_z + 0.03), (0.025, 0.16, 0.12), mats["black"], parent=parent, collection=col)
    add_cylinder(f"NoCollide_{tag}_TPRoll", (tp_x, tp_y, tp_z), 0.060, 0.12, mats["white"], segments=14, rot=(math.pi * 0.5, 0.0, 0.0), parent=parent, collection=col)
    add_cylinder(f"NoCollide_{tag}_TPCore", (tp_x, tp_y, tp_z), 0.020, 0.126, mats["wood_timber"], segments=10, rot=(math.pi * 0.5, 0.0, 0.0), parent=parent, collection=col)
    add_box(f"NoCollide_{tag}_TPSheet", (tp_x - 0.056, tp_y, tp_z - 0.095), (0.008, 0.11, 0.18), mats["white"], parent=parent, collection=col)
    return parent


def build_terrain_and_canal(mats, col):
    """
    Urban Pelotas ground starting sharply at the West map cut line (u >= WEST_CUT_U = -89.2),
    recessed Canal do Pepino with concrete walls + green grassy banks + wooden footbridge,
    East unpaved wedge lot + modular precast concrete wall, and SE vacant grassy corner lot.
    """
    mesh = bpy.data.meshes.new("Terrain_Baixada_Heightfield")
    obj = bpy.data.objects.new("Terrain_Baixada_Heightfield", mesh)
    col.objects.link(obj)
    bm = bmesh.new()

    WEST_CUT_U = -89.2
    _p_sw = (-89.2, -171.300)
    _p_se = (225.219, -164.564)
    _p_ne = (86.752, 170.596)
    _p_nw = (-89.2, 166.200)
    nu, nv = 82, 102
    verts_grid = [[None] * nu for _ in range(nv)]

    for iv in range(nv):
        tv = iv / (nv - 1)
        for iu in range(nu):
            su = iu / (nu - 1)
            lu = (1.0 - su) * (1.0 - tv) * _p_sw[0] + su * (1.0 - tv) * _p_se[0] + su * tv * _p_ne[0] + (1.0 - su) * tv * _p_nw[0]
            lv = (1.0 - su) * (1.0 - tv) * _p_sw[1] + su * (1.0 - tv) * _p_se[1] + su * tv * _p_ne[1] + (1.0 - su) * tv * _p_nw[1]
            x, y = local_to_world(float(lu), float(lv))
            d_canal = dist_point_to_polyline(x, y, CANAL_POLYLINE)
            z_base = -0.14 + sample_dem_micro_relief(x, y)
            if d_canal < 3.6:
                z = -1.95
            elif d_canal < 8.5:
                t = (d_canal - 3.6) / 4.9
                z = -1.95 * (1.0 - t) + z_base * t
            else:
                z = z_base
            verts_grid[iv][iu] = bm.verts.new((x, y, float(z)))

    for iv in range(nv - 1):
        for iu in range(nu - 1):
            quad_vs = (verts_grid[iv][iu], verts_grid[iv][iu + 1], verts_grid[iv + 1][iu + 1], verts_grid[iv + 1][iu])
            quad_uvs = [world_to_local(v.co.x, v.co.y) for v in quad_vs]
            qs_y = [p[0] for p in quad_uvs]
            qs_x = [-p[1] for p in quad_uvs]
            if max(qs_y) >= -50.0 and min(qs_y) <= -35.5 and max(qs_x) >= 5.0 and min(qs_x) <= 10.5:
                continue
            bm.faces.new(quad_vs)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    # Urban Pelotas ground color (warm muted grey-earth/concrete, NOT suburban bright green!)
    obj.data.materials.append(mats["urban_ground"])

    # Canal wooden footbridge before/left of Portão 11 over Canal do Pepino (walls & grass banks built clipped to streets in build_canal_median_banks!)
    fb_x, fb_y = 107.7, -59.9
    fb_yaw = math.radians(-3.8)
    cf, sf = math.cos(fb_yaw), math.sin(fb_yaw)
    add_box("Canal_WoodBridge_Deck", (fb_x, fb_y, 0.10), (10.5, 2.2, 0.18), mats["wood_timber"], rot_z=fb_yaw, collection=col)
    for side in (-1.0, 1.0):
        ra_x, ra_y = fb_x + (-5.1 * cf - (side * 1.02) * sf), fb_y + (-5.1 * sf + (side * 1.02) * cf)
        rb_x, rb_y = fb_x + (+5.1 * cf - (side * 1.02) * sf), fb_y + (+5.1 * sf + (side * 1.02) * cf)
        add_sloped_railing(f"Canal_WoodBridge_Rail_{side:+.0f}", (ra_x, ra_y, 0.18), (rb_x, rb_y, 0.18), mats["wood_timber"], height=1.05, post_spacing=1.7, collection=col)

    # Green grassy park wedge NE of Av. Olavo Afonso Alves (clipped cleanly to North & East cuts!)
    add_polygon_prism("NE_Park_Grass", [(121.5, 123.9), (139.0, 125.1), (125.32, 135.95)], -0.17, -0.03, mats["ground_grass"], collection=col)

    # SE corner & South block lots (694 club yard + cadastral parcels 662..4) are built cleanly by build_south_cadastre_lots()

    # East Unpaved Grass/Dirt Wedge Lot + NE Visitor Yard (Ponto 2) + Xavabanda Yard (Ponto 3) — mesma cor dirt_lot em toda a área!
    wedge_pts = [local_to_world(54.0, 56.0), (71.1, 88.0), (79.940, -71.308), (33.630, -67.480)]
    add_polygon_prism("East_Unpaved_WedgeLot", wedge_pts, -0.18, -0.04, mats["dirt_lot"], collection=col)
    add_polygon_prism(
        "North_Visitor_DirtLot",
        [local_to_world(-1.0, 71.8), local_to_world(39.0, 56.5), local_to_world(54.0, 56.0), (71.1, 88.0)],
        -0.18,
        -0.04,
        mats["dirt_lot"],
        collection=col,
    )
    add_polygon_prism(
        "Xavabanda_Yard_DirtLot",
        [local_to_world(-1.0, 106.5), local_to_world(-1.0, 71.8), (71.1, 88.0)],
        -0.18,
        -0.04,
        mats["dirt_lot"],
        collection=col,
    )
    add_polygon_prism("JSS_North_GrassVerge", [(33.28, -71.73), (80.18, -75.61), (79.940, -71.308), (33.630, -67.480)], -0.17, 0.045, mats["ground_grass"], collection=col)
    # Frente Leste na Av. JK: Xavabanda (d=1.2..13.2) + fechamento lateral (13.2..18.7) + muro limite interno (v=89.5) + Portão 8 (d=26.0) + Portão 10 (d=41.0) + Portão 11 (d=125.0)
    p_ew0, p_ew1 = (71.1, 88.0), (80.2, -76.0)
    ew_dx, ew_dy = p_ew1[0] - p_ew0[0], p_ew1[1] - p_ew0[1]
    ew_len = math.hypot(ew_dx, ew_dy)
    ew_ux, ew_uy = ew_dx / ew_len, ew_dy / ew_len
    ew_nx, ew_ny = -ew_uy, ew_ux
    ew_yaw = math.atan2(ew_dy, ew_dx)

    # Casa Xavabanda alinhada exatamente ao ângulo da calçada da Av. JK (d=0.3..13.2) e às divisas do terreno (Posto RodOil / muro do estádio)
    xav_d0, xav_d1, xav_depth, xav_h = 0.3, 13.2, 12.5, 4.65
    xav_len = xav_d1 - xav_d0
    xav_d = (xav_d0 + xav_d1) * 0.5
    xav_ne = (p_ew0[0] + ew_ux * xav_d0, p_ew0[1] + ew_uy * xav_d0)
    xav_se = (p_ew0[0] + ew_ux * xav_d1, p_ew0[1] + ew_uy * xav_d1)
    _xav_une, _xav_vne = world_to_local(*xav_ne)
    _xav_use, _xav_vse = world_to_local(*xav_se)
    xav_nw = local_to_world(_xav_une - xav_depth, _xav_vne)
    xav_sw = local_to_world(_xav_use - xav_depth, _xav_vse)
    xav_poly = [xav_sw, xav_se, xav_ne, xav_nw]
    add_polygon_prism("Xavabanda_Body", xav_poly, 0.0, xav_h, mats["apt_dark"], collection=col)
    add_polygon_prism("Xavabanda_RoofCap", xav_poly, xav_h, xav_h + 0.14, mats["black"], collection=col)

    xav_fx = p_ew0[0] + ew_ux * xav_d
    xav_fy = p_ew0[1] + ew_uy * xav_d
    xav_parent = bpy.data.objects.new("Xavabanda_Facade", None)
    col.objects.link(xav_parent)
    xav_parent.location = Vector((xav_fx, xav_fy, 0.0))
    xav_parent.rotation_euler = Euler((0.0, 0.0, ew_yaw), "XYZ")
    add_box("Xavabanda_Apron", (0.0, 0.25, 0.065), (xav_len + 0.4, 0.80, 0.17), mats["sidewalk"], parent=xav_parent, collection=col)
    # Faixa superior em listras verticais pretas e claras + letreiro "XAVABANDA"
    n_xav_stripes = 26
    sw_xav = xav_len / n_xav_stripes
    for si in range(n_xav_stripes):
        sx = -xav_len * 0.5 + (si + 0.5) * sw_xav
        s_mat = mats["black"] if (si % 2 == 0) else mats["concrete"]
        add_box(f"Xavabanda_Stripe_{si:02d}", (sx, 0.02, 3.85), (sw_xav + 0.005, 0.05, 1.56), s_mat, parent=xav_parent, collection=col)
    add_3d_text(
        "Xavabanda_Text",
        "XAVABANDA",
        (0.0, 0.11, 3.85),
        (math.pi / 2.0, 0.0, math.pi),
        1.10,
        mats["white"],
        extrude=0.04,
        target_width=9.6,
        target_height=1.10,
        outline_mat=mats["black"],
        outline_offset=0.035,
        parent=xav_parent,
        collection=col,
    )
    # Friso horizontal separando a marquise listrada da parede inferior + pilastras verticais reais (Street View)
    add_box("Xavabanda_MarqueeCornice", (0.0, 0.05, 3.07), (xav_len + 0.06, 0.12, 0.09), mats["concrete_dark"], parent=xav_parent, collection=col)
    for p_idx, px_pil in enumerate((6.35, 3.25, -2.54, -5.06, -6.35)):
        add_box(f"Xavabanda_Pilaster_{p_idx}", (px_pil, 0.025, 1.53), (0.18, 0.06, 3.04), mats["concrete_dark"], parent=xav_parent, collection=col)

    # Porta de aço de enrolar vermelha realista com guias metálicas, lâminas horizontais, fechaduras e soleira
    xd_x, xd_w, xd_z0, xd_z1 = -3.80, 2.20, 0.08, 2.48
    xd_h = xd_z1 - xd_z0
    xd_zc = (xd_z0 + xd_z1) * 0.5
    add_box("Xavabanda_DoorSill", (xd_x, 0.07, 0.045), (xd_w + 0.24, 0.18, 0.09), mats["concrete_weathered"], parent=xav_parent, collection=col)
    add_box("Xavabanda_DoorGuideL", (xd_x - xd_w * 0.5 - 0.04, 0.055, xd_zc), (0.08, 0.13, xd_h + 0.04), mats["steel_dark"], parent=xav_parent, collection=col)
    add_box("Xavabanda_DoorGuideR", (xd_x + xd_w * 0.5 + 0.04, 0.055, xd_zc), (0.08, 0.13, xd_h + 0.04), mats["steel_dark"], parent=xav_parent, collection=col)
    add_box("Xavabanda_DoorHood", (xd_x, 0.075, xd_z1 + 0.04), (xd_w + 0.18, 0.17, 0.10), mats["steel_dark"], parent=xav_parent, collection=col)
    add_box("Xavabanda_DoorBack", (xd_x, 0.025, xd_zc), (xd_w, 0.04, xd_h), mats["red_coral_deck"], parent=xav_parent, collection=col)
    n_slats = 20
    slat_h = (xd_h - 0.10) / n_slats
    for si in range(n_slats):
        sz = xd_z0 + 0.09 + (si + 0.5) * slat_h
        add_box(f"Xavabanda_DoorSlat_{si:02d}", (xd_x, 0.048, sz), (xd_w - 0.02, 0.032, slat_h * 0.72), mats["red_brasil"], parent=xav_parent, collection=col)
    add_box("Xavabanda_DoorBotBar", (xd_x, 0.055, xd_z0 + 0.045), (xd_w + 0.02, 0.06, 0.09), mats["steel_dark"], parent=xav_parent, collection=col)
    for lx_off in (-0.52, 0.52):
        add_box(f"Xavabanda_DoorLock_{lx_off:+.1f}", (xd_x + lx_off, 0.075, xd_z0 + 0.16), (0.08, 0.04, 0.12), mats["aluminum"], parent=xav_parent, collection=col)

    # Janelas horizontais em esquadria metálica com vidro escuro recuado, travessas e peitoril (Street View!)
    def add_xav_window(tag, wx, wz, w_win, h_win, n_cols, n_rows=2):
        ft = 0.05
        add_box(f"{tag}_Sill", (wx, 0.065, wz - h_win * 0.5 - 0.03), (w_win + 0.14, 0.14, 0.055), mats["concrete_weathered"], parent=xav_parent, collection=col)
        add_box(f"{tag}_Glass", (wx, 0.025, wz), (w_win - ft * 1.4, 0.04, h_win - ft * 1.4), mats["glass_dark"], parent=xav_parent, collection=col)
        add_box(f"{tag}_FrameT", (wx, 0.055, wz + h_win * 0.5 - ft * 0.5), (w_win, 0.09, ft), mats["steel_dark"], parent=xav_parent, collection=col)
        add_box(f"{tag}_FrameB", (wx, 0.055, wz - h_win * 0.5 + ft * 0.5), (w_win, 0.09, ft), mats["steel_dark"], parent=xav_parent, collection=col)
        add_box(f"{tag}_FrameL", (wx - w_win * 0.5 + ft * 0.5, 0.055, wz), (ft, 0.09, h_win), mats["steel_dark"], parent=xav_parent, collection=col)
        add_box(f"{tag}_FrameR", (wx + w_win * 0.5 - ft * 0.5, 0.055, wz), (ft, 0.09, h_win), mats["steel_dark"], parent=xav_parent, collection=col)
        for ci in range(1, n_cols):
            mx = wx - w_win * 0.5 + ci * (w_win / n_cols)
            add_box(f"{tag}_Mullion_{ci}", (mx, 0.052, wz), (0.035, 0.075, h_win - ft * 1.6), mats["steel_dark"], parent=xav_parent, collection=col)
        for ri in range(1, n_rows):
            mz = wz - h_win * 0.5 + ri * (h_win / n_rows)
            add_box(f"{tag}_Transom_{ri}", (wx, 0.050, mz), (w_win - ft * 1.6, 0.07, 0.030), mats["aluminum"], parent=xav_parent, collection=col)

    add_xav_window("Xavabanda_WinL", 0.45, 2.74, 4.10, 0.50, 5, 2)
    add_xav_window("Xavabanda_WinR", -3.80, 2.80, 2.28, 0.44, 4, 2)
    add_xav_window("Xavabanda_WinFarL", 4.85, 2.48, 1.16, 0.54, 2, 2)
    # Caixa de energia / arandela à direita da porta (detalhe fachada real)
    add_box("Xavabanda_MeterBox", (-5.65, 0.05, 1.65), (0.34, 0.09, 0.46), mats["steel_dark"], parent=xav_parent, collection=col)
    # Fechamento sul até o muro limite do estádio (d=13.2..18.7)
    add_precast_wall_segment(xav_se, (p_ew0[0] + ew_ux * 18.7, p_ew0[1] + ew_uy * 18.7), 2.85, mats["metal_roof"], mats["concrete_weathered"], col, "Xavabanda_YardFence")

    # Muro interno marcando o limite norte do estádio (do lado direito do Portão 8, d=18.7 -> u=-1.0 no Pódio Norte)
    p_lim_e = (p_ew0[0] + ew_ux * 18.7, p_ew0[1] + ew_uy * 18.7)
    p_lim_w = local_to_world(-1.0, 89.50)
    add_precast_wall_segment(p_lim_w, p_lim_e, 2.85, mats["precast_wall"], mats["concrete_weathered"], col, "North_Visitor_BoundaryWall")

    # Trecho escuro do muro à direita do Portão 8 (d=18.7..24.3)
    g8_d, g8_hw = 26.0, 1.70
    g8_pn = (p_ew0[0] + ew_ux * (g8_d - g8_hw), p_ew0[1] + ew_uy * (g8_d - g8_hw))
    g8_ps = (p_ew0[0] + ew_ux * (g8_d + g8_hw), p_ew0[1] + ew_uy * (g8_d + g8_hw))
    g8_pc = (p_ew0[0] + ew_ux * g8_d, p_ew0[1] + ew_uy * g8_d)
    add_precast_wall_segment(p_lim_e, g8_pn, 2.85, mats["apt_dark"], mats["concrete_weathered"], col, "East_Gate8_DarkWallR")
    add_box("East_Gate8_PostN", (g8_pn[0], g8_pn[1], 1.56), (0.28, 0.34, 3.12), mats["concrete_weathered"], rot_z=ew_yaw, collection=col)
    add_box("East_Gate8_PostS", (g8_ps[0], g8_ps[1], 1.56), (0.28, 0.34, 3.12), mats["concrete_weathered"], rot_z=ew_yaw, collection=col)
    add_box("East_Gate8_Threshold", (g8_pc[0] + ew_nx * 0.12, g8_pc[1] + ew_ny * 0.12, -0.02), (g8_hw * 2.0 + 0.2, 1.80, 0.22), mats["dirt_lot"], rot_z=ew_yaw, collection=col)

    # Vãos restantes no muro Leste: Portão 10 (Ambulância em d=41.0m) e Portão 11 (d=125.0m)
    east_gates = [
        ("Gate10", 41.0, 2.90, mats["gate10_sign"]),
        ("Gate11", 125.0, 2.80, mats["gate11_sign"]),
    ]
    g_cursor = g8_d + g8_hw
    wall_seg_names = ["East_PrecastPerimeterWall_N", "East_PrecastPerimeterWall_Mid"]
    for idx_g, (gtag, gd, ghw, gsign_mat) in enumerate(east_gates):
        p_seg0 = (p_ew0[0] + ew_ux * g_cursor, p_ew0[1] + ew_uy * g_cursor)
        g_pn = (p_ew0[0] + ew_ux * (gd - ghw), p_ew0[1] + ew_uy * (gd - ghw))
        g_ps = (p_ew0[0] + ew_ux * (gd + ghw), p_ew0[1] + ew_uy * (gd + ghw))
        g_pc = (p_ew0[0] + ew_ux * gd, p_ew0[1] + ew_uy * gd)
        add_precast_wall_segment(p_seg0, g_pn, 2.85, mats["precast_wall"], mats["concrete_weathered"], col, wall_seg_names[idx_g])
        add_box(f"East_{gtag}_PostN", (g_pn[0], g_pn[1], 1.56), (0.30, 0.36, 3.12), mats["concrete_weathered"], rot_z=ew_yaw, collection=col)
        add_box(f"East_{gtag}_PostS", (g_ps[0], g_ps[1], 1.56), (0.30, 0.36, 3.12), mats["concrete_weathered"], rot_z=ew_yaw, collection=col)
        add_box(f"East_{gtag}_Threshold", (g_pc[0] + ew_nx * 0.12, g_pc[1] + ew_ny * 0.12, -0.02), (ghw * 2.0 + 0.2, 1.80, 0.22), mats["dirt_lot"], rot_z=ew_yaw, collection=col)
        sign_d = gd - ghw - 1.55
        sign_obj = add_plaque_box(
            f"East_{gtag}_Sign",
            (p_ew0[0] + ew_ux * sign_d + ew_nx * 0.115, p_ew0[1] + ew_uy * sign_d + ew_ny * 0.115, 1.92),
            0.92,
            0.04,
            0.92,
            gsign_mat,
            collection=col,
        )
        sign_obj.rotation_euler = Euler((0.0, 0.0, ew_yaw + math.pi), "XYZ")
        g_cursor = gd + ghw
    add_precast_wall_segment((p_ew0[0] + ew_ux * g_cursor, p_ew0[1] + ew_uy * g_cursor), (79.940, -71.308), 2.85, mats["precast_wall"], mats["concrete_weathered"], col, "East_PrecastPerimeterWall_S")
    add_precast_wall_segment((79.940, -71.308), (33.630, -67.480), 2.85, mats["precast_wall"], mats["concrete_weathered"], col, "East_PrecastPerimeterWall_South")
    # Muro pré-moldado isolando a entrada da ambulância (Curva Nordeste) e torcida visitante (Portões 8 e 10) da torcida local (Portão 11 / Arquibancada Leste)
    p_iso_w = (67.65, 38.62)  # Curva_Nordeste_BackCol_2 (quina direita do túnel da ambulância)
    p_iso_e = (p_ew0[0] + ew_ux * 45.2, p_ew0[1] + ew_uy * 45.2)  # logo ao sul do Portão 10 (Ambulância)
    add_precast_wall_segment(p_iso_w, p_iso_e, 2.85, mats["precast_wall"], mats["concrete_weathered"], col, "East_Visitor_SouthIsolationWall")

    # Grupos de banheiros químicos encostados no muro leste flanqueando o Portão 11 (3 vermelhos Feminino à esquerda + 3 pretos Masculino à direita)
    inward_wc = -1.20
    wc_groups = [
        ("Fem", (117.30, 118.75, 120.20), mats["toilet_red"], mats["toilet_sign_f"]),
        ("Masc", (129.80, 131.25, 132.70), mats["toilet_black"], mats["toilet_sign_m"]),
    ]
    for g_tag, d_list, body_m, sign_m in wc_groups:
        for ui, d_pos in enumerate(d_list):
            wx_wc = p_ew0[0] + ew_ux * d_pos + ew_nx * inward_wc
            wy_wc = p_ew0[1] + ew_uy * d_pos + ew_ny * inward_wc
            add_chemical_toilet_unit(f"Gate11_WC_{g_tag}_{ui}", (wx_wc, wy_wc), -0.04, (-ew_nx, -ew_ny), body_m, sign_m, mats, col)


# ---------------------------------------------------------------------------
# Real Pelotas Streets, Paralelepípedo, Ciclovia, Curbs & Concrete Utility Poles
# ---------------------------------------------------------------------------

def eval_point_to_road(px, py, poly):
    """Returns (euclidean_dist, signed_lateral_offset) from (px, py) to polyline poly."""
    best_d2 = 1e18
    best_lat = 0.0
    for i in range(len(poly) - 1):
        ax, ay = poly[i]
        bx, by = poly[i + 1]
        abx, aby = bx - ax, by - ay
        l2 = abx * abx + aby * aby
        if l2 < 1e-8:
            continue
        seg_l = math.sqrt(l2)
        ux, uy = abx / seg_l, aby / seg_l
        nx, ny = -uy, ux
        rx, ry = px - ax, py - ay
        s = rx * ux + ry * uy
        s_clamped = max(0.0, min(seg_l, s))
        cx, cy = ax + ux * s_clamped, ay + uy * s_clamped
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_lat = rx * nx + ry * ny
    return math.sqrt(best_d2), best_lat


def _polyline_miter_normals(pts):
    n = len(pts)
    seg_n = []
    for i in range(n - 1):
        dx = pts[i + 1][0] - pts[i][0]
        dy = pts[i + 1][1] - pts[i][1]
        seg_l = math.hypot(dx, dy)
        if seg_l < 1e-6:
            seg_n.append((0.0, 1.0))
        else:
            seg_n.append((-dy / seg_l, dx / seg_l))
    miters = []
    for k in range(n):
        if k == 0:
            miters.append(seg_n[0])
        elif k == n - 1:
            miters.append(seg_n[-1])
        else:
            nx0, ny0 = seg_n[k - 1]
            nx1, ny1 = seg_n[k]
            mx, my = nx0 + nx1, ny0 + ny1
            ml = math.hypot(mx, my)
            if ml < 1e-6:
                miters.append(seg_n[k])
            else:
                mx, my = mx / ml, my / ml
                dot = mx * nx1 + my * ny1
                scale = 1.0 / max(0.55, dot)
                miters.append((mx * scale, my * scale))
    return miters


def _road_spec_has_curb(r_spec, lat):
    return r_spec[6] if lat >= 0.0 else r_spec[7]


def point_in_other_road(px, py, self_name, all_roads, margin=0.35):
    """Returns True if world point (px, py) lies inside the asphalt corridor of another road."""
    for r_spec in all_roads:
        r_name, r_pts = r_spec[0], r_spec[1]
        if r_name == self_name:
            continue
        if len(r_spec) >= 6:
            hw_l, hw_r = r_spec[2], r_spec[3]
            is_real = r_spec[8] if len(r_spec) >= 9 else True
            if not is_real:
                continue
            d, lat = eval_point_to_road(px, py, r_pts)
            hw_s = hw_l if lat >= 0.0 else hw_r
            if d < (hw_s + margin):
                return True
        else:
            r_w = r_spec[2]
            if dist_point_to_polyline(px, py, r_pts) < (r_w * 0.5 + margin):
                return True
    return False


def _point_blocked_for_sidewalk(px, py, self_name, my_idx, all_roads):
    """Clip sidewalks cleanly out of any road's asphalt and earlier-priority sidewalks."""
    for r_idx, r_spec in enumerate(all_roads):
        r_name, r_pts, hw_l, hw_r, sw_l, sw_r, _, _, is_real = r_spec
        if r_name == self_name or not is_real:
            continue
        d, lat = eval_point_to_road(px, py, r_pts)
        hw_s = hw_l if lat >= 0.0 else hw_r
        sw_s = sw_l if lat >= 0.0 else sw_r
        if d < (hw_s - 0.02):
            return True
        if my_idx < 0 or r_idx < my_idx:
            if sw_s > 0.05 and d < (hw_s + sw_s - 0.02):
                return True
    return False


def _point_blocked_for_curb(px, py, self_name, my_idx, all_roads):
    """Clip curbs out of any other road's asphalt and earlier roads' curbs at corner overlaps."""
    for r_idx, r_spec in enumerate(all_roads):
        r_name, r_pts, hw_l, hw_r, _, _, has_cl, has_cr, is_real = r_spec
        if r_name == self_name or not is_real:
            continue
        d, lat = eval_point_to_road(px, py, r_pts)
        hw_s = hw_l if lat >= 0.0 else hw_r
        if d < (hw_s - 0.02):
            return True
        if (my_idx < 0 or r_idx < my_idx) and _road_spec_has_curb(r_spec, lat):
            if d < (hw_s + 0.23):
                return True
    return False


def _spawn_single_utility_pole(prefix, px, py, yaw, nx_v, ny_v, dir_s, with_transformer, mats, col):
    add_box(f"{prefix}_BaseW", (px, py, 1.35), (0.24, 0.24, 2.5), mats["white"], rot_z=yaw, collection=col)
    add_box(f"{prefix}_Shaft", (px, py, 5.75), (0.20, 0.20, 6.3), mats["concrete_weathered"], rot_z=yaw, collection=col)
    add_box(f"{prefix}_Crossarm", (px, py, 8.65), (0.14, 1.85, 0.14), mats["concrete_weathered"], rot_z=yaw, collection=col)
    arm_x = px + nx_v * (dir_s * 1.05)
    arm_y = py + ny_v * (dir_s * 1.05)
    add_box(f"{prefix}_LampArm", (arm_x, arm_y, 7.65), (2.1, 0.08, 0.08), mats["steel_dark"], rot_z=yaw + math.pi / 2.0, collection=col)
    add_box(f"{prefix}_LampBulb", (arm_x + nx_v * (dir_s * 0.85), arm_y + ny_v * (dir_s * 0.85), 7.55), (0.55, 0.24, 0.12), mats["lamp"], rot_z=yaw + math.pi / 2.0, collection=col)
    if with_transformer:
        add_box(f"{prefix}_Transformer", (px + nx_v * (dir_s * 0.42), py + ny_v * (dir_s * 0.42), 6.55), (0.65, 0.72, 0.95), mats["concrete"], rot_z=yaw, collection=col)


def _project_s_along_polyline(px, py, pts):
    cum = 0.0
    best_d2 = 1e18
    best_s = 0.0
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        if L2 < 1e-8:
            continue
        L = math.sqrt(L2)
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / L2))
        cx, cy = ax + t * dx, ay + t * dy
        d2 = (px - cx) ** 2 + (py - cy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_s = cum + t * L
        cum += L
    return best_s


def _add_curved_pole_arm(prefix, px, py, nx_v, ny_v, dir_s, yaw, profile_pts, r_start, r_end, head_off_z, head_size, bulb_size, mat_pole, mat_head, mat_bulb, col):
    """Builds a smooth curved metallic gooseneck luminaire arm plus LED head & glowing lens."""
    n_seg = len(profile_pts) - 1
    for i in range(n_seg):
        o0, z0 = profile_pts[i]
        o1, z1 = profile_pts[i + 1]
        p0 = Vector((px + nx_v * (dir_s * o0), py + ny_v * (dir_s * o0), z0))
        p1 = Vector((px + nx_v * (dir_s * o1), py + ny_v * (dir_s * o1), z1))
        vec = p1 - p0
        seg_len = vec.length
        if seg_len < 1e-4:
            continue
        rot = tuple(Vector((0.0, 0.0, 1.0)).rotation_difference(vec.normalized()).to_euler("XYZ"))
        r0 = r_start + (r_end - r_start) * (i / n_seg)
        r1 = r_start + (r_end - r_start) * ((i + 1) / n_seg)
        add_cylinder(f"{prefix}_Seg_{i}", tuple((p0 + p1) * 0.5), r0, seg_len + 0.03, mat_pole, segments=8, rot=rot, radius2=r1, collection=col)
    ho, hz = head_off_z
    hx, hy = px + nx_v * (dir_s * ho), py + ny_v * (dir_s * ho)
    head_yaw = yaw + math.pi / 2.0
    add_box(f"{prefix}_Head", (hx, hy, hz), head_size, mat_head, rot_z=head_yaw, collection=col)
    add_box(f"{prefix}_Bulb", (hx, hy, hz - head_size[2] * 0.45), bulb_size, mat_bulb, rot_z=head_yaw, collection=col)


def _spawn_double_avenue_lamp_pole(prefix, px, py, yaw, nx_v, ny_v, dir_s, mats, col):
    """Galvanized curved double-arm LED avenue pole (tall arm over street + shorter lower arm over ciclovia & sidewalk)."""
    add_cylinder(f"{prefix}_Pole", (px, py, 2.85), 0.105, 5.70, mats["metal_roof"], segments=10, radius2=0.068, collection=col)
    _add_curved_pole_arm(
        f"{prefix}_Street", px, py, nx_v, ny_v, dir_s, yaw,
        [(0.0, 5.15), (0.22, 6.20), (0.60, 7.25), (1.12, 8.18), (1.74, 8.92), (2.38, 9.36)],
        0.042, 0.033, (2.66, 9.38), (0.70, 0.26, 0.08), (0.58, 0.20, 0.03),
        mats["metal_roof"], mats["steel_dark"], mats["lamp"], col,
    )
    _add_curved_pole_arm(
        f"{prefix}_Bike", px, py, nx_v, ny_v, dir_s, yaw,
        [(0.0, 4.75), (-0.18, 5.55), (-0.48, 6.25), (-0.88, 6.76), (-1.32, 7.04), (-1.62, 7.08)],
        0.038, 0.029, (-1.86, 7.06), (0.58, 0.22, 0.07), (0.48, 0.16, 0.03),
        mats["metal_roof"], mats["steel_dark"], mats["lamp"], col,
    )


def add_utility_pole_line(name, self_road_name, pts, side_offset, all_roads, mats, col, spacing=28.0, include_wires=True, avoid_pts=None, anchor_pts=None, pole_style="utility", skip_anchor_pts=None):
    """
    Authentic Pelotas concrete utility poles:
    - Continuous arc-length placement across bends + shared corner anchor poles at sidewalk intersections
    - Connects consecutive poles strictly along the sidewalk & across crossings (zero diagonal building cuts!)
    """
    cum = [0.0]
    segs = []
    for (ax, ay), (bx, by) in zip(pts, pts[1:]):
        dx, dy = bx - ax, by - ay
        seg_l = math.hypot(dx, dy)
        segs.append((ax, ay, seg_l, dx / max(1e-6, seg_l), dy / max(1e-6, seg_l), -dy / max(1e-6, seg_l), dx / max(1e-6, seg_l), math.atan2(dy, dx)))
        cum.append(cum[-1] + seg_l)
    total_len = cum[-1]
    if total_len < 10.0:
        return []

    dir_s = -1.0 if side_offset > 0 else 1.0
    anchors = []
    if anchor_pts:
        for ax, ay in anchor_pts:
            anchors.append((_project_s_along_polyline(ax, ay, pts), ax, ay))

    placed = []
    p_idx = 0
    s = 7.0
    while s <= total_len - 5.0:
        px = py = yaw = nx_v = ny_v = None
        for i, (ax, ay, seg_l, ux, uy, nx, ny, seg_yaw) in enumerate(segs):
            if seg_l >= 1e-4 and cum[i] <= s <= cum[i + 1] + 1e-6:
                d = s - cum[i]
                px = ax + ux * d + nx * side_offset
                py = ay + uy * d + ny * side_offset
                yaw = seg_yaw
                nx_v, ny_v = nx, ny
                break
        if px is None:
            s += 6.0
            continue

        blocked = point_in_other_road(px, py, self_road_name, all_roads, margin=2.2) or dist_point_to_polyline(px, py, CANAL_POLYLINE) < 6.0
        if not blocked and avoid_pts:
            blocked = any(math.hypot(px - bx, py - by) < 3.6 for bx, by in avoid_pts)
        if not blocked and (anchors or skip_anchor_pts):
            all_excl = anchors + [(0.0, sx, sy) for sx, sy in (skip_anchor_pts or ())]
            blocked = any(math.hypot(px - ax, py - ay) < 13.0 for _, ax, ay in all_excl)
        if not blocked and placed:
            if math.hypot(px - placed[-1][1], py - placed[-1][2]) < 11.0:
                blocked = True
        if blocked:
            s += 5.0
            continue

        if pole_style == "double_avenue_lamp":
            _spawn_double_avenue_lamp_pole(f"{name}_{p_idx}", px, py, yaw, nx_v, ny_v, dir_s, mats, col)
        else:
            _spawn_single_utility_pole(f"{name}_{p_idx}", px, py, yaw, nx_v, ny_v, dir_s, (p_idx % 3 == 1), mats, col)
        placed.append((s, px, py))
        p_idx += 1
        s += spacing

    for s_anc, ax, ay in anchors:
        placed.append((s_anc, ax, ay))
    placed.sort(key=lambda item: item[0])
    pole_tops = [(px, py, 8.55) for _, px, py in placed]

    if include_wires and len(pole_tops) >= 2:
        for k in range(len(pole_tops) - 1):
            x0, y0, _ = pole_tops[k]
            x1, y1, _ = pole_tops[k + 1]
            span = math.hypot(x1 - x0, y1 - y0)
            if 4.0 < span < 78.0:
                wyaw = math.atan2(y1 - y0, x1 - x0)
                mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                for wz in (8.60, 7.90):
                    add_box(f"NoCollide_{name}_Wire_{k}_{wz:.1f}", (mx, my, wz), (span, 0.035, 0.035), mats["black"], rot_z=wyaw, collection=col)
    return pole_tops


def connect_street_pole_networks(poles_by_road, intersections, mats, col):
    """Spans overhead power wires across street intersections to link every street's pole grid."""
    linked_pairs = set()
    for link_idx, (road_a, road_b, (ix, iy)) in enumerate(intersections):
        pa_list = poles_by_road.get(road_a)
        pb_list = poles_by_road.get(road_b)
        if not pa_list or not pb_list:
            continue
        pa = min(pa_list, key=lambda p: math.hypot(p[0] - ix, p[1] - iy))
        pb = min(pb_list, key=lambda p: math.hypot(p[0] - ix, p[1] - iy))
        span = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
        if not (4.0 < span < 65.0):
            continue
        pair_key = tuple(sorted(((round(pa[0], 1), round(pa[1], 1)), (round(pb[0], 1), round(pb[1], 1)))))
        if pair_key in linked_pairs:
            continue
        linked_pairs.add(pair_key)
        wyaw = math.atan2(pb[1] - pa[1], pb[0] - pa[0])
        mx, my = (pa[0] + pb[0]) * 0.5, (pa[1] + pb[1]) * 0.5
        for wz in (8.60, 7.90):
            add_box(f"NoCollide_LinkWire_{link_idx}_{wz:.1f}", (mx, my, wz), (span, 0.035, 0.035), mats["black"], rot_z=wyaw, collection=col)


def add_road_polyline(
    name, pts, width, mat_surface, mat_sidewalk, mat_line, col, all_roads,
    sidewalk_w=2.6, dashed=True, solid_center=False, is_canal_crossing=False,
    mat_curb_left=None, mat_curb_right=None, surface_uv=0.0, z_top_override=0.020,
    hw_right_override=None, sidewalk_left_w=None, sidewalk_right_w=None,
    sw_z_top=0.150, curb_z_top=0.162, skip_curb_fn=None,
    clip_surface_to_roads=False, surface_z_bot=None,
    mat_sidewalk_right=None, sw_z_top_right=None,
):
    """
    Intersection-clean road builder:
    - Mitered polyline vertices eliminate bend gaps & coplanar overlaps
    - Sub-0.25m beveled intersection clipping makes grey sidewalks & white curbs wrap corners flush
    - Uniform Z heights: all sidewalks Z=0.150, all white curbs Z=0.162 (zero vertical steps)
    """
    hw_l = width * 0.5
    hw_r = hw_right_override if hw_right_override is not None else hw_l
    sw_l = sidewalk_w if sidewalk_left_w is None else sidewalk_left_w
    sw_r = sidewalk_w if sidewalk_right_w is None else sidewalk_right_w
    miters = _polyline_miter_normals(pts)
    my_idx = next((idx for idx, r in enumerate(all_roads) if r[0] == name), -1)

    def pt_at_t(seg_i, t, lat_r):
        mx0, my0 = miters[seg_i]
        mx1, my1 = miters[seg_i + 1]
        p0x = pts[seg_i][0] + mx0 * lat_r
        p0y = pts[seg_i][1] + my0 * lat_r
        p1x = pts[seg_i + 1][0] + mx1 * lat_r
        p1y = pts[seg_i + 1][1] + my1 * lat_r
        return (p0x + (p1x - p0x) * t, p0y + (p1y - p0y) * t)

    def find_t_runs(seg_i, seg_len, r_in, r_out, r_mid, is_blocked_fn):
        n_slices = max(2, int(math.ceil(seg_len / 0.25)))
        dt = 1.0 / n_slices
        runs = []
        cur_start = None
        for k in range(n_slices):
            t0, t1 = k * dt, (k + 1) * dt
            tm = 0.5 * (t0 + t1)
            mx, my = pt_at_t(seg_i, tm, r_mid)
            if not is_blocked_fn(mx, my):
                if cur_start is None:
                    cur_start = t0
            else:
                if cur_start is not None:
                    runs.append((cur_start, t0))
                    cur_start = None
        if cur_start is not None:
            runs.append((cur_start, 1.0))

        # Refine each run's start & end separately along inner & outer edges for mitered corner alignment
        step_fine = 0.12 / max(1.0, seg_len)
        max_scan = min(0.45, 2.5 / max(1.0, seg_len))
        refined = []
        for ta, tb in runs:
            if (tb - ta) * seg_len < 0.35:
                continue

            def refine_edge(t_val, r_val, is_start):
                if (is_start and t_val <= 1e-4) or ((not is_start) and t_val >= 1.0 - 1e-4):
                    return t_val
                t_best = t_val
                if is_start:
                    # Walk backward while unblocked, or forward if blocked at inner/outer edge
                    px, py = pt_at_t(seg_i, t_best, r_val)
                    if not is_blocked_fn(px, py):
                        while t_best > max(0.0, t_val - max_scan):
                            t_try = max(0.0, t_best - step_fine)
                            tx, ty = pt_at_t(seg_i, t_try, r_val)
                            if is_blocked_fn(tx, ty) or t_try == t_best:
                                break
                            t_best = t_try
                    else:
                        while t_best < min(tb - step_fine, t_val + max_scan):
                            t_try = t_best + step_fine
                            tx, ty = pt_at_t(seg_i, t_try, r_val)
                            if not is_blocked_fn(tx, ty):
                                t_best = t_try
                                break
                            t_best = t_try
                else:
                    px, py = pt_at_t(seg_i, t_best, r_val)
                    if not is_blocked_fn(px, py):
                        while t_best < min(1.0, t_val + max_scan):
                            t_try = min(1.0, t_best + step_fine)
                            tx, ty = pt_at_t(seg_i, t_try, r_val)
                            if is_blocked_fn(tx, ty) or t_try == t_best:
                                break
                            t_best = t_try
                    else:
                        while t_best > max(ta + step_fine, t_val - max_scan):
                            t_try = t_best - step_fine
                            tx, ty = pt_at_t(seg_i, t_try, r_val)
                            if not is_blocked_fn(tx, ty):
                                t_best = t_try
                                break
                            t_best = t_try
                return t_best

            ta_in = refine_edge(ta, r_in, True)
            ta_out = refine_edge(ta, r_out, True)
            tb_in = refine_edge(tb, r_in, False)
            tb_out = refine_edge(tb, r_out, False)
            if max(tb_in - ta_in, tb_out - ta_out) * seg_len < 0.35:
                continue
            if tb_in < ta_in:
                ta_in = tb_in = 0.5 * (ta_in + tb_in)
            if tb_out < ta_out:
                ta_out = tb_out = 0.5 * (ta_out + tb_out)
            refined.append((ta_in, ta_out, tb_in, tb_out))
        return refined

    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 0.5:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        yaw = math.atan2(dy, dx)

        p0 = pt_at_t(i, 0.0, -hw_r)
        p1 = pt_at_t(i, 0.0, +hw_l)
        p2 = pt_at_t(i, 1.0, +hw_l)
        p3 = pt_at_t(i, 1.0, -hw_r)
        if i == 0:
            p0 = (p0[0] - ux * 0.6, p0[1] - uy * 0.6)
            p1 = (p1[0] - ux * 0.6, p1[1] - uy * 0.6)
        if i == len(pts) - 2:
            p2 = (p2[0] + ux * 0.6, p2[1] + uy * 0.6)
            p3 = (p3[0] + ux * 0.6, p3[1] + uy * 0.6)

        mid_x, mid_y = (ax + bx) * 0.5, (ay + by) * 0.5
        crosses_canal = is_canal_crossing and dist_point_to_polyline(mid_x, mid_y, CANAL_POLYLINE) < 16.0
        z_bot = surface_z_bot if surface_z_bot is not None else (-0.55 if crosses_canal else -0.22)
        z_top = z_top_override

        if clip_surface_to_roads:
            surf_runs = find_t_runs(
                i, seg_len, -hw_r, +hw_l, 0.0,
                lambda tx, ty: point_in_other_road(tx, ty, name, all_roads, margin=-0.02),
            )
            for r_idx, (ta_in, ta_out, tb_in, tb_out) in enumerate(surf_runs):
                add_quad_prism(
                    f"{name}_Surf_{i}_{r_idx}",
                    pt_at_t(i, ta_in, -hw_r),
                    pt_at_t(i, ta_out, +hw_l),
                    pt_at_t(i, tb_out, +hw_l),
                    pt_at_t(i, tb_in, -hw_r),
                    z_bot, z_top, mat_surface, collection=col, uv_scale=surface_uv,
                )
        else:
            add_quad_prism(f"{name}_Surf_{i}", p0, p1, p2, p3, z_bot, z_top, mat_surface, collection=col, uv_scale=surface_uv)

        # Mitered, intersection-clipped sidewalks (uniform Z=0.150) & white curbs (uniform Z=0.162)
        for side, curb_mat, s_w, hw_s in ((1.0, mat_curb_left, sw_l, hw_l), (-1.0, mat_curb_right, sw_r, hw_r)):
            r_in = side * hw_s
            if s_w > 0.1:
                r_out = side * (hw_s + s_w)
                r_mid = side * (hw_s + s_w * 0.5)
                sw_mat = mat_sidewalk_right if (side < 0 and mat_sidewalk_right is not None) else mat_sidewalk
                sw_zt = sw_z_top_right if (side < 0 and sw_z_top_right is not None) else sw_z_top
                sw_runs = find_t_runs(
                    i, seg_len, r_in, r_out, r_mid,
                    lambda tx, ty: _point_blocked_for_sidewalk(tx, ty, name, my_idx, all_roads),
                )
                for r_idx, (ta_in, ta_out, tb_in, tb_out) in enumerate(sw_runs):
                    add_quad_prism(
                        f"{name}_SW_{i}_{side:+.0f}_{r_idx}",
                        pt_at_t(i, ta_in, r_in),
                        pt_at_t(i, ta_out, r_out),
                        pt_at_t(i, tb_out, r_out),
                        pt_at_t(i, tb_in, r_in),
                        z_bot, sw_zt, sw_mat, collection=col,
                    )

            if curb_mat is not None:
                c_out = side * (hw_s + 0.24)
                c_mid = side * (hw_s + 0.12)

                def _curb_blocked(tx, ty, _skip=skip_curb_fn):
                    if _skip is not None and _skip(tx, ty):
                        return True
                    return _point_blocked_for_curb(tx, ty, name, my_idx, all_roads)

                curb_runs = find_t_runs(i, seg_len, r_in, c_out, c_mid, _curb_blocked)
                for r_idx, (ta_in, ta_out, tb_in, tb_out) in enumerate(curb_runs):
                    add_quad_prism(
                        f"{name}_Curb_{i}_{side:+.0f}_{r_idx}",
                        pt_at_t(i, ta_in, r_in),
                        pt_at_t(i, ta_out, c_out),
                        pt_at_t(i, tb_out, c_out),
                        pt_at_t(i, tb_in, r_in),
                        0.015, curb_z_top, curb_mat, collection=col,
                    )

        # Centerlines clipped cleanly outside every crossing intersection!
        if mat_line is not None and seg_len > 6.0:
            if solid_center:
                n_s = max(1, int(math.ceil(seg_len / 2.0)))
                sl = seg_len / n_s
                r_start = None
                line_runs = []
                for k in range(n_s):
                    dm = (k + 0.5) * sl
                    mx, my = ax + ux * dm, ay + uy * dm
                    if not point_in_other_road(mx, my, name, all_roads, margin=1.2):
                        if r_start is None:
                            r_start = k * sl
                    else:
                        if r_start is not None:
                            line_runs.append((r_start, k * sl))
                            r_start = None
                if r_start is not None:
                    line_runs.append((r_start, seg_len))
                for r_idx, (da, db) in enumerate(line_runs):
                    if db - da > 2.0:
                        dm = (da + db) * 0.5
                        add_box(f"{name}_SolidLine_{i}_{r_idx}", (ax + ux * dm, ay + uy * dm, z_top + 0.015), (db - da, 0.15, 0.02), mat_line, rot_z=yaw, collection=col)
            elif dashed:
                d = 3.5
                while d < seg_len - 3.5:
                    mx, my = ax + ux * d, ay + uy * d
                    if not point_in_other_road(mx, my, name, all_roads, margin=1.5):
                        add_box(f"{name}_Dash_{i}_{int(d)}", (mx, my, z_top + 0.015), (3.0, 0.15, 0.02), mat_line, rot_z=yaw, collection=col)
                    d += 7.5


def add_bus_stop(name, x, y, yaw, mats, col, curb_y=1.24):
    """Standardized Pelotas bus stop: grounded bench on sidewalk + curb-mounted double-sided bus sign facing traffic."""
    parent = bpy.data.objects.new(name, None)
    col.objects.link(parent)
    parent.location = Vector((x, y, 0.15))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    add_box(f"{name}_Roof", (0.0, 0.0, 2.45), (3.6, 1.5, 0.10), mats["metal_roof"], parent=parent, collection=col)
    add_box(f"{name}_Back", (0.0, -0.64, 1.25), (3.4, 0.07, 2.3), mats["glass_dark"], parent=parent, collection=col)
    for px in (-1.65, 0.0, 1.65):
        add_box(f"{name}_Post_{px}", (px, -0.64, 1.22), (0.08, 0.08, 2.44), mats["metal_roof"], parent=parent, collection=col)
    # Bench grounded firmly to sidewalk level (z = 0.0..0.50) via 3 steel leg supports & base pads
    add_box(f"{name}_Bench", (0.0, -0.25, 0.46), (2.40, 0.42, 0.08), mats["steel_dark"], parent=parent, collection=col)
    for bx in (-1.00, 0.0, 1.00):
        add_box(f"{name}_BenchLeg_{bx:+.1f}", (bx, -0.25, 0.22), (0.08, 0.36, 0.44), mats["steel_dark"], parent=parent, collection=col)
        add_box(f"{name}_BenchFoot_{bx:+.1f}", (bx, -0.25, 0.015), (0.14, 0.42, 0.03), mats["steel_dark"], parent=parent, collection=col)
    # Curb-mounted blue bus-stop sign (with bus pictogram) rotated perpendicular to curb, facing traffic flow
    sign_x = 1.85
    add_cylinder(f"{name}_SignPole", (sign_x, curb_y, 1.12), 0.030, 2.24, mats["steel_dark"], 8, parent=parent, collection=col)
    add_double_plaque_box(f"{name}_Sign", (sign_x, curb_y, 2.25), 0.52, 0.072, 0.64, mats["bus_stop_sign"], rot_z=math.pi / 2.0, parent=parent, collection=col)


def add_bus_stop_on_road(name, pts, y_target, side, hw, sw, mats, col):
    """
    Standardized bus stop placement across the map:
    - Shelter at the inner/start edge of the sidewalk (outer side away from curb)
    - Grounded bench, plus bus sign at the sidewalk curb turned into traffic direction
    """
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if (y0 <= y_target <= y1) or (y1 <= y_target <= y0):
            t = (y_target - y0) / (y1 - y0)
            cx = x0 + t * (x1 - x0)
            cy = y_target
            dx, dy = x1 - x0, y1 - y0
            seg_l = math.hypot(dx, dy)
            nx, ny = -dy / seg_l, dx / seg_l
            offset = side * (hw + sw - 0.78)
            fx, fy = -side * nx, -side * ny
            yaw = math.atan2(-fx, fy)
            sx, sy = cx + nx * offset, cy + ny * offset
            curb_y = sw - 1.16
            add_bus_stop(name, sx, sy, yaw, mats, col, curb_y=curb_y)
            sign_wx = sx + 1.85 * math.cos(yaw) - curb_y * math.sin(yaw)
            sign_wy = sy + 1.85 * math.sin(yaw) + curb_y * math.cos(yaw)
            return [(sx, sy), (sign_wx, sign_wy)]
    return []


def add_road_barricade(name, center_x, center_y, ux, uy, lat_min, lat_max, road_lat_min, road_lat_max, mats, col):
    """
    Places realistic Brazilian wooden/striped road sawhorses (cavaletes) + corner stanchions
    + two taut double-sided 'PROIBIDO PASSAR' barrier tapes completely across dead-end scenario exits.
    """
    px, py = -uy, ux  # cross-street unit vector (left = +perp, right = -perp)
    bar_yaw = math.atan2(py, px)
    parent = bpy.data.objects.new(name, None)
    col.objects.link(parent)
    parent.location = Vector((center_x, center_y, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, bar_yaw), "XYZ")

    # Cavaletes (2 em ruas estreitas, 3 em avenidas largas) posicionados sobre o asfalto/leito da rua
    road_w = road_lat_max - road_lat_min
    n_cav = 3 if road_w >= 8.5 else 2
    cav_w = 2.15
    margin_c = max(1.25, cav_w * 0.55)
    cav_lats = np.linspace(road_lat_min + margin_c, road_lat_max - margin_c, n_cav)
    z_road = 0.020
    for ci, c_lat in enumerate(cav_lats):
        cx = float(c_lat)
        # Pernas em "A" pintadas de laranja/amarelo apoiadas firmemente no asfalto
        for sx in (-0.86, 0.86):
            for sy, tilt in ((-0.20, math.radians(-14.0)), (0.20, math.radians(14.0))):
                add_box(f"{name}_CavLeg_{ci}_{sx:+.1f}_{sy:+.1f}", (cx + sx, sy, z_road + 0.53), (0.07, 0.06, 1.10), mats["wood_timber"], rot_x=tilt, parent=parent, collection=col)
            add_box(f"{name}_CavBrace_{ci}_{sx:+.1f}", (cx + sx, 0.0, z_road + 0.36), (0.05, 0.42, 0.06), mats["steel_dark"], parent=parent, collection=col)
        # Travessa inferior listrada amarelo/preto
        add_box(f"{name}_CavLow_{ci}", (cx, 0.0, 0.54), (cav_w, 0.06, 0.15), mats["hazard_plank"], parent=parent, collection=col)
        # Prancha superior frente/verso com placa dupla "PROIBIDO PASSAR"
        add_double_plaque_box(f"{name}_CavSign_{ci}", (cx, 0.0, 0.94), cav_w, 0.08, 0.22, mats["proibido_tape"], parent=parent, collection=col, u_repeat=1.0)

    # Pontaletes listrados nas extremidades externas (calçadas / ciclovia) para esticar as fitas de ponta a ponta
    end_lats = (lat_min + 0.22, lat_max - 0.22)
    span_w = end_lats[1] - end_lats[0]
    mid_lat = 0.5 * (end_lats[0] + end_lats[1])
    for si, s_lat in enumerate(end_lats):
        on_sw = (s_lat < road_lat_min - 0.05) or (s_lat > road_lat_max + 0.05)
        zb = 0.150 if on_sw else z_road
        add_box(f"{name}_PostBase_{si}", (float(s_lat), 0.0, zb + 0.035), (0.34, 0.34, 0.07), mats["black"], parent=parent, collection=col)
        add_cylinder(f"{name}_Post_{si}", (float(s_lat), 0.0, zb + 0.58), 0.048, 1.12, mats["hazard_plank"], 8, parent=parent, collection=col)
        add_cylinder(f"{name}_PostCap_{si}", (float(s_lat), 0.0, zb + 1.16), 0.056, 0.06, mats["red_brasil"], 8, parent=parent, collection=col)

    # Duas fitas contínuas frente/verso "PROIBIDO PASSAR" fechando toda a rua + calçadas de meio-fio a extremidade
    u_rep = max(2.0, round(span_w / 2.2))
    for ti, tz in enumerate((0.74, 1.12)):
        add_double_plaque_box(f"{name}_Tape_{ti}", (mid_lat, 0.0, tz), span_w, 0.025, 0.10, mats["proibido_tape"], parent=parent, collection=col, u_repeat=u_rep)


def build_bordering_streets(mats, col):
    """
    Exact OSM bordering streets with intersection-clipped sidewalks, ZERO guardrails inside streets,
    NO crosswalk stripes, clean bridge crossings over Canal do Pepino & clean utility pole spacing.
    """
    joao_pessoa = [(-120.42, -138.22), (-112.8, -117.4), (-86.9, -45.4), (-47.0, 63.1), (-18.4, 144.0), (-13.7, 157.7), (-5.42, 178.82)]
    general_neto = [(-35.60, 165.72), (-13.7, 157.7), (80.3, 125.5), (100.9, 120.1), (113.9, 116.5)]
    xavier_ferreira = [(78.75, 151.23), (80.3, 125.5), (81.3, 108.4), (92.7, -95.9), (98.1, -187.4), (100.2, -210.0)]
    av_jk = [(113.04, 139.99), (113.2, 127.1), (113.9, 116.5), (114.9, 80.0), (115.5, 59.4), (119.4, -7.0), (121.1, -34.8), (124.2, -80.0), (125.9, -111.9), (131.0, -192.3), (133.0, -210.0)]
    barao_butui = [(-133.78, -110.20), (-112.8, -117.4), (-28.9, -145.6), (61.3, -175.0), (98.1, -187.4), (131.0, -192.3), (154.30, -194.15)]

    stub_sete = [(-69.30, 71.01), (-47.0, 63.1)]
    stub_princesa_w = [(-108.03, -37.84), (-86.9, -45.4)]
    stub_princesa_se = [(32.85, -77.12), (91.92, -82.00)]
    stub_jose = [(-35.58, -166.38), (-28.9, -145.6)]
    stub_olavo = [(113.9, 116.5), (138.80, 118.30)]
    stub_baldomero = [(114.9, 80.0), (144.00, 56.00)]
    stub_ernestina = [(119.4, -7.0), (134.0, -5.0), (146.00, 7.00)]
    stub_jk_south1330 = [(124.2, -80.0), (150.50, -78.50)]

    # Master list of ALL road corridors with exact directional half-widths & sidewalks (name, pts, hw_l, hw_r, sw_l, sw_r, has_curb_l, has_curb_r, is_real_street)
    all_roads = [
        ("Road_JoaoPessoa", joao_pessoa, 4.8, 6.3, 2.8, 0.0, True, True, True),
        ("Road_GeneralNeto", general_neto, 5.0, 5.0, 2.6, 2.6, True, True, True),
        ("Road_XavierFerreira", xavier_ferreira, 4.6, 4.6, 0.0, 6.40, True, True, True),
        ("Road_AvJK", av_jk, 5.0, 5.0, 2.4, 0.0, True, True, True),
        ("Road_BaraoButui", barao_butui, 4.6, 4.6, 2.5, 2.5, True, True, True),
        ("Stub_SeteSetembro", stub_sete, 4.1, 4.1, 2.3, 2.3, True, True, True),
        ("Stub_PrincesaIsabel_W", stub_princesa_w, 4.2, 4.2, 2.3, 2.3, True, True, True),
        ("Stub_PrincesaIsabel_SE", stub_princesa_se, 3.6, 3.6, 1.8, 1.8, False, True, True),
        ("Stub_JosePatrocinio", stub_jose, 4.1, 4.1, 2.2, 2.2, True, True, True),
        ("Stub_OlavoAfonso", stub_olavo, 4.5, 4.5, 2.3, 2.3, True, True, True),
        ("Stub_BaldomeroTrapaga", stub_baldomero, 3.8, 3.8, 2.0, 2.0, True, True, True),
        ("Stub_ErnestinaMursa", stub_ernestina, 3.8, 3.8, 2.0, 2.0, True, True, True),
        ("Stub_JKSouth1330", stub_jk_south1330, 3.8, 3.8, 2.0, 2.0, True, True, True),
    ]

    def _jp_skip_ramp_curb(wx, wy):
        _, lv = world_to_local(wx, wy)
        return (-52.0 <= lv <= -23.5)

    def _gn_skip_posto_curb(wx, wy):
        lu, lv = world_to_local(wx, wy)
        return (lv < 144.8) and (3.3 <= lu <= 22.4)

    def _xf_skip_posto_curb(wx, wy):
        lu, lv = world_to_local(wx, wy)
        return (lu < 41.5) and (114.6 <= lv <= 124.2)

    # 1. WEST: Rua Doutor João Pessoa (sem calçada externa cinza sobre o lado do estádio; meio-fio branco contínuo na borda do asfalto!)
    add_road_polyline("Road_JoaoPessoa", joao_pessoa, 9.6, mats["asphalt"], mats["sidewalk"], mats["yellow_road"], col, all_roads, sidewalk_w=2.8, sidewalk_left_w=2.8, sidewalk_right_w=0.0, hw_right_override=6.3, solid_center=True, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.020, skip_curb_fn=_jp_skip_ramp_curb)

    # 2. NORTH: Rua General Neto (bridges over Canal do Pepino cleanly, NO guardrails inside streets!)
    add_road_polyline("Road_GeneralNeto", general_neto, 10.0, mats["asphalt"], mats["sidewalk"], mats["white_road"], col, all_roads, sidewalk_w=2.6, is_canal_crossing=True, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.020, skip_curb_fn=_gn_skip_posto_curb)

    # 3. EAST (West of Canal): Rua Xavier Ferreira — 0.90m apoio + 2.20m ciclovia vermelha + 3.30m faixa de pedestres larga em toda extensão!
    add_road_polyline("Road_XavierFerreira", xavier_ferreira, 9.2, mats["asphalt"], mats["sidewalk"], mats["white_road"], col, all_roads, sidewalk_w=6.40, sidewalk_left_w=0.0, sidewalk_right_w=6.40, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.020, skip_curb_fn=_xf_skip_posto_curb)
    xf_miters = _polyline_miter_normals(xavier_ferreira)
    ciclovia_pts = [(p[0] - mx * 6.60, p[1] - my * 6.60) for p, (mx, my) in zip(xavier_ferreira, xf_miters)]
    add_road_polyline("Ciclovia_East", ciclovia_pts, 2.20, mats["ciclovia_red"], mats["sidewalk"], mats["white_road"], col, all_roads, sidewalk_w=0.0, dashed=True, z_top_override=0.153, clip_surface_to_roads=True, surface_z_bot=0.140)

    # 4. EAST (East of Canal): Avenida Juscelino Kubitschek de Oliveira (SEM calçada cinza no canteiro central do canal; mantém meio-fio branco!)
    add_road_polyline("Road_AvJK", av_jk, 10.0, mats["asphalt"], mats["sidewalk"], mats["white_road"], col, all_roads, sidewalk_w=2.4, sidewalk_left_w=2.4, sidewalk_right_w=0.0, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.020)

    # 5. SOUTH: Rua Barão de Butuí
    add_road_polyline("Road_BaraoButui", barao_butui, 9.2, mats["asphalt"], mats["sidewalk"], mats["yellow_road"], col, all_roads, sidewalk_w=2.5, solid_center=True, is_canal_crossing=True, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.020)

    # 6. Immediate Cross-Street Stubs (uniform Z=0.150 sidewalks + continuous white curbs Z=0.162!)
    add_road_polyline("Stub_SeteSetembro", stub_sete, 8.2, mats["cobblestone"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.3, dashed=False, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], surface_uv=0.45, z_top_override=0.019)
    add_road_polyline("Stub_PrincesaIsabel_W", stub_princesa_w, 8.4, mats["cobblestone"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.3, dashed=False, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], surface_uv=0.45, z_top_override=0.019)
    add_road_polyline("Stub_PrincesaIsabel_SE", stub_princesa_se, 7.2, mats["dirt_road"], mats["ground_grass"], None, col, all_roads, sidewalk_w=1.8, dashed=False, mat_curb_left=None, mat_curb_right=mats["white_road"], surface_uv=0.20, z_top_override=0.019, sw_z_top=0.045, mat_sidewalk_right=mats["sidewalk"], sw_z_top_right=0.150)
    add_road_polyline("Stub_JosePatrocinio", stub_jose, 8.2, mats["asphalt"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.2, dashed=False, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.019)
    add_road_polyline("Stub_OlavoAfonso", stub_olavo, 9.0, mats["asphalt"], mats["sidewalk"], mats["white_road"], col, all_roads, sidewalk_w=2.3, dashed=False, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.019)
    add_road_polyline("Stub_BaldomeroTrapaga", stub_baldomero, 7.6, mats["asphalt"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.0, dashed=False, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.019)
    add_road_polyline("Stub_ErnestinaMursa", stub_ernestina, 7.6, mats["asphalt"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.0, dashed=False, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.019)
    add_road_polyline("Stub_JKSouth1330", stub_jk_south1330, 7.6, mats["asphalt"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.0, dashed=False, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.019)

    # Bus stops standardized on outer edge of pedestrian walkway + bus sign on sidewalk curb facing traffic!
    bus_stop_pts = []
    for bs_name, bs_pts, bs_y, bs_side, bs_hw, bs_sw in (
        ("BusStop_NE_West", xavier_ferreira, 98.0, -1.0, 4.6, 6.40),
        ("BusStop_NE_East", av_jk, 96.0, +1.0, 5.0, 2.4),
        ("BusStop_SE", xavier_ferreira, -165.0, -1.0, 4.6, 6.40),
    ):
        bus_stop_pts.extend(add_bus_stop_on_road(bs_name, bs_pts, bs_y, bs_side, bs_hw, bs_sw, mats, col))

    # Cavaletes e fitas "PROIBIDO PASSAR" em todas as 16 saídas de rua que levam ao fim do cenário (evitando os recortes externos do mapa!)
    scenario_exit_barricades = [
        ("Bar_JoaoPessoa_S",      (-112.8, -117.4), (-120.42, -138.22), 6.3, 4.8, 10.8, 0.0, 2.2),
        ("Bar_JoaoPessoa_N",      (-13.7,   157.7), (  -5.42,  178.82), 4.8, 6.3, 11.2, 2.2, 0.0),
        ("Bar_GeneralNeto_W",     (-13.7,   157.7), ( -35.60,  165.72), 5.0, 5.0, 12.2, 2.2, 2.2),
        ("Bar_XavierFerreira_N",  ( 80.3,   125.5), (  78.75,  151.23), 4.6, 4.6, 11.5, 5.8, 0.0),
        ("Bar_XavierFerreira_S",  ( 98.1,  -187.4), ( 100.20, -210.00), 4.6, 4.6, 11.2, 0.0, 5.8),
        ("Bar_AvJK_N",            (113.9,   116.5), ( 113.04,  139.99), 5.0, 5.0, 10.8, 0.0, 2.0),
        ("Bar_AvJK_S",            (131.0,  -192.3), ( 133.00, -210.00), 5.0, 5.0, 10.5, 2.0, 0.0),
        ("Bar_BaraoButui_W",      (-112.8, -117.4), (-133.78, -110.20), 4.6, 4.6, 12.2, 2.2, 2.2),
        ("Bar_BaraoButui_E",      (131.0,  -192.3), ( 154.30, -194.15), 4.6, 4.6, 11.0, 2.2, 2.2),
        ("Bar_Stub_SeteSet",      (-47.0,    63.1), ( -69.30,   71.01), 4.1, 4.1, 12.0, 2.0, 2.0),
        ("Bar_Stub_PrincIsabelW", (-86.9,   -45.4), (-108.03,  -37.84), 4.2, 4.2, 12.0, 2.0, 2.0),
        ("Bar_Stub_JosePatroc",   (-28.9,  -145.6), ( -35.58, -166.38), 4.1, 4.1, 11.0, 2.0, 2.0),
        ("Bar_Stub_OlavoAfonso",  (113.9,   116.5), ( 138.80,  118.30), 4.5, 4.5, 11.2, 2.0, 2.0),
        ("Bar_Stub_Baldomero",    (114.9,    80.0), ( 144.00,   56.00), 3.8, 3.8, 11.2, 1.8, 1.8),
        ("Bar_Stub_Ernestina",    (119.4,    -7.0), ( 134.00,   -5.00), 3.8, 3.8, 10.2, 1.8, 1.8),
        ("Bar_Stub_JKSouth1330",  (124.2,   -80.0), ( 150.50,  -78.50), 3.8, 3.8, 11.2, 1.8, 1.8),
    ]
    for b_name, p_in, p_out, r_hwl, r_hwr, dist_out, ex_l, ex_r in scenario_exit_barricades:
        bdx, bdy = p_out[0] - p_in[0], p_out[1] - p_in[1]
        blen = math.hypot(bdx, bdy)
        bux, buy = bdx / blen, bdy / blen
        add_road_barricade(
            b_name,
            p_in[0] + bux * dist_out,
            p_in[1] + buy * dist_out,
            bux,
            buy,
            -(r_hwr + ex_r),
            +(r_hwl + ex_l),
            -r_hwr,
            +r_hwl,
            mats,
            col,
        )

    # Compute exact shared sidewalk-corner anchor poles so wires route strictly around corners (never cutting buildings!)
    road_pts_map = {r[0]: r[1] for r in all_roads}
    pole_configs = [
        ("Road_JoaoPessoa", "Poles_JoaoPessoa", +5.25, 26.0),
        ("Road_GeneralNeto", "Poles_GeneralNeto", +5.4, 28.0),
        ("Road_XavierFerreira", "Poles_XavierFerreira", -5.05, 28.0),
        ("Road_AvJK", "Poles_AvJK", +5.6, 28.0),
        ("Road_BaraoButui", "Poles_BaraoButui", -5.0, 28.0),
        ("Stub_SeteSetembro", "Poles_SeteSetembro", +4.6, 26.0),
        ("Stub_PrincesaIsabel_W", "Poles_PrincesaW", +4.7, 26.0),
        ("Stub_PrincesaIsabel_SE", "Poles_PrincesaSE", -4.1, 24.0),
        ("Stub_JosePatrocinio", "Poles_JosePatrocinio", +4.6, 26.0),
        ("Stub_OlavoAfonso", "Poles_OlavoAfonso", +5.0, 26.0),
        ("Stub_BaldomeroTrapaga", "Poles_Baldomero", +4.3, 26.0),
        ("Stub_ErnestinaMursa", "Poles_Ernestina", +4.3, 26.0),
        ("Stub_JKSouth1330", "Poles_JKSouth1330", +4.3, 26.0),
    ]
    pole_off_map = {r_name: off for r_name, _, off, _ in pole_configs}

    def _seg_offset_line(pts, off, qx, qy):
        best = None
        bd = 1e9
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            d, _ = eval_point_to_road(qx, qy, [(ax, ay), (bx, by)])
            if d < bd:
                bd = d
                dx, dy = bx - ax, by - ay
                seg_l = math.hypot(dx, dy)
                ux, uy = dx / seg_l, dy / seg_l
                nx, ny = -uy, ux
                best = (ax + nx * off, ay + ny * off, ux, uy, nx, ny, math.atan2(dy, dx))
        return best

    corner_anchors_by_road = {r_name: [] for r_name, _, _, _ in pole_configs}
    corner_skip_by_road = {r_name: [] for r_name, _, _, _ in pole_configs}
    corner_specs = [
        ("Road_JoaoPessoa", "Road_GeneralNeto", (-13.7, 157.7)),
        ("Road_JoaoPessoa", "Road_BaraoButui", (-112.8, -117.4)),
        ("Road_GeneralNeto", "Road_XavierFerreira", (80.3, 125.5)),
        ("Road_XavierFerreira", "Road_BaraoButui", (98.1, -187.4)),
        ("Stub_SeteSetembro", "Road_JoaoPessoa", (-47.0, 63.1)),
        ("Stub_PrincesaIsabel_W", "Road_JoaoPessoa", (-86.9, -45.4)),
        ("Stub_PrincesaIsabel_SE", "Road_XavierFerreira", (91.92, -82.00)),
        ("Stub_JosePatrocinio", "Road_BaraoButui", (-28.9, -145.6)),
        ("Stub_OlavoAfonso", "Road_AvJK", (113.9, 116.5)),
        ("Stub_BaldomeroTrapaga", "Road_AvJK", (114.9, 80.0)),
        ("Stub_ErnestinaMursa", "Road_AvJK", (119.4, -7.0)),
        ("Stub_JKSouth1330", "Road_AvJK", (124.2, -80.0)),
    ]
    for c_idx, (ra, rb, (qx, qy)) in enumerate(corner_specs):
        la = _seg_offset_line(road_pts_map[ra], pole_off_map[ra], qx, qy)
        lb = _seg_offset_line(road_pts_map[rb], pole_off_map[rb], qx, qy)
        det = la[2] * (-lb[3]) - la[3] * (-lb[2])
        if abs(det) < 1e-4:
            continue
        dx, dy = lb[0] - la[0], lb[1] - la[1]
        t = (dx * (-lb[3]) - dy * (-lb[2])) / det
        cx, cy = la[0] + t * la[2], la[1] + t * la[3]
        # Nudge slightly outward from intersection bend if inside roadway asphalt
        if point_in_other_road(cx, cy, "__none__", all_roads, margin=0.25):
            sa = 1.0 if pole_off_map[ra] >= 0 else -1.0
            sb = 1.0 if pole_off_map[rb] >= 0 else -1.0
            out_x = la[4] * sa + lb[4] * sb
            out_y = la[5] * sa + lb[5] * sb
            ol = max(1e-6, math.hypot(out_x, out_y))
            for step in range(1, 10):
                tx, ty = cx + (out_x / ol) * (step * 0.25), cy + (out_y / ol) * (step * 0.25)
                if not point_in_other_road(tx, ty, "__none__", all_roads, margin=0.25):
                    cx, cy = tx, ty
                    break
        if (ra, rb) == ("Stub_PrincesaIsabel_W", "Road_JoaoPessoa"):
            corner_skip_by_road[ra].append((cx, cy))
            corner_skip_by_road[rb].append((cx, cy))
            continue
        dir_a = -1.0 if pole_off_map[ra] > 0 else 1.0
        _spawn_single_utility_pole(f"Poles_Corner_{c_idx}", cx, cy, la[6], la[4], la[5], dir_a, False, mats, col)
        corner_anchors_by_road[ra].append((cx, cy))
        corner_anchors_by_road[rb].append((cx, cy))

    poles_by_road = {}
    for r_name, p_name, off, sp in pole_configs:
        is_jk_sidewalk = (r_name == "Road_XavierFerreira")
        poles_by_road[r_name] = add_utility_pole_line(
            p_name, r_name, road_pts_map[r_name], off, all_roads, mats, col,
            spacing=(24.0 if is_jk_sidewalk else sp),
            include_wires=(not is_jk_sidewalk),
            avoid_pts=bus_stop_pts,
            anchor_pts=corner_anchors_by_road[r_name],
            pole_style=("double_avenue_lamp" if is_jk_sidewalk else "utility"),
            skip_anchor_pts=corner_skip_by_road[r_name],
        )
    connect_street_pole_networks(poles_by_road, [
        ("Road_GeneralNeto", "Road_AvJK", (113.9, 116.5)),
        ("Road_AvJK", "Road_BaraoButui", (131.0, -192.3)),
    ], mats, col)

    # Build Canal do Pepino low water, retaining walls & grass median directly up to white curbs (NO median sidewalks!)
    bridge_roads = [general_neto, barao_butui]
    bridge_hws = [5.0, 4.6]
    bridge_sws = [2.6, 2.5]
    c_miters = _polyline_miter_normals(CANAL_POLYLINE)
    for i in range(len(CANAL_POLYLINE) - 1):
        ax, ay = CANAL_POLYLINE[i]
        bx, by = CANAL_POLYLINE[i + 1]
        dx, dy = bx - ax, by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 0.1:
            continue
        mx0, my0 = c_miters[i]
        mx1, my1 = c_miters[i + 1]

        def _c_pt(t_val, lat_r):
            p0x, p0y = ax + mx0 * lat_r, ay + my0 * lat_r
            p1x, p1y = bx + mx1 * lat_r, by + my1 * lat_r
            return (p0x + (p1x - p0x) * t_val, p0y + (p1y - p0y) * t_val)

        # Reduced water volume (~0.60m depth along -1.95m bed -> top -1.35m)
        hw_w = 3.7
        add_quad_prism(f"Canal_Water_{i}", _c_pt(0.0, -hw_w), _c_pt(0.0, +hw_w), _c_pt(1.0, +hw_w), _c_pt(1.0, -hw_w), -1.90, -1.35, mats["canal_water"], collection=col)

        # Adaptive slicing: fine ~0.40m resolution near bridge crossings so diagonal triangles fill cleanly
        t_cuts = [0.0]
        t_cur = 0.0
        while t_cur < 1.0 - 1e-6:
            cx_m, cy_m = _c_pt(t_cur, 0.0)
            near_bridge = any(eval_point_to_road(cx_m, cy_m, br)[0] < 22.0 for br in bridge_roads)
            step_m = 0.40 if near_bridge else 1.80
            t_next = min(1.0, t_cur + step_m / seg_len)
            t_cuts.append(t_next)
            t_cur = t_next

        for side in (-1.0, 1.0):
            target_road = xavier_ferreira if side < 0 else av_jk
            target_hw = 4.6 if side < 0 else 5.0
            r_in = side * 3.75
            r_wall = side * 4.25

            def _grass_span(t_q):
                r_in_ok = None
                r_out_ok = None
                for step_r in range(0, 72):
                    r_try = 4.25 + step_r * 0.18
                    tx, ty = _c_pt(t_q, side * r_try)
                    if eval_point_to_road(tx, ty, target_road)[0] <= target_hw - 0.02:
                        break
                    blocked_br = any(
                        eval_point_to_road(tx, ty, br)[0] < bhw + bsw - 0.03
                        for br, bhw, bsw in zip(bridge_roads, bridge_hws, bridge_sws)
                    )
                    if not blocked_br:
                        if r_in_ok is None:
                            r_in_ok = r_try
                        r_out_ok = r_try
                    elif r_in_ok is not None:
                        break
                if r_in_ok is None or r_out_ok is None or (r_out_ok - r_in_ok) < 0.10:
                    return None
                return (side * r_in_ok, side * r_out_ok)

            for k, (t0, t1) in enumerate(zip(t_cuts, t_cuts[1:])):
                tm = 0.5 * (t0 + t1)
                cpx, cpy = _c_pt(tm, r_wall)
                under_bridge = any(
                    eval_point_to_road(cpx, cpy, br)[0] < bhw + bsw - 0.05
                    for br, bhw, bsw in zip(bridge_roads, bridge_hws, bridge_sws)
                )
                w_top = -0.58 if under_bridge else 0.148
                add_quad_prism(
                    f"Canal_Wall_{i}_{side:+.0f}_{k}",
                    _c_pt(t0, r_in), _c_pt(t0, r_wall), _c_pt(t1, r_wall), _c_pt(t1, r_in),
                    -2.0, w_top, mats["concrete_weathered"], collection=col,
                )

                sp0 = _grass_span(t0)
                sp1 = _grass_span(t1)
                if sp0 is not None and sp1 is not None:
                    add_quad_prism(
                        f"Canal_GrassBank_{i}_{side:+.0f}_{k}",
                        _c_pt(t0, sp0[0]), _c_pt(t0, sp0[1]), _c_pt(t1, sp1[1]), _c_pt(t1, sp1[0]),
                        -0.25, 0.120, mats["ground_grass"], collection=col,
                    )
                elif sp0 is not None or sp1 is not None:
                    sp_valid = sp0 if sp0 is not None else sp1
                    r_tip = 0.5 * (sp_valid[0] + sp_valid[1])
                    t_v = t0 if sp0 is not None else t1
                    t_e = t1 if sp0 is not None else t0
                    p_va, p_vb = _c_pt(t_v, sp_valid[0]), _c_pt(t_v, sp_valid[1])
                    p_ea, p_eb = _c_pt(t_e, r_tip - side * 0.04), _c_pt(t_e, r_tip + side * 0.04)
                    q_pts = (p_va, p_vb, p_eb, p_ea) if sp0 is not None else (p_ea, p_eb, p_vb, p_va)
                    add_quad_prism(
                        f"Canal_GrassBank_{i}_{side:+.0f}_{k}",
                        q_pts[0], q_pts[1], q_pts[2], q_pts[3],
                        -0.25, 0.120, mats["ground_grass"], collection=col,
                    )


# ---------------------------------------------------------------------------
# Authentic Pelotas Contiguous Rowhouses, Shops, Apartment Complex & RodOil Station
# ---------------------------------------------------------------------------

def add_pelotas_building(
    name, u, v, w_u, d_v, height, mat_wall, mat_roof, mats, col,
    roof_type="platibanda", face_dir="+u", sign_text=None, sign_bg=None,
    awning_mat=None, shutter_mat=None, accent_stripes_mat=None, front_wall=False,
    balcony=False, floors=1, world_coords=False, custom_yaw=None, wall_uv=0.0,
):
    """
    Authentic Pelotas rowhouse/shop builder (verified from Street View 2026):
    - Contiguous wall-to-wall geometry (platibanda parapets hiding pitched tile roofs behind)
    - Corrugated metal roll-up shop shutters (portas de aço), louvered windows, cantilevered balconies
    - Optional front masonry muro + iron security fence (grade) for residential rowhouses
    """
    if world_coords:
        wx, wy = u, v
        yaw = custom_yaw if custom_yaw is not None else 0.0
    else:
        wx, wy = local_to_world(u, v)
        yaw = -PITCH_AZIMUTH_RAD if custom_yaw is None else custom_yaw

    parent = bpy.data.objects.new(name, None)
    col.objects.link(parent)
    parent.location = Vector((wx, wy, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")

    # Street-facing facade details
    is_u_face = face_dir in ("+u", "-u")
    s = 1.0 if face_dir in ("+u", "+v") else -1.0
    span = d_v if is_u_face else w_u
    half_depth = (w_u if is_u_face else d_v) * 0.5
    # Keep front_wall houses flush on the street line by stepping the house body back 1.65m inside the lot
    muro_setback = 1.65 if front_wall else 0.0
    body_shift = -s * muro_setback
    body_u = (body_shift if is_u_face else 0.0)
    body_v = (0.0 if is_u_face else body_shift)
    bw_u = max(2.0, w_u - (muro_setback if is_u_face else 0.0))
    bd_v = max(2.0, d_v - (0.0 if is_u_face else muro_setback))

    add_box(f"{name}_Body", (body_u * 0.5, body_v * 0.5, height * 0.5), (bw_u, bd_v, height), mat_wall, parent=parent, collection=col, uv_scale=wall_uv)

    # Pelotas roof styles
    if roof_type == "platibanda":
        parapet_h = 0.85
        add_box(f"{name}_Platibanda", (body_u * 0.5, body_v * 0.5, height + parapet_h * 0.5), (bw_u + 0.14, bd_v + 0.14, parapet_h), mat_wall, parent=parent, collection=col)
        add_box(f"{name}_Cornice", (body_u * 0.5, body_v * 0.5, height + parapet_h + 0.08), (bw_u + 0.28, bd_v + 0.28, 0.16), mats["white"], parent=parent, collection=col)
        ridge_h = min(1.8, min(bw_u, bd_v) * 0.16)
        add_box(f"{name}_InnerRoof", (body_u * 0.5, body_v * 0.5, height + ridge_h * 0.45), (bw_u - 0.8, bd_v - 0.8, 0.24), mat_roof, rot_x=math.radians(7.0), parent=parent, collection=col)
    elif roof_type == "gable":
        ridge_h = min(2.3, min(bw_u, bd_v) * 0.22)
        if bw_u >= bd_v:
            slope_d = math.hypot(bd_v * 0.5 + 0.35, ridge_h)
            ang = math.atan2(ridge_h, bd_v * 0.5 + 0.35)
            add_box(f"{name}_RoofA", (body_u * 0.5, body_v * 0.5 - bd_v * 0.25, height + ridge_h * 0.5), (bw_u + 0.35, slope_d, 0.20), mat_roof, rot_x=ang, parent=parent, collection=col)
            add_box(f"{name}_RoofB", (body_u * 0.5, body_v * 0.5 + bd_v * 0.25, height + ridge_h * 0.5), (bw_u + 0.35, slope_d, 0.20), mat_roof, rot_x=-ang, parent=parent, collection=col)
        else:
            slope_w = math.hypot(bw_u * 0.5 + 0.35, ridge_h)
            ang = math.atan2(ridge_h, bw_u * 0.5 + 0.35)
            add_box(f"{name}_RoofA", (body_u * 0.5 - bw_u * 0.25, body_v * 0.5, height + ridge_h * 0.5), (slope_w, bd_v + 0.35, 0.20), mat_roof, rot_y=-ang, parent=parent, collection=col)
            add_box(f"{name}_RoofB", (body_u * 0.5 + bw_u * 0.25, body_v * 0.5, height + ridge_h * 0.5), (slope_w, bd_v + 0.35, 0.20), mat_roof, rot_y=ang, parent=parent, collection=col)
    else:
        add_box(f"{name}_Parapet", (body_u * 0.5, body_v * 0.5, height + 0.35), (bw_u + 0.18, bd_v + 0.18, 0.70), mat_wall, parent=parent, collection=col)
        add_cylinder(f"{name}_Tank", (body_u * 0.5 + bw_u * 0.18, body_v * 0.5 - bd_v * 0.18, height + 0.95), 0.65, 1.05, mats["blue_tank"], 8, parent=parent, collection=col)

    def place_on_face(tag, offset_along, z_pos, along_size, thick, z_size, mat, extra_out=0.06, rot_tilt=0.0, on_lot_line=False):
        base_out = half_depth if on_lot_line else (half_depth - muro_setback)
        out = s * (base_out + extra_out)
        if is_u_face:
            add_box(f"{name}_{tag}", (out, offset_along, z_pos), (thick, along_size, z_size), mat, rot_y=s * rot_tilt, parent=parent, collection=col)
        else:
            add_box(f"{name}_{tag}", (offset_along, out, z_pos), (along_size, thick, z_size), mat, rot_x=-s * rot_tilt, parent=parent, collection=col)

    # Vertical red accent stripes (seen on the dark charcoal building across from Pavilhão Social in final_step_184.png!)
    if accent_stripes_mat is not None:
        for k in range(3):
            off = -span * 0.34 + k * (span * 0.34)
            place_on_face(f"Stripe_{k}", off, height * 0.5, 0.38, 0.12, height - 0.2, accent_stripes_mat, extra_out=0.07)

    # Ground-floor shutters/doors + upper-floor windows & cantilevered balconies
    n_bays = max(1, int(span / 3.4))
    for fl in range(floors):
        fz = 1.65 + fl * 3.05
        if fz > height - 0.55:
            break
        for k in range(n_bays):
            off = -span * 0.5 + (k + 0.5) * (span / n_bays)
            bw = min(2.3, (span / n_bays) * 0.64)
            if fl == 0 and shutter_mat is not None:
                # Metal roll-up commercial shutter / garage door (porta de aço)
                place_on_face(f"Shutter_{k}", off, 1.35, bw, 0.14, 2.55, shutter_mat, extra_out=0.05)
            else:
                wh = 2.15 if (fl == 0 and k == 0) else 1.25
                wz = 1.15 if (fl == 0 and k == 0) else fz
                place_on_face(f"Frame_{fl}_{k}", off, wz, bw + 0.18, 0.10, wh + 0.16, mats["white"], extra_out=0.04)
                place_on_face(f"Glass_{fl}_{k}", off, wz, bw, 0.12, wh, mats["glass_dark"], extra_out=0.08)
        if balcony and fl >= 1:
            place_on_face(f"BalcSlab_{fl}", 0.0, fz - 1.15, span * 0.86, 1.15, 0.22, mats["white"], extra_out=0.58)
            place_on_face(f"BalcRail_{fl}", 0.0, fz - 0.62, span * 0.86, 0.08, 0.90, mats["steel_dark"], extra_out=1.10)

    # Front masonry muro + iron security fence (grade) aligned flush on the street property line
    if front_wall:
        place_on_face("FrontYardPad", 0.0, 0.075, span, muro_setback + 0.1, 0.15, mats["sidewalk"], extra_out=-muro_setback * 0.5, on_lot_line=True)
        place_on_face("FrontMuro", 0.0, 0.55, span, 0.22, 1.10, mat_wall, extra_out=-0.11, on_lot_line=True)
        place_on_face("FrontGradeTop", 0.0, 1.95, span, 0.06, 0.06, mats["steel_dark"], extra_out=-0.11, on_lot_line=True)
        for g_off in np.arange(-span * 0.46, span * 0.48, 0.95):
            place_on_face(f"GradeBar_{g_off:.1f}", float(g_off), 1.50, 0.05, 0.05, 0.90, mats["steel_dark"], extra_out=-0.11, on_lot_line=True)

    if awning_mat is not None:
        place_on_face("Awning", 0.0, 2.85, span * 0.90, 1.45, 0.14, awning_mat, extra_out=0.72, rot_tilt=math.radians(14))

    if sign_text:
        sign_z = min(height - 0.50, 3.50 if floors == 1 else 3.70)
        board_w = min(span * 0.92, 11.5)
        place_on_face("SignBoard", 0.0, sign_z, board_w, 0.22, 1.00, sign_bg or mats["black"], extra_out=0.16)
        txt_size = min(0.58, (board_w * 0.90) / max(6, len(sign_text) * 0.68))
        sign_out = s * (half_depth - muro_setback + 0.30)
        if is_u_face:
            txt_loc = (sign_out, 0.0, sign_z)
            txt_rot = (math.pi / 2.0, 0.0, math.pi / 2.0 if s > 0 else -math.pi / 2.0)
        else:
            txt_loc = (0.0, sign_out, sign_z)
            txt_rot = (math.pi / 2.0, 0.0, math.pi if s > 0 else 0.0)
        add_3d_text(f"{name}_SignText", sign_text, txt_loc, txt_rot, txt_size, mats["white"], extrude=0.03, parent=parent, collection=col)

    return parent


def build_modern_north_complex(mats, col):
    """
    Reconstrução fiel do Studio Xavante Residence atrás da Arquibancada Norte (baseado nas 10 fotos reais):
    - Ocupa proporcionalmente até a linha do 2º vomitório / trave oeste (u = -52.2 .. -2.2), com vão central de ~5.2m
    - Pódio comercial de 2 pavimentos (térreo vitrines + mezanino em fita escura + terraço perimetral arborizado + muro concreto ao sul)
    - Portal "Studio XAVANTE" + "PORTO5" na R. Gen. Neto e "OSORIO CUSTOM SHOP" na R. Dr. João Pessoa
    - Duas torres gêmeas com 5 andares residenciais + terraço de cobertura envidraçado, casa de máquinas escura e chaminés duplas
    - 2 apartamentos/sacadas por andar voltados para o campo E para a Gen. Neto + sacadas/janelas nos 4 lados e vão interno!
    """
    cx, cy = local_to_world(-24.0, 102.9)
    parent = bpy.data.objects.new("North_Modern_Complex", None)
    col.objects.link(parent)
    parent.location = Vector((cx, cy, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, -PITCH_AZIMUTH_RAD), "XYZ")

    # Pódio das garagens colado atrás da Arquibancada Norte (v = +71.8, u = -55.4..-1.0), enquanto as torres (1º+ andar) permanecem recuadas em v = 76.82!
    podium_top = 10.75
    _gn_c0, _gn_c1 = (-13.7, 157.7), (80.3, 125.5)
    _gn_dx, _gn_dy = _gn_c1[0] - _gn_c0[0], _gn_c1[1] - _gn_c0[1]
    _gn_len = math.hypot(_gn_dx, _gn_dy)
    _gn_rnx, _gn_rny = _gn_dy / _gn_len, -_gn_dx / _gn_len
    _gn_sw_a = (_gn_c0[0] + _gn_rnx * 7.58, _gn_c0[1] + _gn_rny * 7.58)
    _gn_sw_b = (_gn_c1[0] + _gn_rnx * 7.58, _gn_c1[1] + _gn_rny * 7.58)
    _gn_u0, _gn_v0 = world_to_local(*_gn_sw_a)
    _gn_u1, _gn_v1 = world_to_local(*_gn_sw_b)
    _v_at_u = lambda u_q: _gn_v0 + ((u_q - _gn_u0) / (_gn_u1 - _gn_u0)) * (_gn_v1 - _gn_v0)
    _p_nw_v = _v_at_u(-55.4)
    _p_ne_v = _v_at_u(-1.0)
    _gn_yaw_local = math.atan2(_p_ne_v - _p_nw_v, -1.0 - (-55.4))
    gn_c, gn_s = math.cos(_gn_yaw_local), math.sin(_gn_yaw_local)

    def _np(rx_q, off_out, pz):
        """Posição exatamente alinhada na face inclinada da Rua General Neto (off_out > 0 projeta para fora na calçada)."""
        ny_q = _v_at_u(-24.0 + rx_q) - 102.9
        return (rx_q - off_out * gn_s, ny_q + off_out * gn_c, pz)

    def _lob_uv(rx_q, off_q):
        return (-24.0 + rx_q - off_q * gn_s, _v_at_u(-24.0 + rx_q) + off_q * gn_c)

    # Recorta o pódio para abrir o hall de entrada (alcova coberta) + Saguão interno + poço do elevador caminháveis (z = 0 .. 3.95m livres!)
    port_x = -3.2
    lob_fl = _lob_uv(port_x - 3.95, 0.0)
    lob_bl = _lob_uv(port_x - 3.95, -14.60)
    lob_fr = _lob_uv(port_x + 3.95, 0.0)
    lob_br = _lob_uv(port_x + 3.95, -14.60)
    add_polygon_prism(
        "Complex_Podium_West",
        [local_to_world(-55.4, 71.8), local_to_world(lob_bl[0], 71.8), local_to_world(*lob_bl), local_to_world(*lob_fl), local_to_world(-55.4, _p_nw_v)],
        0.0, podium_top, mats["concrete_weathered"], collection=col,
    )
    add_polygon_prism(
        "Complex_Podium_East",
        [local_to_world(lob_br[0], 71.8), local_to_world(-1.0, 71.8), local_to_world(-1.0, _p_ne_v), local_to_world(*lob_fr), local_to_world(*lob_br)],
        0.0, podium_top, mats["concrete_weathered"], collection=col,
    )
    add_polygon_prism(
        "Complex_Podium_CenterBack",
        [local_to_world(lob_bl[0], 71.8), local_to_world(lob_br[0], 71.8), local_to_world(*lob_br), local_to_world(*lob_bl)],
        0.0, podium_top, mats["concrete_weathered"], collection=col,
    )
    add_polygon_prism(
        "Complex_Podium_CenterOverSaguao",
        [local_to_world(*lob_bl), local_to_world(*lob_br), local_to_world(*lob_fr), local_to_world(*lob_fl)],
        3.95, podium_top, mats["concrete_weathered"], collection=col,
    )

    # Calçada oeste na João Pessoa (uniforme Z=0.150) + base comercial envolvente (trecho sul junto ao estádio em concreto bruto das garagens!)
    add_box("Complex_WestSidewalk", (-33.275, 1.30, 0.07), (4.15, 64.80, 0.16), mats["sidewalk"], parent=parent, collection=col)

    # Base comercial Oeste (João Pessoa: rx = -31.4, ry = -26.30 .. +33.40; os 4.7m sul em v=71.8..76.5 ficam em concreto aparente)
    w_face_x = -31.40
    w_mid_y, w_len_y = 3.55, 59.70
    # Quina branca contínua da esquina Gen. Neto x João Pessoa (ry = +31.40 .. +33.45, z = 0 .. 9.45m)
    add_box("Podium_WestConcreteVent", (w_face_x - 0.02, -28.75, 4.80), (0.10, 1.75, 2.20), mats["apt_dark"], parent=parent, collection=col)
    add_box("Podium_WestCornerPierN", (w_face_x - 0.14, 32.42, 4.725), (0.34, 2.05, 9.45), mats["white"], parent=parent, collection=col)
    add_box("Podium_WestCornerPierS", (w_face_x - 0.14, -22.25, 2.05), (0.34, 8.30, 4.10), mats["white"], parent=parent, collection=col)

    def _add_podium_bay_y(tag, cy_b, span_y, has_door=True):
        """Vitrine comercial na R. Dr. João Pessoa (z=0..4.10m) com vidro translúcido à frente do fundo interno + esquadrias pretas."""
        add_box(f"{tag}_Interior", (w_face_x - 0.04, cy_b, 2.05), (0.08, span_y, 3.96), mats["concrete_dark"], parent=parent, collection=col)
        add_box(f"{tag}_Kick", (w_face_x - 0.13, cy_b, 0.07), (0.14, span_y, 0.14), mats["black"], parent=parent, collection=col)
        add_box(f"{tag}_Glass", (w_face_x - 0.13, cy_b, 2.12), (0.08, span_y - 0.04, 3.92), mats["smoked_glass"], parent=parent, collection=col)
        add_box(f"{tag}_Transom", (w_face_x - 0.15, cy_b, 2.38), (0.10, span_y, 0.07), mats["black"], parent=parent, collection=col)
        n_m = max(2, int(round(span_y / 2.2)))
        for mi in range(n_m + 1):
            my = cy_b - span_y * 0.5 + (mi / float(n_m)) * span_y
            add_box(f"{tag}_Mul_{mi}", (w_face_x - 0.15, my, 2.12), (0.10, 0.07, 3.92), mats["black"], parent=parent, collection=col)
        if has_door:
            add_box(f"{tag}_DoorFrm", (w_face_x - 0.16, cy_b, 1.26), (0.11, 1.88, 2.24), mats["black"], parent=parent, collection=col)
            add_box(f"{tag}_DoorGls", (w_face_x - 0.17, cy_b, 1.25), (0.10, 1.72, 2.12), mats["glass_dark"], parent=parent, collection=col)
            for dh_s in (-0.08, 0.08):
                add_box(f"{tag}_DoorHdl_{dh_s:+.2f}", (w_face_x - 0.23, cy_b + dh_s, 1.12), (0.04, 0.03, 0.52), mats["steel_dark"], parent=parent, collection=col)

    # 6 baias de lojas na João Pessoa (ry = -18.1 .. +31.4 -> ~8.25m cada com pilastras brancas de 0.58m!)
    w_bay_edges = [-18.10, -9.85, -1.60, 6.65, 14.90, 23.15, 31.40]
    for bi in range(len(w_bay_edges) - 1):
        y0, y1 = w_bay_edges[bi], w_bay_edges[bi + 1]
        _add_podium_bay_y(f"Podium_WestShop_{bi}", (y0 + y1) * 0.5, (y1 - y0) - 0.56, has_door=(bi >= 1))
        add_box(f"Podium_WestPil_{bi}", (w_face_x - 0.14, y0, 2.05), (0.34, 0.58, 4.10), mats["white"], parent=parent, collection=col)
    add_box("Podium_WestPil_End", (w_face_x - 0.14, w_bay_edges[-1], 2.05), (0.34, 0.58, 4.10), mats["white"], parent=parent, collection=col)

    # Faixa branca larga sobre lojas (4.10..6.00) + janelas em fita do mezanino (6.00..7.80) + topo branco (7.80..9.45) + platibanda escura (9.45..10.75)
    add_box("Podium_WestBandMid", (w_face_x - 0.14, w_mid_y, 5.05), (0.36, w_len_y + 0.2, 1.90), mats["white"], parent=parent, collection=col)
    w_mezz_y0, w_mezz_y1 = -24.50, 31.40
    w_mezz_cy, w_mezz_len = (w_mezz_y0 + w_mezz_y1) * 0.5, w_mezz_y1 - w_mezz_y0
    add_box("Podium_WestMezzFrm", (w_face_x - 0.08, w_mezz_cy, 6.90), (0.18, w_mezz_len, 1.80), mats["apt_dark"], parent=parent, collection=col)
    add_box("Podium_WestMezzGlass", (w_face_x - 0.11, w_mezz_cy, 6.90), (0.14, w_mezz_len - 0.24, 1.66), mats["glass_dark"], parent=parent, collection=col)
    add_box("Podium_WestMezzHBar", (w_face_x - 0.13, w_mezz_cy, 7.22), (0.15, w_mezz_len - 0.12, 0.06), mats["black"], parent=parent, collection=col)
    for my_m in np.arange(w_mezz_y0 + 2.2, w_mezz_y1 - 0.5, 2.3):
        add_box(f"Podium_WestMezzMul_{my_m:.1f}", (w_face_x - 0.13, float(my_m), 6.90), (0.15, 0.08, 1.72), mats["black"], parent=parent, collection=col)
    add_box("Podium_WestTopWhite", (w_face_x - 0.14, w_mid_y, 8.625), (0.36, w_len_y + 0.25, 1.65), mats["white"], parent=parent, collection=col)
    add_box("Podium_WestTopTrim", (w_face_x - 0.18, w_mid_y, 10.10), (0.42, w_len_y + 0.30, 1.30), mats["apt_dark"], parent=parent, collection=col)
    add_box("Podium_WestHedge", (w_face_x + 0.65, w_mid_y + 1.0, podium_top + 0.28), (0.65, w_len_y - 3.0, 0.56), mats["ground_grass"], parent=parent, collection=col)

    # Base comercial Leste (voltada ao Posto RodOil em u = -1.0 -> rx = +23.0, indo até v = 71.8 colada à divisa!)
    e_face_x = 23.00
    add_box("Podium_EastTopWhite", (e_face_x + 0.10, 1.25, 8.625), (0.34, 64.60, 1.65), mats["white"], parent=parent, collection=col)
    add_box("Podium_EastTopTrim", (e_face_x + 0.14, 1.25, 10.10), (0.38, 64.65, 1.30), mats["apt_dark"], parent=parent, collection=col)
    add_box("Podium_EastHedge", (e_face_x - 0.65, w_mid_y + 1.0, podium_top + 0.28), (0.65, w_len_y - 3.0, 0.56), mats["ground_grass"], parent=parent, collection=col)

    # Base comercial Norte (Rua General Neto: u = -55.4 .. -1.0 -> rx = -31.4 .. +23.0, proporcional à foto 2!)
    n_cx = -4.2
    n_span_x = 54.4

    def _add_podium_bay_x(tag, cx_b, span_x):
        """Vitrine comercial na R. Gen. Neto (z=0..4.10m) com vidro escuro translúcido sobre fundo recuado + esquadrias + porta dupla."""
        add_box(f"{tag}_Interior", _np(cx_b, 0.04, 2.05), (span_x, 0.08, 3.96), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        add_box(f"{tag}_Kick", _np(cx_b, 0.13, 0.07), (span_x, 0.14, 0.14), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        add_box(f"{tag}_Glass", _np(cx_b, 0.13, 2.12), (span_x - 0.04, 0.08, 3.92), mats["smoked_glass"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        add_box(f"{tag}_Transom", _np(cx_b, 0.15, 2.38), (span_x, 0.10, 0.07), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        n_m = max(2, int(round(span_x / 2.1)))
        for mi in range(n_m + 1):
            mx_off = -span_x * 0.5 + (mi / float(n_m)) * span_x
            add_box(f"{tag}_Mul_{mi}", _np(cx_b + mx_off, 0.15, 2.12), (0.07, 0.10, 3.92), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        add_box(f"{tag}_DoorFrm", _np(cx_b, 0.16, 1.26), (1.88, 0.11, 2.24), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        add_box(f"{tag}_DoorGls", _np(cx_b, 0.17, 1.25), (1.72, 0.10, 2.12), mats["glass_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        for dh_s in (-0.08, 0.08):
            add_box(f"{tag}_DoorHdl_{dh_s:+.2f}", _np(cx_b + dh_s, 0.23, 1.12), (0.03, 0.04, 0.52), mats["steel_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)

    # Quinas brancas nas duas pontas da Gen. Neto (Oeste x João Pessoa e Leste x Posto)
    add_box("Podium_NorthCornerPierW", _np(-30.35, 0.14, 4.725), (2.10, 0.34, 9.45), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("Podium_NorthCornerPierE", _np(22.10, 0.14, 4.725), (1.80, 0.34, 9.45), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)

    # 3 lojas à esquerda do portal (-29.30 .. -8.60) e 3 lojas à direita (+2.20 .. +21.20)
    for wing_tag, edges in (("L", [-29.30, -22.40, -15.50, -8.60]), ("R", [2.20, 8.53, 14.86, 21.20])):
        for bi in range(len(edges) - 1):
            x0, x1 = edges[bi], edges[bi + 1]
            _add_podium_bay_x(f"Podium_NorthShop{wing_tag}_{bi}", (x0 + x1) * 0.5, (x1 - x0) - 0.56)
            add_box(f"Podium_NorthPil{wing_tag}_{bi}", _np(x0, 0.14, 2.05), (0.58, 0.34, 4.10), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        add_box(f"Podium_NorthPil{wing_tag}_End", _np(edges[-1], 0.14, 2.05), (0.58, 0.34, 4.10), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)

    # Faixa branca larga (4.10..6.00) + janelas em fita estreitas nas duas alas (6.00..7.80) + topo branco (7.80..9.45) + platibanda escura (9.45..10.75)
    add_box("Podium_NorthBandMid", _np(n_cx, 0.14, 5.05), (n_span_x + 0.2, 0.36, 1.90), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    for wing_tag, wx0, wx1 in (("L", -29.30, -8.60), ("R", 2.20, 21.20)):
        wcx, wlen = (wx0 + wx1) * 0.5, wx1 - wx0
        add_box(f"Podium_NorthMezzFrm_{wing_tag}", _np(wcx, 0.08, 6.90), (wlen, 0.18, 1.80), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        add_box(f"Podium_NorthMezzGlass_{wing_tag}", _np(wcx, 0.11, 6.90), (wlen - 0.24, 0.14, 1.66), mats["glass_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        add_box(f"Podium_NorthMezzHBar_{wing_tag}", _np(wcx, 0.13, 7.22), (wlen - 0.12, 0.15, 0.06), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        for mx_m in np.arange(wx0 + 2.1, wx1 - 0.5, 2.25):
            add_box(f"Podium_NorthMezzMul_{wing_tag}_{mx_m:.1f}", _np(float(mx_m), 0.13, 6.90), (0.08, 0.15, 1.72), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("Podium_NorthTopWhite", _np(n_cx, 0.14, 8.625), (n_span_x + 0.25, 0.36, 1.65), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("Podium_NorthTopTrim", _np(n_cx, 0.18, 10.10), (n_span_x + 0.30, 0.42, 1.30), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("Podium_NorthHedge", _np(n_cx, -0.65, podium_top + 0.28), (n_span_x - 1.2, 0.65, 0.56), mats["ground_grass"], rot_z=_gn_yaw_local, parent=parent, collection=col)

    # Portal de entrada real do Studio Xavante (40 R. Gen. Neto): pórtico recuado, letreiro Studio + PORTO 5, piso tátil, palmeiras, vidro "55" e Saguão caminhável!
    add_box("StudioX_PortalPierL", _np(port_x - 4.75, 0.16, 5.38), (1.30, 0.36, 10.75), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_PortalPierR", _np(port_x + 4.75, 0.16, 5.38), (1.30, 0.36, 10.75), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_PortalUpperDark", _np(port_x, 0.16, 8.20), (8.20, 0.34, 5.10), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_PortalMezzGlass", _np(port_x, 0.32, 6.90), (7.80, 0.10, 1.66), mats["glass_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    for pm_x in (-2.6, 0.0, 2.6):
        add_box(f"StudioX_PortalMezzMul_{pm_x:+.1f}", _np(port_x + pm_x, 0.34, 6.90), (0.08, 0.12, 1.72), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)

    # Faixa branca principal da entrada ("Studio / XAVANTE • RESIDENCE" no centro + "PORTO 5 / EMPREENDIMENTOS" à direita do observador!)
    add_box("StudioX_PortalFascia", _np(port_x, 0.18, 4.75), (8.60, 0.56, 1.80), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_3d_text("StudioX_Text", "Studio", _np(port_x + 0.65, 0.48, 4.92), (math.pi / 2.0, 0.0, math.pi + _gn_yaw_local), 0.78, mats["apt_dark"], extrude=0.025, parent=parent, collection=col)
    add_3d_text("StudioX_SubText", "XAVANTE • RESIDENCE", _np(port_x + 0.65, 0.48, 4.38), (math.pi / 2.0, 0.0, math.pi + _gn_yaw_local), 0.21, mats["apt_dark"], extrude=0.018, parent=parent, collection=col)
    add_3d_text("StudioX_PortoText", "PORTO", _np(port_x - 2.35, 0.48, 4.74), (math.pi / 2.0, 0.0, math.pi + _gn_yaw_local), 0.34, mats["apt_dark"], extrude=0.02, parent=parent, collection=col)
    add_3d_text("StudioX_Porto5Text", "5", _np(port_x - 3.22, 0.48, 4.74), (math.pi / 2.0, 0.0, math.pi + _gn_yaw_local), 0.38, mats["red_brasil"], extrude=0.02, parent=parent, collection=col)
    add_3d_text("StudioX_PortoSub", "EMPREENDIMENTOS", _np(port_x - 2.75, 0.48, 4.46), (math.pi / 2.0, 0.0, math.pi + _gn_yaw_local), 0.11, mats["apt_dark"], extrude=0.01, parent=parent, collection=col)

    # Alcova de entrada recuada (-3.35m) + piso nivelado à calçada (Z=0.152) + piso tátil amarelo + 4 vasos pretos com palmeiras
    add_box("StudioX_AlcoveCeiling", _np(port_x, -1.62, 3.92), (8.00, 3.72, 0.16), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_AlcoveWallL", _np(port_x - 4.00, -1.62, 1.95), (0.36, 3.72, 3.90), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_AlcoveWallR", _np(port_x + 4.00, -1.62, 1.95), (0.36, 3.72, 3.90), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_AlcoveFloor", _np(port_x, -1.45, 0.026), (8.00, 3.92, 0.252), mats["sidewalk"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_TactilePath", _np(port_x + 0.55, -0.75, 0.154), (0.50, 4.85, 0.008), mats["yellow_stair"], rot_z=_gn_yaw_local, parent=parent, collection=col)

    def _add_potted_palm(ptag, rx_p, off_p):
        add_box(f"{ptag}_Pot", _np(rx_p, off_p, 0.44), (0.40, 0.40, 0.58), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        add_cylinder(f"NoCollide_{ptag}_Stem", _np(rx_p, off_p, 0.86), 0.04, 0.36, mats["trunk"], 6, parent=parent, collection=col)
        for fi, (fx_o, fy_o, fz_o, f_mat) in enumerate((
            (0.0, 0.0, 1.15, mats["foliage"]),
            (-0.14, 0.08, 1.02, mats["foliage_dark"]),
            (0.14, -0.08, 1.05, mats["foliage"]),
        )):
            add_icosphere(f"NoCollide_{ptag}_Frond_{fi}", _np(rx_p + fx_o, off_p + fy_o, fz_o), 0.28, f_mat, subdivisions=1, scale=(1.20, 1.20, 0.72), parent=parent, collection=col)

    for p_idx, px_off in enumerate((-2.55, -1.48, 1.48, 2.55)):
        _add_potted_palm(f"StudioX_Planter_{p_idx}", port_x + px_off, -2.92)

    # Fachada de vidro recuada em off_out = -3.35m com vão aberto central (2.04 x 2.42m) para porta automática + bandeira veneziana + "55"
    add_box("StudioX_LobbyGlassL", _np(port_x - 2.42, -3.35, 2.00), (2.76, 0.05, 3.70), mats["pitch_win_glass"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_LobbyGlassR", _np(port_x + 2.42, -3.35, 2.00), (2.76, 0.05, 3.70), mats["pitch_win_glass"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_LobbyHead", _np(port_x, -3.35, 3.82), (7.64, 0.08, 0.08), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_DoorHeadBar", _np(port_x, -3.35, 2.57), (2.12, 0.08, 0.07), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    for lm_x in (-3.78, -2.42, -1.04, 1.04, 2.42, 3.78):
        add_box(f"StudioX_LobbyMul_{lm_x:+.2f}", _np(port_x + lm_x, -3.35, 2.00), (0.06, 0.08, 3.70), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    # Veneziana / brise horizontal sobre a porta dupla (conforme foto real) + número "55" à direita da porta
    add_box("StudioX_DoorTransomGlass", _np(port_x, -3.35, 3.19), (2.04, 0.04, 1.22), mats["pitch_win_glass"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    for lz in np.linspace(2.68, 3.70, 7):
        add_box(f"StudioX_DoorLouver_{lz:.2f}", _np(port_x, -3.34, float(lz)), (1.98, 0.05, 0.04), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_3d_text("StudioX_Number55", "55", _np(port_x - 1.28, -3.30, 2.06), (math.pi / 2.0, 0.0, math.pi + _gn_yaw_local), 0.22, mats["white"], extrude=0.015, parent=parent, collection=col)

    # Interior real caminhável do Saguão (off_out = -3.40 .. -12.15m, z = 0.154 .. 3.92m)
    add_box("StudioX_SaguaoFloor", _np(port_x, -7.78, 0.027), (8.00, 8.80, 0.254), mats["beige_tile"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_SaguaoCeiling", _np(port_x, -7.78, 3.92), (8.00, 8.80, 0.16), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_SaguaoWallL", _np(port_x - 3.98, -7.78, 2.02), (0.28, 8.80, 3.78), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_SaguaoWallR", _np(port_x + 3.98, -7.78, 2.02), (0.28, 8.80, 3.78), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_SaguaoBackWall_L", _np(port_x - 1.635, -12.06, 2.02), (4.73, 0.28, 3.78), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_SaguaoBackWall_R", _np(port_x + 3.085, -12.06, 2.02), (1.83, 0.28, 3.78), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_SaguaoBackWall_Hdr", _np(port_x + 1.45, -12.06, 3.182), (1.44, 0.28, 1.456), mats["white"], rot_z=_gn_yaw_local, parent=parent, collection=col)

    # Painéis ripados amadeirados nas laterais do saguão (visíveis pelo vidro na foto 1!) + coluna redonda branca + balcão portaria + elevadores
    for sx_w in (-1.0, 1.0):
        wx_s = port_x + sx_w * 3.80
        add_box(f"StudioX_WoodBack_{sx_w:+.0f}", _np(wx_s, -5.50, 1.98), (0.06, 3.60, 3.55), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
        for wo in np.arange(-7.10, -3.70, 0.34):
            add_box(f"StudioX_WoodSlat_{sx_w:+.0f}_{wo:.2f}", _np(wx_s - sx_w * 0.04, float(wo), 1.98), (0.05, 0.16, 3.50), mats["wood_timber"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_cylinder("StudioX_SaguaoColumnR", _np(port_x + 1.52, -4.85, 2.02), 0.26, 3.74, mats["white"], 16, parent=parent, collection=col)
    add_box("StudioX_PortariaDesk", _np(port_x - 2.25, -7.60, 0.62), (2.20, 0.72, 0.94), mats["wood_timber"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_PortariaTop", _np(port_x - 2.25, -7.60, 1.12), (2.28, 0.80, 0.07), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    # Elevador direito decorativo (-1.45) + Elevador esquerdo INTERATIVO REAL (+1.45) com vão aberto, botoeira, caixa LED e poço!
    add_box("StudioX_ElevFrame_-1.45", _np(port_x - 1.45, -11.88, 1.32), (1.36, 0.10, 2.34), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_ElevDoor_-1.45", _np(port_x - 1.45, -11.84, 1.28), (1.16, 0.06, 2.24), mats["aluminum"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    el_rx = port_x + 1.45
    add_box("StudioX_ElevFrameL", _np(el_rx - 0.76, -11.96, 1.304), (0.08, 0.26, 2.30), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_ElevFrameR", _np(el_rx + 0.76, -11.96, 1.304), (0.08, 0.26, 2.30), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_ElevFrameT", _np(el_rx, -11.96, 2.494), (1.60, 0.26, 0.08), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_LobbyCallPlate", _np(el_rx - 0.88, -11.91, 1.18), (0.12, 0.03, 0.28), mats["aluminum"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_LobbyCallBtn", _np(el_rx - 0.88, -11.89, 1.18), (0.045, 0.02, 0.045), mats["lamp"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_LobbyLedBox", _np(el_rx, -11.91, 2.66), (0.56, 0.06, 0.22), mats["black"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_ElevShaftFloor", _np(el_rx, -13.25, 0.027), (2.30, 2.40, 0.254), mats["beige_tile"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_ElevShaftWallL", _np(el_rx - 1.12, -13.25, 1.60), (0.14, 2.40, 3.10), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_ElevShaftWallR", _np(el_rx + 1.12, -13.25, 1.60), (0.14, 2.40, 3.10), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_ElevShaftWallB", _np(el_rx, -14.42, 1.60), (2.38, 0.14, 3.10), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    add_box("StudioX_ElevShaftTop", _np(el_rx, -13.25, 3.20), (2.38, 2.40, 0.14), mats["apt_dark"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    for lx_l in (-1.9, 1.9):
        for lo_l in (-5.6, -9.4):
            add_box(f"NoCollide_StudioX_LobbyLamp_{lx_l:+.1f}_{lo_l:.1f}", _np(port_x + lx_l, lo_l, 3.82), (1.20, 0.55, 0.05), mats["lamp"], rot_z=_gn_yaw_local, parent=parent, collection=col)
    for ip_x in (-2.95, 2.95):
        _add_potted_palm(f"StudioX_InPlanter_{ip_x:+.2f}", port_x + ip_x, -4.10)

    # DUAS TORRES GÊMEAS PROPORCIONAIS ATÉ O 2º VOMITÓRIO / TRAVE OESTE (u = -52.2..-29.8 e u = -24.6..-2.2, vão = 5.2m!)
    # 5 andares residenciais (5 * 3.05m = 15.25m, topo 27.35m) + terraço envidraçado + casa de máquinas escura + chaminés
    num_floors = 5
    floor_h = 3.05
    tower_h = num_floors * floor_h  # 15.25m
    towers = [
        ("Tower_West", -17.0, 2.0, 22.4, 53.4, tower_h, False),
        ("Tower_East", 10.6, 2.0, 22.4, 53.4, tower_h, True),
    ]

    def _add_side_window_cluster(tag, x_wall, y_c, fz_m, out_sign, span_len):
        """2 janelas retangulares brancas + faixa vertical escura central com janela pequena de banheiro (visíveis nas laterais e no vão!)."""
        for s_off in (-span_len * 0.28, span_len * 0.28):
            add_box(f"{tag}_WinFrm_{s_off:+.1f}", (x_wall + out_sign * 0.04, y_c + s_off, fz_m), (0.08, 2.35, 1.48), mats["white"], parent=parent, collection=col)
            add_box(f"{tag}_WinGls_{s_off:+.1f}", (x_wall + out_sign * 0.07, y_c + s_off, fz_m), (0.09, 2.08, 1.24), mats["glass_dark"], parent=parent, collection=col)
            add_box(f"{tag}_WinMul_{s_off:+.1f}", (x_wall + out_sign * 0.10, y_c + s_off, fz_m), (0.04, 0.07, 1.24), mats["white"], parent=parent, collection=col)
        add_box(f"{tag}_BathDark", (x_wall + out_sign * 0.03, y_c, fz_m), (0.06, 1.35, floor_h - 0.10), mats["apt_dark"], parent=parent, collection=col)
        add_box(f"{tag}_BathWin", (x_wall + out_sign * 0.06, y_c, fz_m + 0.15), (0.08, 0.72, 0.78), mats["glass_dark"], parent=parent, collection=col)

    def _add_balcony_bay_x(tag, cx_bay, y_face, out_sign, bay_w, fz_b, full_glazed=False):
        """Baia de sacada voltada para Norte (-/+) ou Sul (-) com cantos fechados nos dois lados até a parede/pilar."""
        fz_m = fz_b + floor_h * 0.5
        add_box(f"{tag}_BackWall", (cx_bay, y_face - out_sign * 0.08, fz_m), (bay_w, 0.22, floor_h - 0.12), mats["apt_dark"], parent=parent, collection=col)
        add_box(f"{tag}_Doors", (cx_bay, y_face + out_sign * 0.05, fz_m), (bay_w - 0.80, 0.12, floor_h - 0.42), mats["glass_dark"], parent=parent, collection=col)
        add_box(f"{tag}_DoorMul", (cx_bay, y_face + out_sign * 0.08, fz_m), (0.08, 0.14, floor_h - 0.42), mats["white"], parent=parent, collection=col)
        # Laje branca saliente + guarda-corpo frontal + retornos fechados nas duas extremidades
        add_box(f"{tag}_Slab", (cx_bay, y_face + out_sign * 0.68, fz_b + 0.13), (bay_w + 0.20, 1.38, 0.26), mats["white"], parent=parent, collection=col)
        rail_h = (floor_h - 0.34) if full_glazed else 1.02
        rail_z = fz_b + 0.26 + rail_h * 0.5
        add_box(f"{tag}_GlassRail", (cx_bay, y_face + out_sign * 1.32, rail_z), (bay_w + 0.06, 0.06, rail_h), mats["balcony_glass"], parent=parent, collection=col)
        add_box(f"{tag}_TopRail", (cx_bay, y_face + out_sign * 1.32, fz_b + 1.30), (bay_w + 0.14, 0.09, 0.07), mats["white"], parent=parent, collection=col)
        for p_frac in (-0.33, 0.0, 0.33):
            add_box(f"{tag}_Post_{p_frac:+.2f}", (cx_bay + p_frac * bay_w, y_face + out_sign * 1.31, fz_b + 0.78), (0.06, 0.08, 1.02), mats["white"], parent=parent, collection=col)
        # Retorno lateral nos dois cantos (da parede até o guarda-corpo frontal, sem fresta)
        for sx_e in (-1.0, 1.0):
            x_e = cx_bay + sx_e * (bay_w * 0.5)
            add_box(f"{tag}_SideGlass_{sx_e:+.0f}", (x_e, y_face + out_sign * 0.66, rail_z), (0.06, 1.32, rail_h), mats["balcony_glass"], parent=parent, collection=col)
            add_box(f"{tag}_SideRail_{sx_e:+.0f}", (x_e, y_face + out_sign * 0.66, fz_b + 1.30), (0.09, 1.38, 0.07), mats["white"], parent=parent, collection=col)
            add_box(f"{tag}_SidePost_{sx_e:+.0f}", (x_e, y_face + out_sign * 1.31, fz_b + 0.78), (0.08, 0.08, 1.04), mats["white"], parent=parent, collection=col)

    def _add_side_balcony_bay_y(tag, x_face, cy_bay, out_sign, bay_l, fz_b, depth=1.26):
        """Sacada longitudinal nas fachadas laterais com cantos fechados dos dois lados até a parede/pilar."""
        fz_m = fz_b + floor_h * 0.5
        add_box(f"{tag}_BackWall", (x_face - out_sign * 0.08, cy_bay, fz_m), (0.22, bay_l, floor_h - 0.12), mats["apt_dark"], parent=parent, collection=col)
        add_box(f"{tag}_Doors", (x_face + out_sign * 0.05, cy_bay, fz_m), (0.12, bay_l - 0.80, floor_h - 0.42), mats["glass_dark"], parent=parent, collection=col)
        add_box(f"{tag}_Slab", (x_face + out_sign * (depth * 0.5), cy_bay, fz_b + 0.13), (depth + 0.04, bay_l + 0.20, 0.26), mats["white"], parent=parent, collection=col)
        rail_x = x_face + out_sign * (depth - 0.06)
        add_box(f"{tag}_GlassRail", (rail_x, cy_bay, fz_b + 0.78), (0.06, bay_l + 0.06, 1.02), mats["balcony_glass"], parent=parent, collection=col)
        add_box(f"{tag}_TopRail", (rail_x, cy_bay, fz_b + 1.30), (0.09, bay_l + 0.14, 0.07), mats["white"], parent=parent, collection=col)
        for p_frac in (-0.33, 0.0, 0.33):
            add_box(f"{tag}_Post_{p_frac:+.2f}", (rail_x - out_sign * 0.01, cy_bay + p_frac * bay_l, fz_b + 0.78), (0.08, 0.06, 1.02), mats["white"], parent=parent, collection=col)
        # Retorno lateral nos dois cantos (fechando o vão entre a parede e o guarda-corpo externo)
        ret_len = depth - 0.06
        ret_cx = x_face + out_sign * (ret_len * 0.5)
        for sy_e in (-1.0, 1.0):
            y_e = cy_bay + sy_e * (bay_l * 0.5)
            add_box(f"{tag}_SideGlass_{sy_e:+.0f}", (ret_cx, y_e, fz_b + 0.78), (ret_len, 0.06, 1.02), mats["balcony_glass"], parent=parent, collection=col)
            add_box(f"{tag}_SideRail_{sy_e:+.0f}", (ret_cx, y_e, fz_b + 1.30), (ret_len + 0.06, 0.09, 0.07), mats["white"], parent=parent, collection=col)
            add_box(f"{tag}_SidePost_{sy_e:+.0f}", (rail_x - out_sign * 0.01, y_e, fz_b + 0.78), (0.08, 0.08, 1.04), mats["white"], parent=parent, collection=col)

    for tname, tu, tv, tw, td, th, has_solar in towers:
        # Miolo estrutural em concreto claro off-white ligeiramente recuado para ressaltar molduras e relevos
        add_box(f"{tname}_Core", (tu, tv, podium_top + th * 0.5), (tw - 0.24, td - 0.24, th), mats["concrete"], parent=parent, collection=col)

        # Pilares externos creme/branco marcando as 4 quinas e molduras verticais dos 5 pavimentos
        for sx_p in (-1.0, 1.0):
            px_edge = tu + sx_p * (tw * 0.5 - 0.65)
            # Moldura sul voltada ao campo
            add_box(f"{tname}_FrameS_{sx_p:+.0f}", (px_edge, tv - td * 0.5 - 0.55, podium_top + th * 0.5), (1.30, 1.55, th + 0.24), mats["white"], parent=parent, collection=col)
            # Moldura norte voltada à Gen. Neto
            add_box(f"{tname}_FrameN_{sx_p:+.0f}", (px_edge, tv + td * 0.5 + 0.45, podium_top + th * 0.5), (1.85, 1.35, th + 0.24), mats["white"], parent=parent, collection=col)

        # Pilares centrais verticais escuros dividindo exatamente em 2 apartamentos por andar (Sul e Norte!)
        add_box(f"{tname}_CenterPierS", (tu, tv - td * 0.5 - 0.45, podium_top + th * 0.5), (2.20, 1.35, th), mats["apt_dark"], parent=parent, collection=col)
        add_box(f"{tname}_CenterPierN", (tu, tv + td * 0.5 + 0.55, podium_top + th * 0.5), (1.55, 1.55, th + 0.10), mats["apt_dark"], parent=parent, collection=col)
        for sx_n in (-1.0, 1.0):
            add_box(f"{tname}_OuterDarkN_{sx_n:+.0f}", (tu + sx_n * (tw * 0.5 - 2.10), tv + td * 0.5 + 0.55, podium_top + th * 0.5), (1.05, 1.55, th + 0.10), mats["apt_dark"], parent=parent, collection=col)

        # Divisores verticais das sacadas laterais (Oeste, Leste e vão interno!)
        for sx_side in (-1.0, 1.0):
            x_s = tu + sx_side * (tw * 0.5)
            for y_div in (-13.2, -4.4, 4.4, 13.2):
                add_box(f"{tname}_SidePier_{sx_side:+.0f}_{y_div:.0f}", (x_s + sx_side * 0.56, tv + y_div, podium_top + th * 0.5), (1.26, 0.72, th), mats["apt_dark"], parent=parent, collection=col)

        # 5 pavimentos residenciais completos em TODAS as 4 faces
        for fl in range(num_floors):
            fz_bot = podium_top + fl * floor_h
            fz_mid = fz_bot + floor_h * 0.5

            # 1) FACHADA SUL (CAMPOS / ARQUIBANCADA NORTE): 2 sacadas por andar fechadas até os pilares!
            for sx_b in (-1.0, 1.0):
                bx_s = tu + sx_b * 5.50
                _add_balcony_bay_x(f"{tname}_South_{fl}_{sx_b:+.0f}", bx_s, tv - td * 0.5, -1.0, 8.90, fz_bot, full_glazed=(fl in (0, 2)))

            # 2) FACHADA NORTE (RUA GENERAL NETO): 2 sacadas por andar fechadas até a moldura escura!
            for sx_b in (-1.0, 1.0):
                bx_n = tu + sx_b * 4.68
                _add_balcony_bay_x(f"{tname}_North_{fl}_{sx_b:+.0f}", bx_n, tv + td * 0.5, +1.0, 7.88, fz_bot, full_glazed=(fl == 4))

            # 3) FACHADA EXTERNA (JOÃO PESSOA para Tower_West / JUSCELINO para Tower_East): janelas nas pontas + sacada central fechada nos cantos!
            ext_sign = -1.0 if tname == "Tower_West" else +1.0
            x_ext = tu + ext_sign * (tw * 0.5)
            _add_side_window_cluster(f"{tname}_ExtWinN_{fl}", x_ext, tv + td * 0.5 - 6.6, fz_mid, ext_sign, 7.6)
            _add_side_window_cluster(f"{tname}_ExtWinS_{fl}", x_ext, tv - td * 0.5 + 6.6, fz_mid, ext_sign, 7.6)
            for cy_sb in (-8.8, 0.0, 8.8):
                _add_side_balcony_bay_y(f"{tname}_ExtBalc_{fl}_{cy_sb:.0f}", x_ext, tv + cy_sb, ext_sign, 8.16, fz_bot)

            # 4) FACHADA INTERNA DO VÃO CENTRAL (uma torre olhando para a outra): janelas nas pontas + sacadas centrais fechadas nos cantos!
            int_sign = +1.0 if tname == "Tower_West" else -1.0
            x_int = tu + int_sign * (tw * 0.5)
            _add_side_window_cluster(f"{tname}_IntWinN_{fl}", x_int, tv + td * 0.5 - 6.8, fz_mid, int_sign, 7.2)
            _add_side_window_cluster(f"{tname}_IntWinS_{fl}", x_int, tv - td * 0.5 + 6.8, fz_mid, int_sign, 7.2)
            for cy_ib in (-8.8, 0.0, 8.8):
                _add_side_balcony_bay_y(f"{tname}_IntBalc_{fl}_{cy_ib:.0f}", x_int, tv + cy_ib, int_sign, 8.16, fz_bot, depth=0.85)

        # Terraço comum dos moradores voltado ao estádio + parapeito de vidro + chaminés + grande caixa d'água de concreto (Imagens 1 e 2)
        roof_z = podium_top + th
        z_deck = roof_z + 0.32
        add_box(f"{tname}_RoofSlab", (tu, tv - 0.65, roof_z + 0.16), (tw + 0.4, td + 1.55, 0.32), mats["white"], parent=parent, collection=col)
        # Piso claro do terraço aberto de convivência ao sul (y = -27.95 .. -17.50) e manta escura na cobertura técnica norte
        add_box(f"{tname}_TerraceFloor", (tu, tv - 22.725, z_deck + 0.02), (tw - 0.40, 10.45, 0.04), mats["concrete_weathered"], parent=parent, collection=col)
        add_box(f"{tname}_RoofDeck", (tu, tv + 4.50, z_deck + 0.015), (tw - 0.60, 44.00, 0.03), mats["concrete_dark"], parent=parent, collection=col)

        # Pilares brancos nas quinas frontais + mureta + parapeito de vidro dividido pela chaminé central sul
        ry_south_rail = tv - td * 0.5 - 1.32  # tv - 28.02 (alinhado às sacadas sul)
        for sx_c in (-1.0, 1.0):
            add_box(f"{tname}_TerraceCornerPier_{sx_c:+.0f}", (tu + sx_c * (tw * 0.5 - 0.65), ry_south_rail, z_deck + 0.59), (1.30, 0.34, 1.18), mats["white"], parent=parent, collection=col)

        # Chaminé central na frente sul do terraço com dutos duplos pretos + chapéus (Imagem 1)
        ch_sy = tv - td * 0.5 - 0.85
        add_box(f"{tname}_SouthChimneyShaft", (tu, ch_sy, z_deck + 1.28), (1.70, 1.05, 2.56), mats["concrete"], parent=parent, collection=col)
        add_box(f"{tname}_SouthChimneyCap", (tu, ch_sy, z_deck + 2.60), (1.84, 1.18, 0.09), mats["concrete_dark"], parent=parent, collection=col)
        for sx_f in (-0.34, 0.34):
            add_cylinder(f"{tname}_SouthFlue_{sx_f:+.2f}", (tu + sx_f, ch_sy, z_deck + 3.08), 0.16, 0.88, mats["apt_dark"], 10, parent=parent, collection=col)
            add_cylinder(f"{tname}_SouthFlueCap_{sx_f:+.2f}", (tu + sx_f, ch_sy, z_deck + 3.55), 0.25, 0.09, mats["black"], 10, parent=parent, collection=col)

        # Parapeito envidraçado frontal esquerdo e direito (flanqueando a chaminé central para visão dos torcedores)
        for sx_p in (-1.0, 1.0):
            seg_cx = tu + sx_p * 5.375
            seg_w = 8.95
            add_box(f"{tname}_TerraceCurbS_{sx_p:+.0f}", (seg_cx, ry_south_rail, z_deck + 0.11), (seg_w, 0.20, 0.22), mats["white"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceGlassS_{sx_p:+.0f}", (seg_cx, ry_south_rail, z_deck + 0.68), (seg_w, 0.06, 0.92), mats["balcony_glass"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceRailS_{sx_p:+.0f}", (seg_cx, ry_south_rail, z_deck + 1.16), (seg_w + 0.04, 0.09, 0.07), mats["white"], parent=parent, collection=col)
            for p_off in (-3.2, -1.1, 1.1, 3.2):
                add_box(f"{tname}_TerracePostS_{sx_p:+.0f}_{p_off:+.1f}", (seg_cx + p_off, ry_south_rail, z_deck + 0.68), (0.06, 0.08, 0.96), mats["white"], parent=parent, collection=col)

        # Retorno do parapeito de vidro nas laterais oeste/leste do terraço aberto + platibanda sólida no restante do telhado
        for sx_side in (-1.0, 1.0):
            rx_edge = tu + sx_side * (tw * 0.5 - 0.10)
            add_box(f"{tname}_TerraceCurbSide_{sx_side:+.0f}", (rx_edge, tv - 22.68, z_deck + 0.11), (0.20, 10.60, 0.22), mats["white"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceGlassSide_{sx_side:+.0f}", (rx_edge, tv - 22.68, z_deck + 0.68), (0.06, 10.50, 0.92), mats["balcony_glass"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceRailSide_{sx_side:+.0f}", (rx_edge, tv - 22.68, z_deck + 1.16), (0.09, 10.64, 0.07), mats["white"], parent=parent, collection=col)
            for py_s in (-25.8, -22.7, -19.6):
                add_box(f"{tname}_TerracePostSide_{sx_side:+.0f}_{py_s:.0f}", (rx_edge, tv + py_s, z_deck + 0.68), (0.08, 0.06, 0.96), mats["white"], parent=parent, collection=col)
            # Platibanda perimetral baixa nas laterais norte/centro (Imagem 2)
            add_box(f"{tname}_RoofParapetSide_{sx_side:+.0f}", (rx_edge, tv + 4.65, z_deck + 0.31), (0.26, 44.10, 0.62), mats["white"], parent=parent, collection=col)
            add_box(f"{tname}_RoofParapetCapSide_{sx_side:+.0f}", (rx_edge, tv + 4.65, z_deck + 0.65), (0.30, 44.16, 0.06), mats["apt_dark"], parent=parent, collection=col)
        add_box(f"{tname}_RoofParapetNorth", (tu, tv + td * 0.5 - 0.10, z_deck + 0.31), (tw + 0.10, 0.26, 0.62), mats["white"], parent=parent, collection=col)
        add_box(f"{tname}_RoofParapetCapNorth", (tu, tv + td * 0.5 - 0.10, z_deck + 0.65), (tw + 0.16, 0.30, 0.06), mats["apt_dark"], parent=parent, collection=col)

        # Área social do terraço: cobertura branca/pergolado gourmet + bancada + bancos + portas de acesso
        add_box(f"{tname}_TerracePergola", (tu, tv - 18.30, z_deck + 2.62), (12.80, 2.65, 0.16), mats["white"], parent=parent, collection=col)
        for sx_col in (-5.8, -2.0, 2.0, 5.8):
            add_box(f"{tname}_TerracePergolaPost_{sx_col:+.1f}", (tu + sx_col, tv - 19.45, z_deck + 1.30), (0.14, 0.14, 2.60), mats["apt_dark"], parent=parent, collection=col)
        add_box(f"{tname}_TerraceCounter", (tu, tv - 18.45, z_deck + 0.48), (4.60, 0.78, 0.96), mats["concrete_dark"], parent=parent, collection=col)
        add_box(f"{tname}_TerraceCounterTop", (tu, tv - 18.45, z_deck + 0.98), (4.72, 0.88, 0.06), mats["white"], parent=parent, collection=col)
        # Fechamento em vidro nos corredores laterais ao lado da caixa d'água para cercar o terraço com segurança
        for sx_div in (-1.0, 1.0):
            dx_c = tu + sx_div * 9.05
            add_box(f"{tname}_TerraceDivCurb_{sx_div:+.0f}", (dx_c, tv - 17.00, z_deck + 0.11), (3.90, 0.20, 0.22), mats["white"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceDivGlass_{sx_div:+.0f}", (dx_c, tv - 17.00, z_deck + 0.68), (3.86, 0.06, 0.92), mats["balcony_glass"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceDivRail_{sx_div:+.0f}", (dx_c, tv - 17.00, z_deck + 1.16), (3.94, 0.09, 0.07), mats["white"], parent=parent, collection=col)

        for sx_b in (-5.4, 5.4):
            add_box(f"{tname}_TerraceBench_{sx_b:+.1f}", (tu + sx_b, tv - 24.40, z_deck + 0.22), (3.40, 0.62, 0.44), mats["concrete_dark"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceBenchWood_{sx_b:+.1f}", (tu + sx_b, tv - 24.40, z_deck + 0.46), (3.44, 0.66, 0.06), mats["wood_timber"], parent=parent, collection=col)
            if tname == "Tower_West" and sx_b > 0:
                continue
            add_box(f"{tname}_TerraceDoorFrm_{sx_b:+.1f}", (tu + sx_b * 0.82, tv - 17.02, z_deck + 1.12), (1.35, 0.12, 2.24), mats["apt_dark"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceDoorGls_{sx_b:+.1f}", (tu + sx_b * 0.82, tv - 17.04, z_deck + 1.12), (1.12, 0.14, 2.08), mats["glass_dark"], parent=parent, collection=col)

        # GRANDE ESTRUTURA DE CONCRETO (CAIXA D'ÁGUA / CASA DE MÁQUINAS — Imagens 1 e 2)
        wt_w, wt_d, wt_h = 14.20, 14.40, 4.65
        wt_cy = tv - 9.80  # y = tv - 17.00 .. tv - 2.60
        if tname == "Tower_West":
            # Recorta o vão real do elevador na Tower_West (x = tu + 4.43, y = tv - 17.00) dando saída direta no terraço panorâmico!
            cx_el = tu + 4.43
            add_box(f"{tname}_WaterTankBlock_L", (tu - 1.875, wt_cy, z_deck + wt_h * 0.5), (10.45, wt_d, wt_h), mats["concrete_dark"], parent=parent, collection=col)
            add_box(f"{tname}_WaterTankBlock_R", (tu + 6.305, wt_cy, z_deck + wt_h * 0.5), (1.59, wt_d, wt_h), mats["concrete_dark"], parent=parent, collection=col)
            add_box(f"{tname}_WaterTankBlock_Back", (cx_el, tv - 8.62, z_deck + wt_h * 0.5), (2.16, 12.04, wt_h), mats["concrete_dark"], parent=parent, collection=col)
            add_box(f"{tname}_WaterTankBlock_Top", (cx_el, tv - 15.82, z_deck + 3.82), (2.16, 2.36, 1.66), mats["concrete_dark"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceElevShaftFloor", (cx_el, tv - 15.82, z_deck + 0.02), (2.20, 2.40, 0.04), mats["beige_tile"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceElevJambL", (cx_el - 0.90, tv - 16.92, z_deck + 1.50), (0.36, 0.16, 2.98), mats["concrete_dark"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceElevJambR", (cx_el + 0.90, tv - 16.92, z_deck + 1.50), (0.36, 0.16, 2.98), mats["concrete_dark"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceElevHdr", (cx_el, tv - 16.92, z_deck + 2.665), (1.44, 0.16, 0.65), mats["concrete_dark"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceElevFrameL", (cx_el - 0.76, tv - 16.98, z_deck + 1.19), (0.08, 0.22, 2.30), mats["apt_dark"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceElevFrameR", (cx_el + 0.76, tv - 16.98, z_deck + 1.19), (0.08, 0.22, 2.30), mats["apt_dark"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceElevFrameT", (cx_el, tv - 16.98, z_deck + 2.38), (1.60, 0.22, 0.08), mats["apt_dark"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceCallPlate", (cx_el - 0.88, tv - 17.04, z_deck + 1.06), (0.12, 0.03, 0.28), mats["aluminum"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceCallBtn", (cx_el - 0.88, tv - 17.06, z_deck + 1.06), (0.045, 0.02, 0.045), mats["lamp"], parent=parent, collection=col)
            add_box(f"{tname}_TerraceLedBox", (cx_el, tv - 17.04, z_deck + 2.52), (0.56, 0.06, 0.22), mats["black"], parent=parent, collection=col)
        else:
            add_box(f"{tname}_WaterTankBlock", (tu, wt_cy, z_deck + wt_h * 0.5), (wt_w, wt_d, wt_h), mats["concrete_dark"], parent=parent, collection=col)
        add_box(f"{tname}_WaterTankCoping", (tu, wt_cy, z_deck + wt_h + 0.11), (wt_w + 0.24, wt_d + 0.24, 0.22), mats["concrete_weathered"], parent=parent, collection=col)
        # Venezianas horizontais recuadas + pingadeiras de concreto na face sul (visíveis atrás da chaminé na Imagem 1)
        vz_off = 3.55 if tname == "Tower_West" else 2.98
        for sx_v in (-4.10, 4.10):
            add_box(f"{tname}_WaterTankVent_{sx_v:+.1f}", (tu + sx_v, tv - 17.02, z_deck + vz_off), (3.20, 0.10, 0.78), mats["apt_dark"], parent=parent, collection=col)
            add_box(f"{tname}_WaterTankHood_{sx_v:+.1f}", (tu + sx_v, tv - 17.20, z_deck + vz_off + 0.46), (3.48, 0.42, 0.14), mats["concrete_weathered"], parent=parent, collection=col)

        # Chaminé norte junto à Gen. Neto + blocos técnicos / dutos na cobertura norte (Imagem 2)
        ch_nx = tu + (-2.4 if tu < 0.0 else 2.4)
        ch_ny = tv + td * 0.44
        add_box(f"{tname}_NorthChimneyShaft", (ch_nx, ch_ny, z_deck + 1.00), (1.35, 0.72, 2.00), mats["concrete_weathered"], parent=parent, collection=col)
        for cx_flue in (-0.28, 0.28):
            add_cylinder(f"{tname}_NorthFlue_{cx_flue:+.2f}", (ch_nx + cx_flue, ch_ny, z_deck + 2.26), 0.14, 0.56, mats["apt_dark"], 8, parent=parent, collection=col)
            add_cylinder(f"{tname}_NorthFlueCap_{cx_flue:+.2f}", (ch_nx + cx_flue, ch_ny, z_deck + 2.56), 0.22, 0.07, mats["black"], 8, parent=parent, collection=col)
        for vy_idx, vy_u in enumerate((tv + 2.8, tv + 8.6, tv + 14.4, tv + 20.2)):
            for sx_u in (-4.4, 4.4):
                add_box(f"{tname}_RoofVentBox_{vy_idx}_{sx_u:+.1f}", (tu + sx_u, vy_u, z_deck + 0.36), (1.15, 0.85, 0.68), mats["concrete_dark"], parent=parent, collection=col)
                add_box(f"{tname}_RoofVentCap_{vy_idx}_{sx_u:+.1f}", (tu + sx_u, vy_u, z_deck + 0.72), (1.22, 0.92, 0.06), mats["concrete_weathered"], parent=parent, collection=col)


def build_gas_station_ne(mats, col):
    """
    Real NE Corner RodOil Gas Station (1533 Av. JK / 15-61 R. Gen. Neto — Street View):
    - Curb-cut driveway access ramps from Rua General Neto and Av. JK / Xavier Ferreira
    - White backdrop wall with red/yellow RodOil billboard & NW palm planter + dark Morales wall
    - 3-zone convenience store: West white wing w/ red alcove, center black-mullioned glass storefront,
      SE street-corner glass pavilion w/ raised 3-step black deck & outdoor tables
    - Full-forecourt canopy with red/gold/white RodOil fascia signs, white columns & SE corner tie-in
    - 4 fuel islands (4, 3, 2 along North + 1 forward SE) with sculpted yellow/red arches, numbered badges & multi-hose dispensers
    - NE curbed grass corner island with RodOil price totem, lime-green Saque e Pague kiosk & corner price boards
    """
    wx, wy = local_to_world(19.0, 118.5)
    parent = bpy.data.objects.new("Posto_RodOil_NE", None)
    col.objects.link(parent)
    parent.location = Vector((wx, wy, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, -PITCH_AZIMUTH_RAD), "XYZ")

    _gn_pts = [(-110.0, 193.0), (-87.5, 184.9), (-13.7, 157.7), (80.3, 125.5), (100.9, 120.1), (113.9, 116.5)]
    _xf_pts = [(75.8, 200.0), (80.3, 125.5), (81.3, 108.4), (92.7, -95.9), (98.1, -187.4), (100.2, -210.0)]

    def _off_seg(p0, p1, off):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        nx, ny = -dy / L, dx / L
        return (p0[0] + nx * off, p0[1] + ny * off), (p1[0] + nx * off, p1[1] + ny * off)

    def _ix2(a0, a1, b0, b1):
        dx1, dy1 = a1[0] - a0[0], a1[1] - a0[1]
        dx2, dy2 = b1[0] - b0[0], b1[1] - b0[1]
        det = dx1 * (-dy2) - dy1 * (-dx2)
        t = ((b0[0] - a0[0]) * (-dy2) - (b0[1] - a0[1]) * (-dx2)) / det
        return (a0[0] + t * dx1, a0[1] + t * dy1)

    _gn_s0, _gn_s1 = _off_seg(_gn_pts[2], _gn_pts[3], -7.65)
    _xf_w0, _xf_w1 = _off_seg(_xf_pts[1], _xf_pts[2], -11.05)
    posto_ne = _ix2(_gn_s0, _gn_s1, _xf_w0, _xf_w1)
    posto_nw = local_to_world(-1.0, 137.1)
    posto_sw = local_to_world(-1.0, 106.5)
    _se_ref_a, _se_b = local_to_world(-1.0, 106.5), local_to_world(45.0, 106.5)
    _xf_w2a, _xf_w2b = _off_seg(_xf_pts[2], _xf_pts[3], -11.05)
    posto_se = _ix2(_se_ref_a, _se_b, _xf_w2a, _xf_w2b)
    add_polygon_prism("Posto_Pad", [posto_sw, posto_se, posto_ne, posto_nw], 0.0, 0.150, mats["concrete"], collection=col)

    def u_east_rel(v_abs):
        return (24.87 + ((137.4 - v_abs) / 30.9) * (37.88 - 24.87)) - 19.0

    # 0. RAMPAS REBAIXADAS DE ACESSO DE VEÍCULOS (Av. JK / Xavier Ferreira Leste & Rua General Neto Norte)
    def add_curb_driveway_ramp(tag, p_asph0, p_asph1, dir_in, depth_curb=0.72, z_low=0.020, z_high=0.150):
        """Sloped concrete driveway apron from street asphalt (z_low) up to sidewalk/lot level (z_high)."""
        dx, dy = p_asph1[0] - p_asph0[0], p_asph1[1] - p_asph0[1]
        rlen = math.hypot(dx, dy)
        ux, uy = dx / rlen, dy / rlen
        # Wing tapers (0.45m at each side edge) + main flat driveway apron
        nx_in, ny_in = dir_in
        a0 = p_asph0
        a1 = p_asph1
        b1 = (a1[0] + nx_in * depth_curb, a1[1] + ny_in * depth_curb)
        b0 = (a0[0] + nx_in * depth_curb, a0[1] + ny_in * depth_curb)
        mesh = bpy.data.meshes.new(tag)
        obj = bpy.data.objects.new(tag, mesh)
        col.objects.link(obj)
        bm = bmesh.new()
        v_a0 = bm.verts.new((a0[0], a0[1], z_low))
        v_a1 = bm.verts.new((a1[0], a1[1], z_low))
        v_b1 = bm.verts.new((b1[0], b1[1], z_high))
        v_b0 = bm.verts.new((b0[0], b0[1], z_high))
        vb_a0 = bm.verts.new((a0[0], a0[1], 0.0))
        vb_a1 = bm.verts.new((a1[0], a1[1], 0.0))
        vb_b1 = bm.verts.new((b1[0], b1[1], 0.0))
        vb_b0 = bm.verts.new((b0[0], b0[1], 0.0))
        bm.faces.new((v_a0, v_a1, v_b1, v_b0))
        bm.faces.new((v_a0, v_b0, vb_b0, vb_a0))
        bm.faces.new((v_b1, v_a1, vb_a1, vb_b1))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        obj.data.materials.append(mats["concrete"])
        # Sidewalk paver strips leading onto the forecourt
        paver_in = (nx_in * 1.15, ny_in * 1.15)
        add_polygon_prism(f"{tag}_Apron", [b0, b1, (b1[0] + paver_in[0], b1[1] + paver_in[1]), (b0[0] + paver_in[0], b0[1] + paver_in[1])], 0.01, z_high + 0.004, mats["sidewalk"], collection=col)
        # Visual tapered concrete cheek triangles at left & right of ramp (ux, uy along edge)
        for sign_w, pt_e, pt_in in ((-1.0, a0, b0), (1.0, a1, b1)):
            w_pt = (pt_in[0] + ux * sign_w * 0.42, pt_in[1] + uy * sign_w * 0.42)
            w_a = (pt_e[0] + ux * sign_w * 0.42, pt_e[1] + uy * sign_w * 0.42)
            add_polygon_prism(f"{tag}_Wing_{sign_w:+.0f}", [pt_e, w_a, w_pt, pt_in], 0.0, z_high, mats["concrete_weathered"], collection=col)

    # Rampa Leste (Av. JK / Xavier Ferreira, v = 114.8..124.0): meio-fio rebaixado + travessia até o pátio
    _xf_c0, _xf_c1 = _off_seg(_xf_pts[1], _xf_pts[2], -4.60)
    _xf_dx, _xf_dy = _xf_c1[0] - _xf_c0[0], _xf_c1[1] - _xf_c0[1]
    _xf_l = math.hypot(_xf_dx, _xf_dy)
    _xf_in = (_xf_dy / _xf_l, -_xf_dx / _xf_l)  # points West into sidewalk & Posto
    def _xf_edge_at_v(v_q):
        w_t = local_to_world(35.0, v_q)
        return _ix2(_xf_c0, _xf_c1, w_t, local_to_world(45.0, v_q))
    add_curb_driveway_ramp("Posto_Ramp_East", _xf_edge_at_v(114.9), _xf_edge_at_v(123.9), _xf_in, depth_curb=0.88)

    # Rampa Norte (Rua General Neto, u = 11.4..22.2): meio-fio rebaixado direto para as bombas 2, 3, 4
    _gn_c0, _gn_c1 = _off_seg(_gn_pts[2], _gn_pts[3], -5.00)
    _gn_dx, _gn_dy = _gn_c1[0] - _gn_c0[0], _gn_c1[1] - _gn_c0[1]
    _gn_l = math.hypot(_gn_dx, _gn_dy)
    _gn_in = (_gn_dy / _gn_l, -_gn_dx / _gn_l)  # points South into sidewalk & Posto
    def _gn_edge_at_u(u_q):
        w_t = local_to_world(u_q, 136.0)
        return _ix2(_gn_c0, _gn_c1, w_t, local_to_world(u_q, 148.0))
    add_curb_driveway_ramp("Posto_Ramp_North", _gn_edge_at_u(22.2), _gn_edge_at_u(3.5), _gn_in, depth_curb=0.88)

    # 1. PAREDE BRANCA DO FUNDO (OESTE colada ao Studio Xavante em u=-0.8), MURO MORALES (SUL) & LOJA AMPLIADA
    add_box("Posto_WhiteBackWall", (-19.8, 3.30, 3.20), (0.38, 30.6, 6.40), mats["white"], parent=parent, collection=col)
    add_box("Posto_SouthMoralesWall", (-0.5, -12.0, 1.85), (38.6, 0.35, 3.70), mats["apt_dark"], parent=parent, collection=col)
    # Painel publicitário horizontal amarelo/vermelho RodOil na parede branca (atrás da Ilha 4!)
    add_box("Posto_PromoBoardBg", (-19.54, 2.5, 3.15), (0.14, 10.0, 2.15), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_PromoBoardGold", (-19.50, 2.5, 4.02), (0.16, 10.0, 0.42), mats["gold_accent"], parent=parent, collection=col)
    add_box("Posto_PromoBoardTrim", (-19.50, 2.5, 2.18), (0.16, 10.0, 0.22), mats["yellow_stair"], parent=parent, collection=col)
    add_3d_text("Posto_PromoTxt", "RodOil  COMBUSTIVEIS", (-19.40, 2.5, 3.12), (math.pi / 2.0, 0.0, math.pi / 2.0), 0.58, mats["white"], extrude=0.02, parent=parent, collection=col)

    # 1A) Ala Oeste da Loja = Garagem / Box Aberto sem porta/portão (u = -0.4..+7.6 -> rel x = -19.4..-11.4, v = 106.7..112.8 -> rel y = -11.8..-5.7)
    # Vão livre frontal de 4.20m x 3.10m (x = -17.50..-13.30, z = 0.15..3.25) para entrada franca de veículos (sem porta, portão ou canteiro)
    gx0, gx1 = -19.40, -11.40
    gy0, gy1 = -11.80, -5.70
    gw_tot, gd_tot, gh_tot = gx1 - gx0, gy1 - gy0, 4.56
    g_wall_t = 0.38
    g_open_w, g_open_h = 4.20, 3.25
    g_cx = 0.5 * (gx0 + gx1)
    g_ox0, g_ox1 = g_cx - g_open_w * 0.5, g_cx + g_open_w * 0.5
    # Paredes laterais, parede dos fundos e teto oco da garagem
    add_box("Posto_StoreWest_WallW", (gx0 + g_wall_t * 0.5, (gy0 + gy1) * 0.5, gh_tot * 0.5), (g_wall_t, gd_tot, gh_tot), mats["white"], parent=parent, collection=col)
    add_box("Posto_StoreWest_WallE", (gx1 - g_wall_t * 0.5, (gy0 + gy1) * 0.5, gh_tot * 0.5), (g_wall_t, gd_tot, gh_tot), mats["white"], parent=parent, collection=col)
    add_box("Posto_StoreWest_WallBack", (g_cx, gy0 + g_wall_t * 0.5, gh_tot * 0.5), (gw_tot - 2 * g_wall_t, g_wall_t, gh_tot), mats["white"], parent=parent, collection=col)
    add_box("Posto_StoreWest_Roof", (g_cx, (gy0 + gy1) * 0.5, gh_tot - 0.16), (gw_tot - 0.16, gd_tot - 0.16, 0.30), mats["concrete_dark"], parent=parent, collection=col)
    add_box("Posto_StoreWest_RoofTrimN", (g_cx, gy1 - 0.06, gh_tot - 0.06), (gw_tot, 0.12, 0.14), mats["white"], parent=parent, collection=col)
    add_box("Posto_StoreWest_RoofTrimW", (gx0 + 0.06, (gy0 + gy1) * 0.5, gh_tot - 0.06), (0.12, gd_tot, 0.14), mats["white"], parent=parent, collection=col)
    add_box("Posto_StoreWest_RoofTrimS", (g_cx, gy0 + 0.06, gh_tot - 0.06), (gw_tot, 0.12, 0.14), mats["white"], parent=parent, collection=col)
    # Piso interno nivelado ao pátio (z = 0.15)
    add_box("Posto_StoreWest_Floor", (g_cx, (gy0 + g_wall_t + gy1) * 0.5, 0.08), (gw_tot - 2 * g_wall_t, gd_tot - g_wall_t, 0.148), mats["concrete_dark"], parent=parent, collection=col)
    # Parede frontal com abertura livre (pilares Leste/Oeste + verga superior)
    pier_w = g_ox0 - gx0
    add_box("Posto_StoreWest_PierW", (gx0 + pier_w * 0.5, gy1 - g_wall_t * 0.5, gh_tot * 0.5), (pier_w, g_wall_t, gh_tot), mats["white"], parent=parent, collection=col)
    add_box("Posto_StoreWest_PierE", (gx1 - pier_w * 0.5, gy1 - g_wall_t * 0.5, gh_tot * 0.5), (pier_w, g_wall_t, gh_tot), mats["white"], parent=parent, collection=col)
    add_box("Posto_StoreWest_Header", (g_cx, gy1 - g_wall_t * 0.5, (g_open_h + gh_tot) * 0.5), (g_open_w, g_wall_t, gh_tot - g_open_h), mats["white"], parent=parent, collection=col)
    # Faixa superior vermelha RodOil (somente acima do vão / contornando as paredes sem fechar o vão)
    add_box("Posto_StoreWest_RedFasciaN", (g_cx, gy1 + 0.01, 4.02), (gw_tot + 0.08, 0.14, 0.56), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_StoreWest_RedFasciaW", (gx0 - 0.01, (gy0 + gy1) * 0.5, 4.02), (0.10, gd_tot + 0.08, 0.56), mats["red_brasil"], parent=parent, collection=col)
    # Moldura vermelha aberta ao redor da entrada da garagem + luminária interna no teto
    add_box("Posto_StoreWest_PortalTop", (g_cx, gy1 + 0.10, g_open_h + 0.18), (g_open_w + 0.68, 0.36, 0.36), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_StoreWest_PortalL", (g_ox0 - 0.17, gy1 + 0.10, (0.15 + g_open_h) * 0.5), (0.34, 0.36, g_open_h - 0.15), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_StoreWest_PortalR", (g_ox1 + 0.17, gy1 + 0.10, (0.15 + g_open_h) * 0.5), (0.34, 0.36, g_open_h - 0.15), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_StoreWest_GarageLight", (g_cx, (gy0 + gy1) * 0.5, gh_tot - 0.34), (2.20, 0.45, 0.05), mats["lamp"], parent=parent, collection=col)

    # 1B) Fachada envidraçada ampliada da Loja de Conveniência (rel x = -11.40..+8.60, rel y = -11.8..-5.7, com porta automática em +0.50..+2.90)
    sc_cx, sc_cy, sc_w, sc_d, sc_h = -1.4, -8.75, 20.0, 6.1, 4.45
    sx0, sx1 = sc_cx - sc_w * 0.5, sc_cx + sc_w * 0.5  # -11.40 .. +8.60
    sy0, sy1 = sc_cy - sc_d * 0.5, sc_cy + sc_d * 0.5  # -11.80 .. -5.70
    door_x0, door_x1, door_h = 0.50, 2.90, 2.55
    door_cx = 0.5 * (door_x0 + door_x1)  # +1.70 (u = 20.70, alinhado à porta automática deslizante!)

    # Piso nivelado ao pátio (z=0.152), parede dos fundos (Sul) e teto/forro oco da loja
    add_box("Posto_ShopFloor", (sc_cx, sc_cy + 0.16, 0.08), (sc_w, sc_d - 0.24, 0.148), mats["sidewalk"], parent=parent, collection=col)
    add_box("Posto_ShopWallBackOut", (sc_cx, sy0 + 0.14, sc_h * 0.5), (sc_w, 0.28, sc_h), mats["apt_dark"], parent=parent, collection=col)
    add_box("Posto_ShopWallBackIn", (sc_cx, sy0 + 0.34, sc_h * 0.5), (sc_w - 0.25, 0.14, sc_h - 0.10), mats["white"], parent=parent, collection=col)
    add_box("Posto_ShopWallW", (sx0 + 0.12, sc_cy, sc_h * 0.5), (0.24, sc_d, sc_h), mats["white"], parent=parent, collection=col)
    add_box("Posto_ShopRoof", (sc_cx, sc_cy, sc_h - 0.14), (sc_w, sc_d, 0.28), mats["apt_dark"], parent=parent, collection=col)
    add_box("Posto_ShopCeiling", (sc_cx, sc_cy + 0.14, 4.14), (sc_w - 0.10, sc_d - 0.32, 0.08), mats["white"], parent=parent, collection=col)
    for lx_shop in (-7.4, -2.8, 1.7, 5.8):
        add_box(f"Posto_ShopLED_{lx_shop:.1f}", (lx_shop, sc_cy + 0.3, 4.08), (2.20, 0.55, 0.05), mats["lamp"], parent=parent, collection=col)

    # Peitoris baixos esquerdo/direito + verga superior da fachada (vão rx = +0.50..+2.90 fica 100% aberto até z=2.55!)
    lw_w, rw_w = door_x0 - sx0, sx1 - door_x1
    lw_cx, rw_cx = sx0 + lw_w * 0.5, door_x1 + rw_w * 0.5
    add_box("Posto_ShopSillL", (lw_cx, sy1 - 0.10, 0.21), (lw_w, 0.24, 0.42), mats["apt_dark"], parent=parent, collection=col)
    add_box("Posto_ShopSillR", (rw_cx, sy1 - 0.10, 0.21), (rw_w, 0.24, 0.42), mats["apt_dark"], parent=parent, collection=col)
    add_box("Posto_ShopTopBand", (sc_cx, sy1 - 0.10, 3.88), (sc_w, 0.24, 1.15), mats["apt_dark"], parent=parent, collection=col)

    # Vitrines fumê esquerda e direita + bandeira de vidro acima da porta automática dupla
    add_box("Posto_ShopGlassL", (lw_cx, sy1 + 0.02, 1.86), (lw_w - 0.28, 0.08, 2.88), mats["smoked_glass"], parent=parent, collection=col)
    add_box("Posto_ShopGlassR", (rw_cx, sy1 + 0.02, 1.86), (rw_w - 0.28, 0.08, 2.88), mats["smoked_glass"], parent=parent, collection=col)
    add_box("Posto_ShopGlassTransom", (door_cx, sy1 + 0.02, 2.96), (door_x1 - door_x0, 0.08, 0.68), mats["smoked_glass"], parent=parent, collection=col)
    add_box("Posto_ShopDoorHeader", (door_cx, sy1 + 0.03, door_h + 0.06), (door_x1 - door_x0 + 0.16, 0.22, 0.16), mats["black"], parent=parent, collection=col)
    add_box("Posto_ShopDoorSensor", (door_cx, sy1 + 0.15, door_h + 0.09), (0.38, 0.06, 0.09), mats["steel_dark"], parent=parent, collection=col)
    add_box("Posto_ShopDoorSensorLED", (door_cx, sy1 + 0.185, door_h + 0.09), (0.06, 0.015, 0.03), mats["lime_green"], parent=parent, collection=col)

    for mx in (-11.10, -9.55, -8.00, -6.45, -4.90, -3.43, -1.97, -0.50, 0.46, 2.94, 3.90, 5.37, 6.83, 8.30):
        add_box(f"Posto_ShopMullionV_{mx:.2f}", (mx, sy1 + 0.04, 1.86), (0.09, 0.14, 2.94), mats["black"], parent=parent, collection=col)
    for mz in (1.05, 2.25):
        add_box(f"Posto_ShopMullionHL_{mz:.2f}", (lw_cx, sy1 + 0.04, mz), (lw_w - 0.24, 0.14, 0.08), mats["black"], parent=parent, collection=col)
        add_box(f"Posto_ShopMullionHR_{mz:.2f}", (rw_cx, sy1 + 0.04, mz), (rw_w - 0.24, 0.14, 0.08), mats["black"], parent=parent, collection=col)

    # Mobiliário interno da loja de conveniência (balcão de atendimento, geladeiras no fundo e gôndolas laterais deixando corredor central livre!)
    add_box("Posto_ShopCounterBase", (-7.6, -10.2, 0.60), (4.4, 0.85, 0.90), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_ShopCounterTop", (-7.6, -10.2, 1.09), (4.52, 0.96, 0.08), mats["white"], parent=parent, collection=col)
    add_box("Posto_ShopCoolerCab", (2.4, -11.05, 1.25), (9.6, 0.72, 2.20), mats["black"], parent=parent, collection=col)
    add_box("Posto_ShopCoolerIn", (2.4, -10.68, 1.32), (9.2, 0.06, 1.80), mats["white"], parent=parent, collection=col)
    add_box("Posto_ShopCoolerGlass", (2.4, -10.64, 1.32), (9.2, 0.04, 1.80), mats["smoked_glass"], parent=parent, collection=col)
    for gx_sh in (-7.6, -3.2, 5.8):
        add_box(f"Posto_ShopGondola_{gx_sh:.1f}", (gx_sh, -8.3, 0.85), (2.8, 0.75, 1.40), mats["concrete_dark"], parent=parent, collection=col)
        add_box(f"Posto_ShopGondolaTop_{gx_sh:.1f}", (gx_sh, -8.3, 1.58), (2.86, 0.80, 0.07), mats["red_brasil"], parent=parent, collection=col)

    add_box("Posto_ShopFasciaRed", (sc_cx, sc_cy + sc_d * 0.5 + 0.35, 3.90), (sc_w + 0.2, 0.85, 0.68), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_ShopFasciaWhite", (sc_cx, sc_cy + sc_d * 0.5 + 0.35, 4.38), (sc_w + 0.24, 0.90, 0.32), mats["white"], parent=parent, collection=col)
    shop_badge = add_plaque_box("Posto_ShopSignBadge", local_to_world(19.0 + door_cx, 118.5 + sc_cy + sc_d * 0.5 + 0.82) + (3.92,), 1.15, 0.04, 0.72, mats["rodoil_logo"], collection=col)
    shop_badge.rotation_euler = Euler((0.0, 0.0, math.pi - PITCH_AZIMUTH_RAD), "XYZ")
    # Canteiros verdes em frente à vitrine da loja (com passagem livre central para a porta!)
    for px_g, pw_g in ((-5.5, 10.4), (5.4, 4.2)):
        add_box(f"Posto_ShopLawn_{px_g:.1f}", (px_g, -4.85, 0.19), (pw_g, 1.30, 0.12), mats["ground_grass"], parent=parent, collection=col)
        add_box(f"Posto_ShopLawnCurb_{px_g:.1f}", (px_g, -4.18, 0.19), (pw_g + 0.14, 0.12, 0.14), mats["concrete_weathered"], parent=parent, collection=col)

    # 1C) Pavilhão de esquina SE OCO (integrado à loja!) + Deck elevado + 3 degraus pretos ALINHADOS NO ÂNGULO EXATO DA RUA / XAVABANDA (+22.83°)!
    street_ang = math.atan2(30.9, -13.01) - math.pi * 0.5  # +22.83° (exatamente paralelo à calçada e à frente da Xavabanda!)
    st_c, st_s = math.cos(street_ang), math.sin(street_ang)
    # Em coordenadas relativas de `parent` (centrado em 19.0, 118.5):
    def u_east_at_rely(ry):
        return u_east_rel(118.5 + ry)

    pav_x0_rel = 8.6  # junta exatamente na ponta leste de Posto_Shop (1.7 + 13.8*0.5 = 8.6)
    pav_y0, pav_y1 = -11.8, -5.7  # v = 106.7 (rente ao muro da Xavabanda!) até v = 112.8
    deck_outer_off = 0.96  # espaço de 0.96m antes da calçada para os 3 degraus
    deck_depth_u = 2.65
    pav_poly_rel = [
        (pav_x0_rel, pav_y0),
        (u_east_at_rely(pav_y0) - deck_outer_off - deck_depth_u, pav_y0),
        (u_east_at_rely(pav_y1) - deck_outer_off - deck_depth_u, pav_y1),
        (pav_x0_rel, pav_y1),
    ]
    pav_world_poly = [local_to_world(19.0 + px, 118.5 + py) for px, py in pav_poly_rel]
    add_polygon_prism("Posto_ShopSE_Floor", pav_world_poly, 0.01, 0.152, mats["sidewalk"], collection=col)
    add_polygon_prism("Posto_ShopSE_Ceiling", pav_world_poly, 4.10, 4.18, mats["white"], collection=col)
    add_polygon_prism("Posto_ShopSE_Roof", pav_world_poly, 4.18, sc_h, mats["apt_dark"], collection=col)

    pav_ne_x, pav_ne_y = pav_poly_rel[2]
    pav_se_x, pav_se_y = pav_poly_rel[1]
    pav_em_x, pav_em_y = 0.5 * (pav_se_x + pav_ne_x), 0.5 * (pav_se_y + pav_ne_y)
    pav_elen = math.hypot(pav_ne_x - pav_se_x, pav_ne_y - pav_se_y)
    pav_n_w = pav_ne_x - pav_x0_rel
    pav_s_w = pav_se_x - pav_x0_rel
    # Parede sul dos fundos, peitoril baixo, faixa superior e vitrine fumê translúcida do pavilhão SE
    add_box("Posto_ShopSE_BackOut", (pav_x0_rel + pav_s_w * 0.5, pav_y0 + 0.14, sc_h * 0.5), (pav_s_w, 0.28, sc_h), mats["apt_dark"], parent=parent, collection=col)
    add_box("Posto_ShopSE_BackIn", (pav_x0_rel + pav_s_w * 0.5 - 0.10, pav_y0 + 0.34, sc_h * 0.5), (pav_s_w - 0.35, 0.14, sc_h - 0.10), mats["white"], parent=parent, collection=col)
    add_box("Posto_ShopSE_SillN", (pav_x0_rel + pav_n_w * 0.5, pav_y1 - 0.10, 0.21), (pav_n_w, 0.24, 0.42), mats["apt_dark"], parent=parent, collection=col)
    add_box("Posto_ShopSE_BandN", (pav_x0_rel + pav_n_w * 0.5, pav_y1 - 0.10, 3.88), (pav_n_w, 0.24, 1.15), mats["apt_dark"], parent=parent, collection=col)
    add_box("Posto_ShopSE_SillE", (pav_em_x - st_c * 0.10, pav_em_y - st_s * 0.10, 0.21), (0.24, pav_elen, 0.42), mats["apt_dark"], rot_z=street_ang, parent=parent, collection=col)
    add_box("Posto_ShopSE_BandE", (pav_em_x - st_c * 0.10, pav_em_y - st_s * 0.10, 3.88), (0.24, pav_elen, 1.15), mats["apt_dark"], rot_z=street_ang, parent=parent, collection=col)
    add_box("Posto_ShopSE_CornerPostNE", (pav_ne_x - 0.08, pav_ne_y - 0.08, sc_h * 0.5), (0.26, 0.26, sc_h), mats["black"], parent=parent, collection=col)
    add_box("Posto_ShopSE_LED", (pav_x0_rel + pav_n_w * 0.45, sc_cy + 0.3, 4.08), (1.80, 0.55, 0.05), mats["lamp"], parent=parent, collection=col)

    add_box("Posto_ShopSE_GlassE", (pav_em_x + st_c * 0.03, pav_em_y + st_s * 0.03, 1.86), (0.08, pav_elen - 0.25, 2.88), mats["smoked_glass"], rot_z=street_ang, parent=parent, collection=col)
    for t_mul in np.linspace(-pav_elen * 0.48, pav_elen * 0.48, 5):
        add_box(f"Posto_ShopSE_MulE_{t_mul:.1f}", (pav_em_x - st_s * float(t_mul) + st_c * 0.05, pav_em_y + st_c * float(t_mul) + st_s * 0.05, 1.86), (0.14, 0.08, 2.94), mats["black"], rot_z=street_ang, parent=parent, collection=col)
    for mz in (1.05, 2.25):
        add_box(f"Posto_ShopSE_MulEH_{mz:.2f}", (pav_em_x + st_c * 0.05, pav_em_y + st_s * 0.05, mz), (0.14, pav_elen - 0.15, 0.08), mats["black"], rot_z=street_ang, parent=parent, collection=col)
    add_box("Posto_ShopSE_GlassN", (pav_x0_rel + pav_n_w * 0.5, pav_y1 + 0.02, 1.86), (pav_n_w - 0.25, 0.08, 2.88), mats["smoked_glass"], parent=parent, collection=col)
    add_box("Posto_ShopSE_FasciaRedN", (pav_x0_rel + pav_n_w * 0.5, pav_y1 + 0.35, 3.90), (pav_n_w + 0.10, 0.85, 0.68), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_ShopSE_FasciaWhiteN", (pav_x0_rel + pav_n_w * 0.5, pav_y1 + 0.35, 4.38), (pav_n_w + 0.14, 0.90, 0.32), mats["white"], parent=parent, collection=col)

    # Deck elevado trapezoidal alinhado à Xavabanda (Sul) e paralelo à rua (Leste +22.83°!) + 3 degraus paralelos à rua!
    deck_poly_rel = [
        (u_east_at_rely(pav_y0) - deck_outer_off - deck_depth_u, pav_y0),
        (u_east_at_rely(pav_y0) - deck_outer_off, pav_y0),
        (u_east_at_rely(pav_y1) - deck_outer_off, pav_y1),
        (u_east_at_rely(pav_y1) - deck_outer_off - deck_depth_u, pav_y1),
    ]
    add_polygon_prism("Posto_Deck", [local_to_world(19.0 + px, 118.5 + py) for px, py in deck_poly_rel], 0.15, 0.56, mats["concrete_dark"], collection=col)
    add_polygon_prism("Posto_DeckRim", [local_to_world(19.0 + px, 118.5 + py) for px, py in deck_poly_rel], 0.54, 0.58, mats["black"], collection=col)
    for si in range(3):
        st_z = 0.15 + (si + 1) * 0.105
        out_s = 0.08 + si * 0.30
        step_poly_rel = [
            (u_east_at_rely(pav_y0) - deck_outer_off, pav_y0),
            (u_east_at_rely(pav_y0) - out_s, pav_y0),
            (u_east_at_rely(pav_y1) - out_s, pav_y1),
            (u_east_at_rely(pav_y1) - deck_outer_off, pav_y1),
        ]
        add_polygon_prism(f"Posto_DeckStepE_{si}", [local_to_world(19.0 + px, 118.5 + py) for px, py in step_poly_rel], 0.15, st_z, mats["black"], collection=col)
    # 3 jogos de mesas e banquetas alinhados ao ângulo da rua sobre o deck (sem pessoas!)
    deck_mid_y = 0.5 * (pav_y0 + pav_y1)
    deck_mid_x = u_east_at_rely(deck_mid_y) - deck_outer_off - deck_depth_u * 0.5
    for tx_off in (-1.80, 0.0, 1.80):
        tb_x = deck_mid_x - st_s * tx_off
        tb_y = deck_mid_y + st_c * tx_off
        add_box(f"Posto_TableTop_{tx_off:.1f}", (tb_x, tb_y, 1.24), (0.82, 0.92, 0.06), mats["wood_timber"], rot_z=street_ang, parent=parent, collection=col)
        add_box(f"Posto_TableLeg_{tx_off:.1f}", (tb_x, tb_y, 0.90), (0.14, 0.14, 0.66), mats["steel_dark"], rot_z=street_ang, parent=parent, collection=col)
        for sx_c in (-0.58, 0.58):
            ch_x = tb_x + st_c * sx_c
            ch_y = tb_y + st_s * sx_c
            add_box(f"Posto_ChairSeat_{tx_off:.1f}_{sx_c:+.1f}", (ch_x, ch_y, 0.98), (0.36, 0.40, 0.05), mats["wood_timber"], rot_z=street_ang, parent=parent, collection=col)
            add_box(f"Posto_ChairLeg_{tx_off:.1f}_{sx_c:+.1f}", (ch_x, ch_y, 0.77), (0.10, 0.10, 0.42), mats["steel_dark"], rot_z=street_ang, parent=parent, collection=col)

    # 2. COBERTURA INTEGRADA COM RECORTE REAL EM FRENTE À GARAGEM/LUBRICENTER (idêntico à foto 61 R. Gen. Neto!)
    can_z_bot, can_z_top = 5.15, 6.14
    def _u_can_east(v_abs):
        # Borda Leste reta paralela à Av. JK indo de SE (v=106.8, -1.25m da calçada) até NE (v=130.2, -2.15m da calçada -> livre do totem!)
        t_v = (v_abs - 106.8) / (130.2 - 106.8)
        u_se = 19.0 + u_east_rel(106.8) - 1.25
        u_ne = 19.0 + u_east_rel(130.2) - 2.15
        return u_se + t_v * (u_ne - u_se)

    can_uv_pts = [
        (7.6, 106.8),                   # 0: Sul-Oeste (encontro garagem / loja ampliada)
        (_u_can_east(106.8), 106.8),    # 1: Sul-Leste (esquina SE alinhada à Xavabanda)
        (_u_can_east(123.8), 123.8),    # 2: colinear Leste na altura do recorte sobre a bomba 4
        (_u_can_east(130.2), 130.2),    # 3: Norte-Leste (afastado >2.2m do totem!)
        (4.2, 130.8),                   # 4: Norte-Oeste (cobre bomba 4 ampliada até o pátio oeste)
        (4.2, 123.8),                   # 5: ponta SW da aba Norte (sobre bomba 4)
        (7.6, 123.8),                   # 6: canto interno do recorte em frente à garagem!
    ]
    can_world_pts = [local_to_world(u, v) for u, v in can_uv_pts]

    def _add_cutout_canopy_layer(name, z_b, z_t, mat):
        mesh = bpy.data.meshes.new(name)
        obj = bpy.data.objects.new(name, mesh)
        col.objects.link(obj)
        bm = bmesh.new()
        bv = [bm.verts.new((p[0], p[1], z_b)) for p in can_world_pts]
        tv = [bm.verts.new((p[0], p[1], z_t)) for p in can_world_pts]
        # Decomposição exata em 2 polígonos estritamente convexos: corpo principal (sobre loja/pátio/bomba 1) + aba Norte (sobre bombas 4,3,2)
        for idxs in ((0, 1, 2, 6), (5, 6, 2, 3, 4)):
            bm.faces.new(list(reversed([bv[i] for i in idxs])))
            bm.faces.new([tv[i] for i in idxs])
        n_p = len(can_world_pts)
        for i in range(n_p):
            j = (i + 1) % n_p
            bm.faces.new((bv[i], bv[j], tv[j], tv[i]))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(mesh)
        bm.free()
        obj.data.materials.append(mat)
        return obj

    _add_cutout_canopy_layer("Posto_CanopyCeiling", can_z_bot, can_z_bot + 0.18, mats["white"])
    _add_cutout_canopy_layer("Posto_CanopyRed", can_z_bot + 0.16, can_z_top, mats["red_brasil"])
    _add_cutout_canopy_layer("Posto_CanopyBotTrim", can_z_bot - 0.04, can_z_bot + 0.05, mats["white"])

    # Painéis centrais brancos RodOil com detalhe curvado bege/ouro na Av. JK (Leste), Gen. Neto (Norte) e esquina SE!
    for f_tag, p_a_uv, p_b_uv, sign_span in (
        ("East", can_uv_pts[1], can_uv_pts[3], 11.4),
        ("North", can_uv_pts[3], can_uv_pts[4], 10.6),
        ("SouthSE", (30.5, 106.8), can_uv_pts[1], 5.2),
    ):
        au, av = p_a_uv
        bu, bv = p_b_uv
        du, dv = bu - au, bv - av
        flen = math.hypot(du, dv)
        ux, uy = du / flen, dv / flen
        onx, ony = uy, -ux
        mu_rel = (au + bu) * 0.5 - 19.0
        mv_rel = (av + bv) * 0.5 - 118.5
        fyaw = math.atan2(dv, du)
        is_small = (f_tag == "SouthSE")
        # Friso bege/dourado curvo atrás da placa branca RodOil
        add_box(
            f"Posto_SignSwoop_{f_tag}",
            (mu_rel + onx * 0.05, mv_rel + ony * 0.05, (can_z_bot + can_z_top) * 0.5 + 0.04),
            (sign_span + 1.2, 0.11, (can_z_top - can_z_bot) + 0.04),
            mats["gold_accent"],
            rot_z=fyaw,
            parent=parent,
            collection=col,
            bevel=0.04,
        )
        add_box(
            f"Posto_SignPanel_{f_tag}",
            (mu_rel + onx * 0.09, mv_rel + ony * 0.09, (can_z_bot + can_z_top) * 0.5 + 0.06),
            (sign_span, 0.14, (can_z_top - can_z_bot) + 0.12),
            mats["white"],
            rot_z=fyaw,
            parent=parent,
            collection=col,
            bevel=0.04,
        )
        badge_off = -1.45 if is_small else -2.35
        bx_r = mu_rel + ux * badge_off + onx * 0.18
        by_r = mv_rel + uy * badge_off + ony * 0.18
        logo_s = 0.68 if is_small else 0.84
        logo_p = add_plaque_box(
            f"Posto_FasciaLogo_{f_tag}",
            local_to_world(19.0 + bx_r, 118.5 + by_r) + (can_z_bot + 0.56,),
            logo_s,
            0.03,
            logo_s,
            mats["rodoil_logo"],
            collection=col,
        )
        logo_p.rotation_euler = Euler((0.0, 0.0, fyaw - PITCH_AZIMUTH_RAD), "XYZ")
        tx_r = mu_rel + ux * (0.55 if is_small else 0.90) + onx * 0.20
        ty_r = mv_rel + uy * (0.55 if is_small else 0.90) + ony * 0.20
        add_3d_text(
            f"Posto_RodOil_{f_tag}",
            "RodOil",
            (tx_r, ty_r, can_z_bot + 0.56),
            (math.pi / 2.0, 0.0, fyaw),
            0.50 if is_small else 0.66,
            mats["red_brasil"],
            extrude=0.03,
            parent=parent,
            collection=col,
        )

    # Luminárias LED brancas embutidas no forro da cobertura sobre cada pista de abastecimento e calçada da loja
    for (lu_v, lv_v) in ((8.0, 127.6), (15.5, 127.0), (23.0, 126.2), (25.4, 117.4), (26.2, 121.0), (15.5, 113.0), (27.5, 112.0)):
        add_box(f"Posto_LED_{lu_v:.0f}_{lv_v:.0f}", (lu_v - 19.0, lv_v - 118.5, can_z_bot - 0.02), (2.4, 1.15, 0.05), mats["lamp"], parent=parent, collection=col)

    # 3. 4 ILHAS RODOIL REAIS (4, 3, 2 AO NORTE + 1 NA BAIA SE) DISTRIBUÍDAS NO PÁTIO AMPLIADO COM PÓRTICO EM "Γ" E BOMBAS DETALHADAS
    islands_uv = [
        (4, 8.0, 127.6),
        (3, 15.5, 127.0),
        (2, 23.0, 126.2),
        (1, 25.4, 117.4),
    ]

    def _add_hose_curve(h_name, p0, p_ctrl, p1, radius, mat, segs=6):
        pts = []
        for si in range(segs + 1):
            t = si / segs
            u_t = 1.0 - t
            pts.append(Vector((
                u_t * u_t * p0[0] + 2.0 * u_t * t * p_ctrl[0] + t * t * p1[0],
                u_t * u_t * p0[1] + 2.0 * u_t * t * p_ctrl[1] + t * t * p1[1],
                u_t * u_t * p0[2] + 2.0 * u_t * t * p_ctrl[2] + t * t * p1[2],
            )))
        for si in range(segs):
            a, b = pts[si], pts[si + 1]
            d = b - a
            seg_l = d.length
            if seg_l < 1e-4:
                continue
            mid = (a + b) * 0.5
            rot_e = Vector((0.0, 0.0, 1.0)).rotation_difference(d.normalized()).to_euler()
            add_cylinder(f"{h_name}_{si}", (mid.x, mid.y, mid.z), radius, seg_l + radius * 0.6, mat, 6, rot=(rot_e.x, rot_e.y, rot_e.z), parent=parent, collection=col)

    for isl_id, iu, iv in islands_uv:
        ix, iy = iu - 19.0, iv - 118.5
        # Ilha de concreto elevada com borda amarela (sem barreiras tubulares exageradas nas pontas, fiel à foto real!)
        add_box(f"Posto_Island_{isl_id}", (ix, iy, 0.22), (1.28, 3.60, 0.20), mats["concrete_dark"], parent=parent, collection=col)
        add_box(f"Posto_IslandRim_{isl_id}", (ix, iy, 0.17), (1.36, 3.68, 0.12), mats["yellow_stair"], parent=parent, collection=col, bevel=0.02)

        # Coluna branca quadrada da cobertura na ponta sul da ilha + armário metálico cinza + extintor vermelho + lixeira
        add_box(f"Posto_Col_{isl_id}", (ix, iy - 1.38, can_z_bot * 0.5 + 0.08), (0.36, 0.36, can_z_bot - 0.10), mats["white"], parent=parent, collection=col, bevel=0.025)
        add_box(f"Posto_ColCabinet_{isl_id}", (ix, iy - 1.02, 0.84), (0.44, 0.34, 1.08), mats["aluminum"], parent=parent, collection=col, bevel=0.015)
        add_cylinder(f"Posto_Extinguisher_{isl_id}", (ix + 0.24, iy - 1.38, 1.32), 0.085, 0.48, mats["red_brasil"], 10, parent=parent, collection=col)
        add_cylinder(f"Posto_ExtinguisherCap_{isl_id}", (ix + 0.24, iy - 1.38, 1.59), 0.035, 0.07, mats["black"], 8, parent=parent, collection=col)
        add_box(f"Posto_IslandBin_{isl_id}", (ix - 0.24, iy - 1.06, 0.58), (0.28, 0.28, 0.54), mats["black"], parent=parent, collection=col, bevel=0.02)

        # Pórtico RodOil em formato de "Γ" (coluna amarela arredondada na ponta Norte + testeira vermelha com topo amarelo conectada à coluna branca!)
        add_box(f"Posto_ArchPillar_{isl_id}", (ix, iy + 1.38, 1.79), (0.96, 0.34, 3.30), mats["yellow_stair"], parent=parent, collection=col, bevel=0.06)
        add_box(f"Posto_ArchInnerStrip_{isl_id}", (ix, iy + 1.19, 1.50), (0.98, 0.06, 2.38), mats["red_brasil"], parent=parent, collection=col)
        add_box(f"Posto_ArchTopYellow_{isl_id}", (ix, iy + 0.08, 3.36), (0.98, 2.94, 0.14), mats["yellow_stair"], parent=parent, collection=col, bevel=0.04)
        add_box(f"Posto_ArchRedHeader_{isl_id}", (ix, iy + 0.02, 2.98), (0.94, 2.74, 0.64), mats["red_brasil"], parent=parent, collection=col)

        for s_face, fx_off, rot_z_f in (("E", 0.485, math.pi / 2.0), ("W", -0.485, -math.pi / 2.0)):
            # Número branco grande (4, 3, 2, 1) no canto superior Norte da testeira vermelha + adesivo verde Flex + placa lateral na coluna amarela
            add_3d_text(f"Posto_IslNum_{isl_id}_{s_face}", str(isl_id), (ix + fx_off, iy + 0.96, 2.98), (math.pi / 2.0, 0.0, rot_z_f), 0.38, mats["white"], extrude=0.015, parent=parent, collection=col)
            add_box(f"Posto_ArchFlexBadge_{isl_id}_{s_face}", (ix + fx_off, iy - 0.12, 2.98), (0.03, 0.34, 0.28), mats["lime_green"], parent=parent, collection=col)
            add_box(f"Posto_ArchProdPlaque_{isl_id}_{s_face}", (ix + fx_off, iy - 0.62, 2.98), (0.02, 0.46, 0.20), mats["gold_accent"], parent=parent, collection=col)
            add_box(f"Posto_PillarStickerG_{isl_id}_{s_face}", (ix + fx_off * 1.01, iy + 1.38, 1.18), (0.02, 0.24, 0.24), mats["lime_green"], parent=parent, collection=col)
            add_box(f"Posto_PillarStickerY_{isl_id}_{s_face}", (ix + fx_off * 1.01, iy + 1.38, 1.54), (0.02, 0.24, 0.28), mats["gold_accent"], parent=parent, collection=col)

        # Bomba multiprodutos realista (pórtico inox alto até z=2.66m, gabinete hidráulico vermelho inferior, cabeçote eletrônico escuro c/ 3 visores LCD & teclado + 6 mangueiras curvas com bicos!)
        by_p = iy + 0.06
        add_box(f"Posto_PumpPlinth_{isl_id}", (ix, by_p, 0.33), (0.86, 1.24, 0.10), mats["black"], parent=parent, collection=col)
        # Colunas laterais altas de aço escovado até a testeira + travessa superior inox
        for dy_u in (-0.56, 0.56):
            add_box(f"Posto_PumpUpright_{isl_id}_{dy_u:+.2f}", (ix, by_p + dy_u, 1.50), (0.82, 0.12, 2.32), mats["aluminum"], parent=parent, collection=col, bevel=0.015)
            add_box(f"Posto_PumpHolsterBoot_{isl_id}_{dy_u:+.2f}", (ix, by_p + dy_u * 0.84, 1.76), (0.76, 0.16, 0.72), mats["concrete_dark"], parent=parent, collection=col)
        add_box(f"Posto_PumpTopValance_{isl_id}", (ix, by_p, 2.58), (0.86, 1.28, 0.16), mats["aluminum"], parent=parent, collection=col, bevel=0.02)

        # Gabinete hidráulico inferior vermelho c/ moldura lateral branca/prata + logo RodOil nas duas faces
        add_box(f"Posto_PumpLowerFrame_{isl_id}", (ix, by_p, 0.87), (0.80, 1.00, 0.98), mats["white"], parent=parent, collection=col)
        add_box(f"Posto_PumpLowerRed_{isl_id}", (ix, by_p, 0.87), (0.82, 0.92, 0.92), mats["red_brasil"], parent=parent, collection=col, bevel=0.012)
        add_box(f"Posto_PumpMidDivider_{isl_id}", (ix, by_p, 1.39), (0.84, 1.02, 0.06), mats["aluminum"], parent=parent, collection=col)

        # Cabeçote eletrônico preto recuado c/ 3 visores digitais empilhados, teclado e etiquetas de combustível
        add_box(f"Posto_PumpHeadBody_{isl_id}", (ix, by_p, 1.84), (0.74, 0.78, 0.84), mats["black"], parent=parent, collection=col, bevel=0.015)
        for sx_p in (-1.0, 1.0):
            f_x = ix + sx_p * 0.375
            # Placa RodOil pequena branca no painel vermelho inferior
            p_badge = add_plaque_box(
                f"Posto_PumpRodOil_{isl_id}_{sx_p:+.0f}",
                local_to_world(19.0 + ix + sx_p * 0.418, 118.5 + by_p) + (1.14,),
                0.38,
                0.02,
                0.18,
                mats["rodoil_logo"],
                collection=col,
            )
            p_badge.rotation_euler = Euler((0.0, 0.0, (math.pi * 0.5 if sx_p > 0 else -math.pi * 0.5) - PITCH_AZIMUTH_RAD), "XYZ")
            # Faixa de produtos (Gasolina/Etanol/Aditivada) + 3 janelas LCD reais + teclado
            for g_off, g_mat in ((-0.20, mats["gold_accent"]), (0.0, mats["lime_green"]), (0.20, mats["red_brasil"])):
                add_box(f"Posto_PumpGrade_{isl_id}_{sx_p:+.0f}_{g_off:+.1f}", (f_x, by_p + g_off, 2.16), (0.025, 0.16, 0.08), g_mat, parent=parent, collection=col)
            for lcd_i, lcd_z in enumerate((2.01, 1.86, 1.71)):
                add_box(f"Posto_PumpLCDFrame_{isl_id}_{sx_p:+.0f}_{lcd_i}", (f_x, by_p, lcd_z), (0.022, 0.44, 0.11), mats["steel_dark"], parent=parent, collection=col)
                add_box(f"Posto_PumpLCD_{isl_id}_{sx_p:+.0f}_{lcd_i}", (f_x + sx_p * 0.008, by_p, lcd_z), (0.015, 0.34, 0.072), mats["lamp"], parent=parent, collection=col)
            add_box(f"Posto_PumpKeypad_{isl_id}_{sx_p:+.0f}", (f_x, by_p, 1.54), (0.025, 0.24, 0.12), mats["aluminum"], parent=parent, collection=col)

            # 3 Mangueiras flexíveis em curva natural ligando o topo da bomba aos bicos coloridos nos coldres laterais!
            hx_side = ix + sx_p * 0.43
            for h_idx, (y_top, y_dip, y_noz, z_dip, noz_mat) in enumerate((
                (by_p + 0.50, by_p + 0.40, by_p + 0.48, 0.56, mats["red_brasil"]),
                (by_p + 0.34, by_p + 0.16, by_p + 0.36, 0.46, mats["lime_green"]),
                (by_p - 0.50, by_p - 0.36, by_p - 0.46, 0.62, mats["black"]),
            )):
                _add_hose_curve(
                    f"Posto_Hose_{isl_id}_{sx_p:+.0f}_{h_idx}",
                    (hx_side - sx_p * 0.03, y_top, 2.38),
                    (hx_side + sx_p * 0.11, y_dip, z_dip),
                    (hx_side - sx_p * 0.02, y_noz, 1.56),
                    0.016,
                    mats["black"],
                    segs=6,
                )
                # Bico/pistola de abastecimento encaixado no suporte
                add_box(f"Posto_Nozzle_{isl_id}_{sx_p:+.0f}_{h_idx}", (hx_side - sx_p * 0.02, y_noz, 1.68), (0.055, 0.09, 0.20), noz_mat, rot_x=math.radians(20 if y_noz > by_p else -20), parent=parent, collection=col)
                add_cylinder(f"Posto_NozzleSpout_{isl_id}_{sx_p:+.0f}_{h_idx}", (hx_side - sx_p * 0.04, y_noz, 1.80), 0.012, 0.14, mats["aluminum"], 6, rot=(math.radians(25 if y_noz > by_p else -25), 0.0, 0.0), parent=parent, collection=col)

    # Colunas brancas adicionais ao longo da fachada da loja + faixa amarela suspensa de preço ("6,49 / 6,29")
    for cname, cu, cv in (("SW", 8.0, 113.4), ("SE", _u_can_east(108.0) - 0.70, 108.0)):
        add_box(f"Posto_CornerCol_{cname}", (cu - 19.0, cv - 118.5, can_z_bot * 0.5 + 0.08), (0.40, 0.40, can_z_bot - 0.10), mats["white"], parent=parent, collection=col, bevel=0.025)
    # Faixa amarela suspensa próxima à entrada Leste (foto 1, 4 e 5)
    add_box("Posto_HangBanner_Price", (26.2 - 19.0, 121.6 - 118.5, 4.30), (0.09, 3.40, 0.82), mats["yellow_stair"], parent=parent, collection=col)
    add_box("Posto_HangBanner_BlackBox", (26.2 - 19.0, 121.6 - 118.5, 4.30), (0.12, 1.50, 0.56), mats["black"], parent=parent, collection=col)

    # 4. CANTEIRO VERDE COM MEIO-FIO NA ESQUINA NE + TOTEM RODOIL INDEPENDENTE (SEM ENCOSTAR NO TETO!) + SAQUE E PAGUE + CAVALETES
    grass_uv_pts = [
        (26.5, 124.8),
        (19.0 + u_east_rel(124.8) - 0.22, 124.8),
        (19.0 + u_east_rel(135.4) - 0.22, 135.4),
        (23.4, 135.4),
        (23.4, 131.6),
    ]
    add_polygon_prism("Posto_CornerGrass", [local_to_world(u, v) for u, v in grass_uv_pts], 0.0, 0.21, mats["ground_grass"], collection=col)
    for gi in range(len(grass_uv_pts)):
        ga, gb = grass_uv_pts[gi], grass_uv_pts[(gi + 1) % len(grass_uv_pts)]
        gl = math.hypot(gb[0] - ga[0], gb[1] - ga[1])
        gy = math.atan2(gb[1] - ga[1], gb[0] - ga[0])
        gm_w = local_to_world((ga[0] + gb[0]) * 0.5, (ga[1] + gb[1]) * 0.5)
        add_box(f"Posto_CornerGrassCurb_{gi}", (gm_w[0], gm_w[1], 0.14), (gl + 0.14, 0.18, 0.20), mats["concrete_weathered"], rot_z=gy - PITCH_AZIMUTH_RAD, collection=col)

    # Totem vertical RodOil arredondado INDEPENDENTE na esquina NE (folga > 2.2m da cobertura!)
    tot_ang = math.radians(-26.0)
    tot_x, tot_y = 25.15 - 19.0, 133.1 - 118.5
    add_box("Posto_TotemBaseRed", (tot_x, tot_y, 2.35), (1.76, 0.56, 4.50), mats["red_brasil"], rot_z=tot_ang, parent=parent, collection=col, bevel=0.08)
    add_box("Posto_TotemTopWhite", (tot_x, tot_y, 5.95), (1.82, 0.58, 2.80), mats["white"], rot_z=tot_ang, parent=parent, collection=col, bevel=0.14)
    add_box("Posto_TotemStripeY", (tot_x, tot_y, 4.55), (1.86, 0.60, 0.26), mats["yellow_stair"], rot_z=tot_ang, parent=parent, collection=col)
    for pi_slot, pz in enumerate((1.15, 1.85, 2.55, 3.25)):
        add_box(f"Posto_TotemPriceSlot_{pi_slot}", (tot_x, tot_y, pz), (1.30, 0.62, 0.48), mats["black"], rot_z=tot_ang, parent=parent, collection=col)
        add_box(f"Posto_TotemPriceLED_{pi_slot}", (tot_x, tot_y, pz), (0.98, 0.64, 0.24), mats["white"] if pi_slot < 3 else mats["lamp"], rot_z=tot_ang, parent=parent, collection=col)
    for side_s, soff in (("F", -0.31), ("B", 0.31)):
        tx_l = tot_x - soff * math.sin(tot_ang)
        ty_l = tot_y + soff * math.cos(tot_ang)
        add_3d_text(f"Posto_TotemTxt_{side_s}", "RodOil", (tx_l, ty_l, 5.55), (math.pi / 2.0, 0.0, tot_ang + (0.0 if soff < 0 else math.pi)), 0.36, mats["red_brasil"], extrude=0.02, parent=parent, collection=col)
        t_logo = add_plaque_box(
            f"Posto_TotemLogo_{side_s}",
            local_to_world(19.0 + tx_l, 118.5 + ty_l) + (6.45,),
            0.78,
            0.03,
            0.78,
            mats["rodoil_logo"],
            collection=col,
        )
        t_logo.rotation_euler = Euler((0.0, 0.0, tot_ang - PITCH_AZIMUTH_RAD + (0.0 if soff < 0 else math.pi)), "XYZ")

    # (Totem verde "saque pague" e cavaletes de preço removidos conforme solicitação do usuário)


def add_tree(name, x, y, height, radius, mats, col, rng=None, palm=False):
    if palm:
        # Palmeira realista com tronco anelado afilado + palmas arqueadas em 2 segmentos
        add_cylinder(f"{name}_PalmTrunk", (x, y, height * 0.45), 0.21, height * 0.90, mats["trunk"], segments=10, radius2=0.11, collection=col)
        add_icosphere(f"NoCollide_{name}_PalmHeart", (x, y, height * 0.90), 0.19, mats["foliage_dark"], subdivisions=1, scale=(1.0, 1.0, 0.8), collection=col)
        for ang_deg in range(0, 360, 45):
            rad = math.radians(ang_deg)
            ca, sa = math.cos(rad), math.sin(rad)
            f_len = radius * 0.95
            add_box(f"NoCollide_{name}_FrondA_{ang_deg}", (x + ca * f_len * 0.48, y + sa * f_len * 0.48, height * 0.93), (f_len, 0.36, 0.08), mats["foliage"], rot_y=math.radians(-14), rot_z=rad, bevel=0.02, collection=col)
            add_box(f"NoCollide_{name}_FrondB_{ang_deg}", (x + ca * f_len * 1.15, y + sa * f_len * 1.15, height * 0.86), (f_len * 0.72, 0.26, 0.06), mats["foliage_dark"], rot_y=math.radians(22), rot_z=rad, bevel=0.015, collection=col)
        return
    r_bot = max(0.18, radius * 0.12)
    add_cylinder(f"{name}_Trunk", (x, y, height * 0.30), r_bot, height * 0.62, mats["trunk"], segments=10, radius2=r_bot * 0.56, collection=col)
    for b_idx, (ba, tilt) in enumerate(((0.4, 0.45), (2.5, -0.40), (-1.7, 0.38))):
        bx = x + math.cos(ba) * radius * 0.24
        by = y + math.sin(ba) * radius * 0.24
        add_cylinder(f"{name}_Branch_{b_idx}", (bx, by, height * 0.58), r_bot * 0.45, height * 0.28, mats["trunk"], segments=6, radius2=r_bot * 0.22, rot=(math.sin(ba) * tilt, math.cos(ba) * tilt, 0.0), collection=col)
    foliage_mat = mats["foliage_dark"] if (rng and rng.random() < 0.45) else mats["foliage"]
    foliage_alt = mats["foliage"] if foliage_mat == mats["foliage_dark"] else mats["foliage_dark"]
    lobes = [
        (0.0, 0.0, height * 0.78, 0.96, foliage_mat),
        (radius * 0.42, radius * 0.26, height * 0.68, 0.72, foliage_alt),
        (-radius * 0.40, -radius * 0.22, height * 0.70, 0.74, foliage_mat),
        (radius * 0.20, -radius * 0.38, height * 0.72, 0.66, foliage_alt),
        (-radius * 0.26, radius * 0.36, height * 0.86, 0.62, foliage_mat),
    ]
    for k, (ox, oy, oz, rf, fmat) in enumerate(lobes):
        add_icosphere(f"NoCollide_{name}_Leaf_{k}", (x + ox, y + oy, oz), radius * rf, fmat, subdivisions=2, scale=(1.08, 1.02, 0.82), collection=col, smooth=True)


def add_vehicle(name, x, y, yaw, kind, paint_mat, mats, col):
    parent = bpy.data.objects.new(name, None)
    col.objects.link(parent)
    parent.location = Vector((x, y, 0.02))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")

    if kind == "bus":
        L, W, H = 10.6, 2.55, 3.05
        add_box(f"{name}_Body", (0.0, 0.0, 0.45 + H * 0.5), (L, W, H - 0.35), paint_mat, parent=parent, collection=col, bevel=0.14)
        add_box(f"{name}_BumperF", (L * 0.5 + 0.03, 0.0, 0.42), (0.14, W + 0.02, 0.28), mats["apt_dark"], parent=parent, collection=col, bevel=0.04)
        add_box(f"{name}_Stripe", (0.0, 0.0, 1.15), (L + 0.02, W + 0.02, 0.34), mats["red_brasil"], parent=parent, collection=col)
        add_box(f"{name}_WinSide", (0.2, 0.0, 2.15), (L - 1.2, W + 0.03, 0.95), mats["glass_dark"], parent=parent, collection=col, bevel=0.03)
        add_box(f"{name}_WinFront", (L * 0.5 + 0.01, 0.0, 2.05), (0.08, W - 0.28, 1.25), mats["glass_dark"], parent=parent, collection=col, bevel=0.02)
        wheel_xs, wheel_r = (-3.2, 3.1), 0.48
    elif kind == "truck":
        L, W = 6.8, 2.35
        add_box(f"{name}_Cargo", (-1.1, 0.0, 1.85), (4.5, W, 2.45), mats["white"], parent=parent, collection=col, bevel=0.08)
        add_box(f"{name}_Cab", (2.15, 0.0, 1.45), (2.1, W - 0.15, 1.75), paint_mat, parent=parent, collection=col, bevel=0.14)
        add_box(f"{name}_Windshield", (3.18, 0.0, 1.72), (0.08, W - 0.35, 0.85), mats["glass_dark"], rot_y=math.radians(-8), parent=parent, collection=col, bevel=0.02)
        add_box(f"{name}_Bumper", (3.22, 0.0, 0.50), (0.14, W - 0.10, 0.24), mats["apt_dark"], parent=parent, collection=col, bevel=0.03)
        wheel_xs, wheel_r = (-2.1, 2.0), 0.44
    else:
        is_suv = kind == "suv"
        L, W = (4.55, 1.92) if is_suv else (4.25, 1.78)
        body_h, cab_l, cab_h = (0.76, 2.45, 0.68) if is_suv else (0.64, 2.05, 0.54)
        add_box(f"{name}_Body", (0.0, 0.0, 0.30 + body_h * 0.5), (L, W, body_h), paint_mat, parent=parent, collection=col, bevel=0.14, bevel_segments=2)
        add_box(f"{name}_Cabin", (-0.30, 0.0, 0.30 + body_h + cab_h * 0.42), (cab_l, W - 0.26, cab_h), paint_mat, parent=parent, collection=col, bevel=0.16, bevel_segments=2)
        add_box(f"{name}_Glass", (-0.30, 0.0, 0.30 + body_h + cab_h * 0.40), (cab_l + 0.04, W - 0.22, cab_h * 0.68), mats["glass_dark"], parent=parent, collection=col, bevel=0.08)
        add_box(f"{name}_BumperF", (L * 0.5 - 0.02, 0.0, 0.34), (0.12, W - 0.06, 0.18), mats["apt_dark"], parent=parent, collection=col, bevel=0.04)
        add_box(f"{name}_BumperR", (-L * 0.5 + 0.02, 0.0, 0.34), (0.12, W - 0.06, 0.18), mats["apt_dark"], parent=parent, collection=col, bevel=0.04)
        add_box(f"{name}_HeadL", (L * 0.49, -W * 0.34, 0.64), (0.08, 0.32, 0.14), mats["lamp"], parent=parent, collection=col, bevel=0.02)
        add_box(f"{name}_HeadR", (L * 0.49, W * 0.34, 0.64), (0.08, 0.32, 0.14), mats["lamp"], parent=parent, collection=col, bevel=0.02)
        add_box(f"{name}_Tail", (-L * 0.49, 0.0, 0.68), (0.07, W * 0.78, 0.13), mats["red_brasil"], parent=parent, collection=col, bevel=0.02)
        wheel_xs, wheel_r = (-L * 0.30, L * 0.30), (0.35 if is_suv else 0.31)

    for wx_o in wheel_xs:
        for wy_o in (-W * 0.47, W * 0.47):
            add_cylinder(f"{name}_Wheel_{wx_o:.1f}_{wy_o:.1f}", (wx_o, wy_o, wheel_r), wheel_r, 0.24, mats["tire"], 14, rot=(math.pi / 2.0, 0.0, 0.0), parent=parent, collection=col)
            rim_y = wy_o + (0.03 if wy_o > 0 else -0.03)
            add_cylinder(f"{name}_Rim_{wx_o:.1f}_{wy_o:.1f}", (wx_o, rim_y, wheel_r), wheel_r * 0.56, 0.21, mats["metal_roof"], 12, rot=(math.pi / 2.0, 0.0, 0.0), parent=parent, collection=col)


def add_person(name, x, y, z_ground, yaw, shirt_mat, pants_mat, skin_mat, mats, col, xavante_fan=False):
    parent = bpy.data.objects.new(name, None)
    col.objects.link(parent)
    parent.location = Vector((x, y, z_ground))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    # Pernas afiladas suaves + sapatos arredondados
    for side_tag, sy in (("L", -0.095), ("R", 0.095)):
        add_cylinder(f"NoCollide_{name}_Leg{side_tag}", (0.0, sy, 0.43), 0.075, 0.78, pants_mat, segments=8, radius2=0.058, parent=parent, collection=col)
        add_box(f"NoCollide_{name}_Shoe{side_tag}", (0.03, sy, 0.04), (0.20, 0.095, 0.08), mats["black"], parent=parent, collection=col, bevel=0.025)
    torso_mat = mats["red_brasil"] if xavante_fan else shirt_mat
    # Tronco chanfrado com ombros proporcionais
    add_box(f"NoCollide_{name}_Torso", (0.0, 0.0, 1.13), (0.21, 0.37, 0.58), torso_mat, parent=parent, collection=col, bevel=0.055, bevel_segments=2)
    if xavante_fan:
        add_box(f"NoCollide_{name}_Band", (0.0, 0.0, 1.12), (0.224, 0.382, 0.14), mats["black"], parent=parent, collection=col, bevel=0.02)
    # Braços inclinados naturalmente + mãos
    for side_tag, sy, rot_a in (("L", -0.24, -0.09), ("R", 0.24, 0.09)):
        add_cylinder(f"NoCollide_{name}_Arm{side_tag}", (0.0, sy, 1.11), 0.052, 0.48, torso_mat, segments=8, radius2=0.042, rot=(rot_a, 0.0, 0.0), parent=parent, collection=col)
        add_icosphere(f"NoCollide_{name}_Hand{side_tag}", (0.0, sy + (0.02 if sy > 0 else -0.02), 0.84), 0.044, skin_mat, subdivisions=1, parent=parent, collection=col)
    # Pescoço + cabeça oval suave + cabelo/boné
    add_cylinder(f"NoCollide_{name}_Neck", (0.0, 0.0, 1.45), 0.052, 0.10, skin_mat, segments=8, parent=parent, collection=col)
    add_icosphere(f"NoCollide_{name}_Head", (0.0, 0.0, 1.58), 0.115, skin_mat, subdivisions=2, scale=(0.90, 0.84, 1.06), parent=parent, collection=col, smooth=True)
    hair_mat = mats["red_brasil"] if xavante_fan else mats["black"]
    add_icosphere(f"NoCollide_{name}_Hair", (-0.015, 0.0, 1.63), 0.118, hair_mat, subdivisions=1, scale=(0.92, 0.86, 0.72), parent=parent, collection=col, smooth=True)


def build_surrounding_buildings_and_pois(mats, col):
    """Maps CONTIGUOUS wall-to-wall Pelotas rowhouses, real Street-View facades, shops, church, trees, vehicles & people."""
    rng = np.random.default_rng(2026)

    # 1. Studio Xavante 4-Wing Modern Complex (North of North Stand)
    build_modern_north_complex(mats, col)

    # 2. NE Corner RodOil / Posto do Brasil Gas Station
    build_gas_station_ne(mats, col)

    # Helpers to align every house/shop frontage and yaw flush against each street's exact segment & corner angle!
    _jp_w = [(-124.0, -148.0), (-112.8, -117.4), (-86.9, -45.4), (-47.0, 63.1), (-18.4, 144.0), (-13.7, 157.7), (-3.0, 185.0)]
    _gn_w = [(-110.0, 193.0), (-87.5, 184.9), (-13.7, 157.7), (80.3, 125.5), (100.9, 120.1), (113.9, 116.5)]
    _xf_w = [(75.8, 200.0), (80.3, 125.5), (81.3, 108.4), (92.7, -95.9), (98.1, -187.4), (100.2, -210.0)]
    _bb_w = [(-165.0, -99.5), (-112.8, -117.4), (-28.9, -145.6), (61.3, -175.0), (98.1, -187.4), (131.0, -192.3), (165.0, -195.0)]
    _avjk_w = [(111.0, 195.0), (113.2, 127.1), (113.9, 116.5), (115.5, 59.4), (121.1, -34.8), (125.9, -111.9), (131.0, -192.3), (133.0, -210.0)]
    _jp_loc = [world_to_local(*p) for p in _jp_w]
    _gn_loc = [world_to_local(*p) for p in _gn_w]
    _bb_loc = [world_to_local(*p) for p in _bb_w]

    def _interp_along(pts, q, idx_in, idx_out):
        for p0, p1 in zip(pts, pts[1:]):
            a, b = p0[idx_in], p1[idx_in]
            if (a <= q <= b) or (b <= q <= a):
                t = (q - a) / (b - a) if abs(b - a) > 1e-6 else 0.0
                return p0[idx_out] + t * (p1[idx_out] - p0[idx_out])
        return pts[0][idx_out]

    def _seg_yaw(pts, q, idx_in, rot_offset=0.0):
        for p0, p1 in zip(pts, pts[1:]):
            a, b = p0[idx_in], p1[idx_in]
            if (a <= q <= b) or (b <= q <= a):
                return math.atan2(p1[1] - p0[1], p1[0] - p0[0]) + rot_offset
        return -PITCH_AZIMUTH_RAD

    def jp_west_front(lv, w_u):
        return _interp_along(_jp_loc, lv, 1, 0) - 7.60 - w_u * 0.5 - 0.12

    def gn_north_front(lu, d_v):
        return _interp_along(_gn_loc, lu, 0, 1) + 7.60 + d_v * 0.5 + 0.12

    def bb_north_front(lu, d_v):
        return _interp_along(_bb_loc, lu, 0, 1) + 7.10 + d_v * 0.5 + 0.12

    def bb_south_front(lu, d_v):
        return _interp_along(_bb_loc, lu, 0, 1) - 7.10 - d_v * 0.5 - 0.12

    def avjk_east_front(wy, w_u):
        return _interp_along(_avjk_w, wy, 1, 0) + 7.40 + w_u * 0.5 + 0.14

    # 3. WEST BLOCK — Contiguous Wall-to-Wall Pelotas Streetscape across R. Dr. João Pessoa!
    west_row_front = [
        # North of R. Sete de Setembro (v in [+52..+136], contiguous!)
        ("W_TcheFarmacias", 128.0, 14.5, 16.0, 5.2, mats["white"], mats["roof_metal_dark"], "platibanda", "+u", "TCHE FARMACIAS", mats["blue_sign"], mats["blue_sign"], mats["metal_roof"], None, False, False, 1, 0.0),
        ("W_RowN1", 111.0, 14.5, 18.0, 6.2, mats["building_cream"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, mats["shutter_brown"], None, False, True, 2, 0.0),
        ("W_RowN2", 93.0, 14.5, 18.0, 5.4, mats["wall_salmon"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, mats["metal_roof"], None, False, False, 1, 0.0),
        ("W_SageGreen3F", 67.0, 15.0, 32.0, 9.8, mats["sage_green"], mats["concrete_dark"], "flat", "+u", None, None, None, None, mats["white"], True, False, 3, 0.0),
        # Mid-block between R. Sete de Setembro (v=+43.6) and R. Princesa Isabel (v=-71.9)
        ("W_RowMid1_Grey2F", 29.0, 14.5, 14.0, 6.8, mats["concrete"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, mats["steel_dark"], None, False, True, 2, 0.0),
        ("W_RowMid2_BrickShop", 15.5, 14.5, 13.0, 4.6, mats["exposed_brick"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, mats["black"], None, False, False, 1, 0.48),
        ("W_BeigeTile4F_Bendito", -1.0, 14.5, 20.0, 13.2, mats["beige_tile"], mats["concrete_dark"], "flat", "+u", "BENDITO ACAI", mats["purple_sign"], mats["purple_sign"], mats["shutter_brown"], None, False, False, 4, 0.25),
        ("W_CharcoalRedStripes", -23.5, 14.5, 25.0, 4.5, mats["apt_dark"], mats["roof_metal_dark"], "platibanda", "+u", "MANU KIDS FESTAS", mats["black"], None, mats["steel_dark"], mats["red_brasil"], False, False, 1, 0.0),
        ("W_BarXavante_Opp", -49.5, 14.5, 27.0, 4.8, mats["concrete_dark"], mats["roof_metal_dark"], "platibanda", "+u", "BAR XAVANTE", mats["red_brasil"], None, mats["metal_roof"], mats["red_brasil"], False, False, 1, 0.0),
        # South of R. Princesa Isabel (extending cleanly to SW corner at Barão de Butuí!)
        ("W_PadariaBrasil", -90.0, 14.5, 16.0, 5.4, mats["building_cream"], mats["roof_terracotta"], "platibanda", "+u", "PADARIA BRASIL", mats["wall_ochre"], mats["red_brasil"], mats["shutter_brown"], None, False, False, 2, 0.0),
        ("W_RowS1", -106.5, 14.5, 17.0, 6.2, mats["wall_peach"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, None, None, True, True, 2, 0.0),
        ("W_BarDaButui", -128.0, 14.5, 26.2, 5.0, mats["white"], mats["roof_terracotta"], "platibanda", "+u", "BAR DA BUTUI", mats["black"], mats["yellow_stair"], mats["metal_roof"], None, False, False, 1, 0.0),
    ]
    for s in west_row_front:
        lu = jp_west_front(s[1], s[2])
        jp_seg_yaw = _seg_yaw(_jp_loc, s[1], 1, rot_offset=-math.pi / 2.0) - PITCH_AZIMUTH_RAD
        add_pelotas_building(s[0], lu, s[1], s[2], s[3], s[4], s[5], s[6], mats, col, roof_type=s[7], face_dir=s[8], sign_text=s[9], sign_bg=s[10], awning_mat=s[11], shutter_mat=s[12], accent_stripes_mat=s[13], front_wall=s[14], balcony=s[15], floors=s[16], wall_uv=s[17], custom_yaw=jp_seg_yaw)

    # 4. NORTH SIDE OF RUA GENERAL NETO — Contiguous wall-to-wall aligned to street angle + corner-beveled Gago Lanches!
    north_row = [
        ("N_RowW2", -81.1, 15.6, 14.0, 6.2, mats["wall_salmon"], mats["roof_terracotta"], "platibanda", "-v", None, None, None, mats["metal_roof"], 2, 0.0),
        ("N_RowW1", -49.0, 20.0, 14.0, 6.4, mats["building_cream"], mats["roof_terracotta"], "platibanda", "-v", None, None, None, mats["steel_dark"], 2, 0.0),
        ("N_PastelariaNeto", -31.0, 16.0, 14.0, 4.8, mats["wall_ochre"], mats["roof_terracotta"], "platibanda", "-v", "PASTELARIA DA NETO", mats["red_brasil"], mats["yellow_stair"], mats["metal_roof"], 1, 0.0),
        ("N_Lorenzeto", -15.5, 15.0, 14.0, 5.2, mats["exposed_brick"], mats["roof_metal_dark"], "platibanda", "-v", "LORENZETO BIKES", mats["blue_sign"], mats["blue_sign"], mats["steel_dark"], 1, 0.45),
        ("N_ParadaBeer", -0.5, 15.0, 14.0, 5.4, mats["white"], mats["roof_metal_dark"], "platibanda", "-v", "PARADA BEER", mats["black"], mats["yellow_stair"], mats["black"], 2, 0.0),
    ]
    for s in north_row:
        lv = gn_north_front(s[1], s[3])
        gn_seg_yaw = _seg_yaw(_gn_loc, s[1], 0, rot_offset=0.0) - PITCH_AZIMUTH_RAD
        add_pelotas_building(s[0], s[1], lv, s[2], s[3], s[4], s[5], s[6], mats, col, roof_type=s[7], face_dir=s[8], sign_text=s[9], sign_bg=s[10], awning_mat=s[11], shutter_mat=s[12], floors=s[13], wall_uv=s[14], custom_yaw=gn_seg_yaw)

    # Corner-aligned Gago Lanches filling exact General Neto (+7.65m) x Xavier Ferreira (-11.08m) NW corner angle!
    def _off_line_w(p0, p1, off):
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        L = math.hypot(dx, dy)
        nx, ny = -dy / L, dx / L
        return (p0[0] + nx * off, p0[1] + ny * off), (p1[0] + nx * off, p1[1] + ny * off)

    def _line_ix_w(a0, a1, b0, b1):
        dx1, dy1 = a1[0] - a0[0], a1[1] - a0[1]
        dx2, dy2 = b1[0] - b0[0], b1[1] - b0[1]
        det = dx1 * (-dy2) - dy1 * (-dx2)
        t = ((b0[0] - a0[0]) * (-dy2) - (b0[1] - a0[1]) * (-dx2)) / det
        return (a0[0] + t * dx1, a0[1] + t * dy1)

    _gn_n0, _gn_n1 = _off_line_w(_gn_w[2], _gn_w[3], +7.68)
    _xf_c0, _xf_c1 = _off_line_w(_xf_w[0], _xf_w[1], -11.08)
    gl_sw = local_to_world(7.0, _interp_along(_gn_loc, 7.0, 0, 1) + 7.68)
    gl_nw = local_to_world(7.0, _interp_along(_gn_loc, 7.0, 0, 1) + 21.68)
    gl_se = _line_ix_w(_gn_n0, _gn_n1, _xf_c0, _xf_c1)
    gl_back_a, gl_back_b = local_to_world(0.0, _interp_along(_gn_loc, 7.0, 0, 1) + 21.68), local_to_world(30.0, _interp_along(_gn_loc, 7.0, 0, 1) + 21.68)
    gl_ne = _line_ix_w(gl_back_a, gl_back_b, _xf_c0, _xf_c1)
    gl_h = 5.8
    add_polygon_prism("N_GagoLanches_Body", [gl_sw, gl_se, gl_ne, gl_nw], 0.0, gl_h, mats["building_cream"], collection=col)
    add_polygon_prism("N_GagoLanches_Platibanda", [gl_sw, gl_se, gl_ne, gl_nw], gl_h, gl_h + 0.85, mats["building_cream"], collection=col)
    add_polygon_prism("N_GagoLanches_Cornice", [gl_sw, gl_se, gl_ne, gl_nw], gl_h + 0.85, gl_h + 1.01, mats["white"], collection=col)
    # South (General Neto) & East (Xavier Ferreira) street-facing facades on Gago Lanches
    gl_syaw = math.atan2(gl_se[1] - gl_sw[1], gl_se[0] - gl_sw[0])
    gl_sx, gl_sy = 0.5 * (gl_sw[0] + gl_se[0]), 0.5 * (gl_sw[1] + gl_se[1])
    gl_slen = math.hypot(gl_se[0] - gl_sw[0], gl_se[1] - gl_sw[1])
    gl_snx, gl_sny = math.sin(gl_syaw), -math.cos(gl_syaw)
    for k in range(3):
        off = (-0.33 + k * 0.33) * gl_slen
        fx, fy = gl_sx + math.cos(gl_syaw) * off + gl_snx * 0.06, gl_sy + math.sin(gl_syaw) * off + gl_sny * 0.06
        add_box(f"N_GagoLanches_S_Shut_{k}", (fx, fy, 1.35), (2.2, 0.14, 2.55), mats["metal_roof"], rot_z=gl_syaw, collection=col)
        add_box(f"N_GagoLanches_S_Win_{k}", (fx, fy, 4.70), (2.0, 0.12, 1.25), mats["glass_dark"], rot_z=gl_syaw, collection=col)
    add_box("N_GagoLanches_SignBg", (gl_sx + gl_snx * 0.16, gl_sy + gl_sny * 0.16, 3.70), (min(gl_slen * 0.88, 9.2), 0.22, 1.00), mats["black"], rot_z=gl_syaw, collection=col)
    add_3d_text("N_GagoLanches_SignTxt", "GAGO LANCHES", (gl_sx + gl_snx * 0.30, gl_sy + gl_sny * 0.30, 3.70), (math.pi / 2.0, 0.0, gl_syaw), 0.52, mats["white"], extrude=0.03, collection=col)
    gl_eyaw = math.atan2(gl_ne[1] - gl_se[1], gl_ne[0] - gl_se[0])
    gl_ex, gl_ey = 0.5 * (gl_se[0] + gl_ne[0]), 0.5 * (gl_se[1] + gl_ne[1])
    gl_elen = math.hypot(gl_ne[0] - gl_se[0], gl_ne[1] - gl_se[1])
    gl_enx, gl_eny = math.sin(gl_eyaw), -math.cos(gl_eyaw)
    for k in range(3):
        off = (-0.33 + k * 0.33) * gl_elen
        fx, fy = gl_ex + math.cos(gl_eyaw) * off + gl_enx * 0.06, gl_ey + math.sin(gl_eyaw) * off + gl_eny * 0.06
        add_box(f"N_GagoLanches_E_Shut_{k}", (fx, fy, 1.35), (2.2, 0.14, 2.55), mats["metal_roof"], rot_z=gl_eyaw, collection=col)
        add_box(f"N_GagoLanches_E_Win_{k}", (fx, fy, 4.70), (2.0, 0.12, 1.25), mats["glass_dark"], rot_z=gl_eyaw, collection=col)

    # 5. SOUTH BLOCK — Prefeitura Cadastral Parcel Subdivision (694 Club Bus Yard + Houses 662..4)!
    # Preserves SW_RecessedSidewalk (u = -60.45..-55.20, v = -142.1..-79.1) flush with João Pessoa!
    sw_sw_x, sw_sw_y = local_to_world(-57.825, -110.60)
    add_box("SW_RecessedSidewalk", (sw_sw_x, sw_sw_y, 0.07), (5.25, 63.0, 0.16), mats["sidewalk"], rot_z=-PITCH_AZIMUTH_RAD, collection=col)

    # Shared watertight polygon house builder (world coords [fl, fr, br, bl])
    def add_quad_house_world(tag, wpts, h_wall, wall_mat, roof_mat, roof_type="gable", ridge_axis="fb"):
        """Builds a street-and-lot-aligned polygon house [fl, fr, br, bl] with watertight roof."""
        add_polygon_prism(f"{tag}_Body", wpts, 0.0, h_wall, wall_mat, collection=col)
        if roof_type == "platibanda":
            add_polygon_prism(f"{tag}_Parapet", wpts, h_wall, h_wall + 0.56, wall_mat, collection=col)
            cx = sum(p[0] for p in wpts) * 0.25
            cy = sum(p[1] for p in wpts) * 0.25
            inner = [(p[0] + (cx - p[0]) * 0.06, p[1] + (cy - p[1]) * 0.06) for p in wpts]
            add_polygon_prism(f"{tag}_Slab", inner, h_wall + 0.06, h_wall + 0.22, roof_mat, collection=col)
            return
        if roof_type != "gable":
            add_polygon_prism(f"{tag}_Slab", wpts, h_wall, h_wall + 0.26, roof_mat, collection=col)
            return

        w_fl, w_fr, w_br, w_bl = wpts
        span_f = math.hypot(w_fr[0] - w_fl[0], w_fr[1] - w_fl[1])
        span_d = math.hypot(w_bl[0] - w_fl[0], w_bl[1] - w_fl[1])
        ridge_h = min(1.85, max(0.85, min(span_f, span_d) * 0.20))

        if ridge_axis == "fb":
            a0, a1, b0, b1 = w_fl, w_fr, w_bl, w_br
        else:
            a0, a1, b0, b1 = w_fl, w_bl, w_fr, w_br
        r0 = (0.5 * (a0[0] + a1[0]), 0.5 * (a0[1] + a1[1]))
        r1 = (0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1]))

        mesh_g = bpy.data.meshes.new(f"{tag}_GableWall")
        obj_g = bpy.data.objects.new(f"{tag}_GableWall", mesh_g)
        col.objects.link(obj_g)
        bm_g = bmesh.new()
        va0 = bm_g.verts.new((a0[0], a0[1], h_wall))
        va1 = bm_g.verts.new((a1[0], a1[1], h_wall))
        vb0 = bm_g.verts.new((b0[0], b0[1], h_wall))
        vb1 = bm_g.verts.new((b1[0], b1[1], h_wall))
        vr0 = bm_g.verts.new((r0[0], r0[1], h_wall + ridge_h))
        vr1 = bm_g.verts.new((r1[0], r1[1], h_wall + ridge_h))
        for fverts in ((va0, va1, vb1, vb0), (va0, va1, vr0), (vb1, vb0, vr1), (va0, vr0, vr1, vb0), (va1, vb1, vr1, vr0)):
            try:
                bm_g.faces.new(fverts)
            except ValueError:
                pass
        bmesh.ops.recalc_face_normals(bm_g, faces=bm_g.faces)
        bm_g.to_mesh(mesh_g)
        bm_g.free()
        obj_g.data.materials.append(wall_mat)

        rcx = (a0[0] + a1[0] + b0[0] + b1[0]) * 0.25
        rcy = (a0[1] + a1[1] + b0[1] + b1[1]) * 0.25

        def _ov(pt):
            dx, dy = pt[0] - rcx, pt[1] - rcy
            d = max(0.01, math.hypot(dx, dy))
            return (pt[0] + (dx / d) * 0.16, pt[1] + (dy / d) * 0.16)

        ea0, ea1, eb0, eb1 = _ov(a0), _ov(a1), _ov(b0), _ov(b1)
        er0, er1 = (0.5 * (ea0[0] + ea1[0]), 0.5 * (ea0[1] + ea1[1])), (0.5 * (eb0[0] + eb1[0]), 0.5 * (eb0[1] + eb1[1]))
        t_r = 0.20
        mesh_r = bpy.data.meshes.new(f"{tag}_Roof")
        obj_r = bpy.data.objects.new(f"{tag}_Roof", mesh_r)
        col.objects.link(obj_r)
        bm_r = bmesh.new()
        pa0, pa1, pb0, pb1 = [bm_r.verts.new((p[0], p[1], h_wall)) for p in (ea0, ea1, eb0, eb1)]
        pr0, pr1 = [bm_r.verts.new((p[0], p[1], h_wall + ridge_h)) for p in (er0, er1)]
        qa0, qa1, qb0, qb1 = [bm_r.verts.new((p[0], p[1], h_wall + t_r)) for p in (ea0, ea1, eb0, eb1)]
        qr0, qr1 = [bm_r.verts.new((p[0], p[1], h_wall + ridge_h + t_r)) for p in (er0, er1)]
        for fverts in (
            (qa0, qr0, qr1, qb0), (qr0, qa1, qb1, qr1),
            (pa0, pb0, pr1, pr0), (pr0, pr1, pb1, pa1),
            (pa0, qa0, qb0, pb0), (pa1, pb1, qb1, qa1),
            (pa0, pr0, qr0, qa0), (pr0, pa1, qa1, qr0),
            (pb0, qb0, qr1, pr1), (pr1, qr1, qb1, pb1),
        ):
            try:
                bm_r.faces.new(fverts)
            except ValueError:
                pass
        bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
        bm_r.to_mesh(mesh_r)
        bm_r.free()
        obj_r.data.materials.append(roof_mat)

    def build_south_cadastre_lots():
        _xf_pts_loc = [(30.12, 125.12), (109.34, -63.54), (145.11, -147.97)]

        def bb_n_v(u):
            pts = [(-67.05, -141.32), (21.45, -139.76), (116.22, -137.23), (155.12, -136.58)]
            for (u0, v0), (u1, v1) in zip(pts, pts[1:]):
                if u0 - 0.5 <= u <= u1 + 0.5:
                    return v0 + ((u - u0) / (u1 - u0)) * (v1 - v0) + 0.08
            return -138.0

        def xf_v_for_u(u):
            u0, v0 = _xf_pts_loc[1][0] - 0.08, _xf_pts_loc[1][1]
            u1, v1 = _xf_pts_loc[2][0] - 0.08, _xf_pts_loc[2][1]
            return v0 + ((u - u0) / (u1 - u0)) * (v1 - v0)

        def xf_w_u(v):
            for (u0, v0), (u1, v1) in zip(_xf_pts_loc, _xf_pts_loc[1:]):
                if v1 - 0.5 <= v <= v0 + 0.5:
                    return (u0 - 0.08) + ((v - v0) / (v1 - v0)) * (u1 - u0)
            return _xf_pts_loc[1][0] - 0.08

        def jss_s_v(u):
            return -67.20 + ((u - 56.92) / (115.47 - 56.92)) * (-51.66 - (-67.20)) - 0.08

        def line_ix(p1, p2, p3, p4):
            dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
            dx2, dy2 = p4[0] - p3[0], p4[1] - p3[1]
            det = dx1 * (-dy2) - dy1 * (-dx2)
            t = ((p3[0] - p1[0]) * (-dy2) - (p3[1] - p1[1]) * (-dx2)) / det
            return (p1[0] + t * dx1, p1[1] + t * dy1)

        uW, u84, u80, u78W, u72W, u72M, u56W, u76W, u50W, u38W, u22W_bot = (
            -55.20, -44.10, -34.60, -25.10, -12.30, -4.20, 0.50, 6.50, 17.80, 36.20, 50.00
        )
        pV = (51.20, -126.00)
        v662_top, v662_bot, v656_bot, v654_bot, v650_bot, v646_bot, v642_bot = (
            -79.10, -85.50, -91.50, -96.00, -107.50, -123.50, -132.00
        )

        p694_s0 = (-35.50, v662_top)
        p694_s1 = (u78W, v662_bot)
        p694_s2 = (u72W, -92.50)
        p694_s3 = (u56W, -99.80)
        p694_s4 = (u76W, -103.20)
        p694_s5 = (u50W, -109.50)
        p694_s6 = (u38W, -118.50)

        p_ne = line_ix((_xf_pts_loc[1][0] - 0.08, _xf_pts_loc[1][1]), (_xf_pts_loc[2][0] - 0.08, _xf_pts_loc[2][1]), (56.92, jss_s_v(56.92)), (115.47, jss_s_v(115.47)))
        p_se = line_ix((_xf_pts_loc[1][0] - 0.08, _xf_pts_loc[1][1]), (_xf_pts_loc[2][0] - 0.08, _xf_pts_loc[2][1]), (21.45, -139.68), (155.12, -136.50))
        p5_se = line_ix((_xf_pts_loc[1][0] - 0.08, _xf_pts_loc[1][1]), (_xf_pts_loc[2][0] - 0.08, _xf_pts_loc[2][1]), (54.10, -96.50), (117.14, -82.13))

        def mid_v(u):
            return -96.50 + ((u - 54.10) / (p5_se[0] - 54.10)) * (p5_se[1] - (-96.50))

        u25_t, u21_t, u17_t, u13_t, u9_t, u5_t = 58.19, 64.92, 72.92, 80.12, 87.92, 95.52
        u25_m, u21_m, u17_m, u13_m, u9_m = 62.10, 70.10, 77.30, 85.10, 92.70

        # (lot_id, poly_local, yard_mat, low_front_edges_idx_set)
        # Walls are built around ALL polygon edges cleanly, using precast along 694, low 1.15m walls on open street frontages,
        # and deduplicated 1.95m masonry walls on every interior lot-to-lot division.
        parcels = [
            ("662", [(uW, v662_bot), p694_s1, p694_s0, (uW, v662_top)], mats["concrete_dark"], {3}),
            ("656", [(uW, v656_bot), (u78W, v656_bot), p694_s1, (uW, v662_bot)], mats["dirt_lot"], {3}),
            ("654", [(uW, v654_bot), (u78W, v654_bot), (u78W, v656_bot), (uW, v656_bot)], mats["concrete"], {3}),
            ("650", [(uW, v650_bot), (u78W, v650_bot), (u78W, v654_bot), (uW, v654_bot)], mats["concrete_dark"], {3}),
            ("646", [(uW, v646_bot), (u84, v646_bot), (u80, v646_bot), (u78W, v646_bot), (u78W, v650_bot), (uW, v650_bot)], mats["concrete"], {5}),
            ("642", [(uW, v642_bot), (u84, v642_bot), (u84, v646_bot), (uW, v646_bot)], mats["concrete_dark"], {3}),
            ("640", [(uW, bb_n_v(uW)), (u84, bb_n_v(u84)), (u84, v642_bot), (uW, v642_bot)], mats["concrete"], {0, 3}),
            ("84",  [(u84, bb_n_v(u84)), (u80, bb_n_v(u80)), (u80, v646_bot), (u84, v646_bot), (u84, v642_bot)], mats["concrete_dark"], {0}),
            ("80",  [(u80, bb_n_v(u80)), (u78W, bb_n_v(u78W)), (u78W, v646_bot), (u80, v646_bot)], mats["dirt_lot"], {0}),
            ("78",  [(u78W, bb_n_v(u78W)), (u72W, bb_n_v(u72W)), p694_s2, p694_s1, (u78W, v656_bot), (u78W, v654_bot), (u78W, v650_bot), (u78W, v646_bot)], mats["concrete"], {0}),
            ("72",  [(u72W, bb_n_v(u72W)), (u72M, bb_n_v(u72M)), (u72M, -125.0), (u72W, -125.0)], mats["concrete_dark"], {0}),
            ("72A", [(u72M, bb_n_v(u72M)), (u56W, bb_n_v(u56W)), p694_s3, p694_s2, (u72W, -125.0), (u72M, -125.0)], mats["dirt_lot"], {0}),
            ("56",  [(u56W, bb_n_v(u56W)), (u50W, bb_n_v(u50W)), (u50W, -112.5), (u76W, -112.5), (u76W, p694_s4[1]), p694_s4, p694_s3], mats["concrete"], {0}),
            ("76",  [(u76W, -112.5), (u50W, -112.5), p694_s5, p694_s4], mats["concrete_dark"], set()),
            ("50",  [(u50W, bb_n_v(u50W)), (u38W, bb_n_v(u38W)), p694_s6, p694_s5, (u50W, -112.5)], mats["sidewalk"], {0}),
            ("38",  [(u38W, bb_n_v(u38W)), (u22W_bot, bb_n_v(u22W_bot)), pV, p694_s6], mats["dirt_lot"], {0}),
            ("25",  [(54.10, mid_v(54.10)), (u25_m, mid_v(u25_m)), (u21_t, jss_s_v(u21_t)), (u25_t, jss_s_v(u25_t))], mats["ground_grass"], {2}),
            ("21",  [(u25_m, mid_v(u25_m)), (u21_m, mid_v(u21_m)), (u17_t, jss_s_v(u17_t)), (u21_t, jss_s_v(u21_t))], mats["dirt_lot"], {2}),
            ("17",  [(u21_m, mid_v(u21_m)), (u17_m, mid_v(u17_m)), (u13_t, jss_s_v(u13_t)), (u17_t, jss_s_v(u17_t))], mats["concrete"], {2}),
            ("13",  [(u17_m, mid_v(u17_m)), (u17_m, mid_v(u17_m) - 2.8), (u13_m, mid_v(u13_m) - 2.8), (u13_m, mid_v(u13_m)), (u9_t, jss_s_v(u9_t)), (u13_t, jss_s_v(u13_t))], mats["concrete_dark"], {4}),
            ("9",   [(u13_m, mid_v(u13_m)), (u9_m, mid_v(u9_m)), (u5_t, jss_s_v(u5_t)), (u9_t, jss_s_v(u9_t))], mats["dirt_lot"], {2}),
            ("5",   [(u9_m, mid_v(u9_m)), p5_se, p_ne, (u5_t, jss_s_v(u5_t))], mats["concrete"], {1, 2}),
            ("22",  [(50.0, bb_n_v(50.0)), (59.0, bb_n_v(59.0)), (u25_m, mid_v(u25_m)), (54.10, mid_v(54.10)), pV], mats["ground_grass"], {0}),
            ("20",  [(59.0, bb_n_v(59.0)), (72.5, bb_n_v(72.5)), (74.8, mid_v(74.8)), (u21_m, mid_v(u21_m)), (u25_m, mid_v(u25_m))], mats["ground_grass"], {0}),
            ("18",  [(72.5, bb_n_v(72.5)), (82.0, bb_n_v(82.0)), (83.5, mid_v(83.5) - 2.8), (u17_m, mid_v(u17_m) - 2.8), (u17_m, mid_v(u17_m)), (74.8, mid_v(74.8))], mats["concrete_dark"], {0}),
            ("16",  [(82.0, bb_n_v(82.0)), (92.0, bb_n_v(92.0)), (93.5, mid_v(93.5)), (u9_m, mid_v(u9_m)), (u13_m, mid_v(u13_m)), (u13_m, mid_v(u13_m) - 2.8), (83.5, mid_v(83.5) - 2.8)], mats["ground_grass"], {0}),
            ("14",  [(92.0, bb_n_v(92.0)), (101.0, bb_n_v(101.0)), (102.0, mid_v(102.0)), (93.5, mid_v(93.5))], mats["dirt_lot"], {0}),
            ("10",  [(101.0, bb_n_v(101.0)), (108.5, bb_n_v(108.5)), (109.5, mid_v(109.5)), (102.0, mid_v(102.0))], mats["concrete"], {0}),
            ("8",   [(108.5, bb_n_v(108.5)), (117.5, bb_n_v(117.5)), (117.5, xf_v_for_u(117.5)), p5_se, (109.5, mid_v(109.5))], mats["ground_grass"], {0}),
            ("6_4", [(117.5, bb_n_v(117.5)), p_se, (117.5, xf_v_for_u(117.5))], mats["ground_grass"], {0, 1}),
        ]

        def _wall_key(a, b):
            ka = (round(a[0], 2), round(a[1], 2))
            kb = (round(b[0], 2), round(b[1], 2))
            return (ka, kb) if ka <= kb else (kb, ka)

        drawn_walls = set()

        def add_masonry_wall(tag, p0_loc, p1_loc, height=1.95, thick=0.22, wall_mat=None, is_precast=False):
            w_k = _wall_key(p0_loc, p1_loc)
            if w_k in drawn_walls:
                return
            drawn_walls.add(w_k)
            w0, w1 = local_to_world(*p0_loc), local_to_world(*p1_loc)
            seg_l = math.hypot(w1[0] - w0[0], w1[1] - w0[1])
            if seg_l < 0.25:
                return
            if is_precast:
                add_precast_wall_segment(w0, w1, height, mats["precast_wall"], mats["concrete_weathered"], col, tag)
                return
            wyaw = math.atan2(w1[1] - w0[1], w1[0] - w0[0])
            mx, my = 0.5 * (w0[0] + w1[0]), 0.5 * (w0[1] + w1[1])
            mat_w = wall_mat if wall_mat is not None else mats["building_cream"]
            add_box(f"{tag}_Wall", (mx, my, height * 0.5), (seg_l, thick, height), mat_w, rot_z=wyaw, collection=col, uv_scale=0.35)
            add_box(f"{tag}_Cap", (mx, my, height + 0.04), (seg_l + 0.04, thick + 0.06, 0.08), mats["concrete_weathered"], rot_z=wyaw, collection=col)

        # Build Club Parcel 694 boundary perimeter (tall 2.35m precast concrete walls, sealing from Entrance_RightEndPier & South_SW_CornerCol to JSS gate!)
        add_masonry_wall("Wall_694_Perim_Entrance", (-55.45, v662_top), p694_s0, height=2.35, is_precast=True)
        drawn_walls.add(_wall_key(p694_s0, (uW, v662_top)))
        spine_694 = [(-32.28, -77.85), p694_s0, p694_s1, p694_s2, p694_s3, p694_s4, p694_s5, p694_s6, pV, (54.10, mid_v(54.10)), (u25_t, jss_s_v(u25_t))]
        for si, (pa, pb) in enumerate(zip(spine_694, spine_694[1:])):
            add_masonry_wall(f"Wall_694_Perim_{si}", pa, pb, height=2.35, is_precast=True)

        # Full-width entrance gate at exact 90-degree angle across Rua João da Silva Silveira -> Club Parcel 694
        # Spans perpendicularly from Curva_Sudeste NE corner / EastWall_South (33.630, -67.480) to 694/25 corner (32.382, -82.575)
        p_jss_n = world_to_local(33.630, -67.480)
        p_jss_s = (u25_t, jss_s_v(u25_t))
        wn_x, wn_y = local_to_world(*p_jss_n)
        ws_x, ws_y = local_to_world(*p_jss_s)
        g_dx, g_dy = ws_x - wn_x, ws_y - wn_y
        g_len = max(0.1, math.hypot(g_dx, g_dy))
        g_ux, g_uy = g_dx / g_len, g_dy / g_len
        g_yaw = math.atan2(g_dy, g_dx)
        pier_positions = (
            ("PierN", (wn_x + g_ux * 0.31, wn_y + g_uy * 0.31)),
            ("PierS", (ws_x - g_ux * 0.31, ws_y - g_uy * 0.31)),
        )
        for ptag, (px, py) in pier_positions:
            add_box(f"Gate_694_JSS_{ptag}", (px, py, 1.48), (0.62, 0.62, 2.96), mats["concrete_weathered"], rot_z=g_yaw, collection=col)
            add_box(f"Gate_694_JSS_{ptag}_Cap", (px, py, 3.00), (0.72, 0.72, 0.12), mats["concrete"], rot_z=g_yaw, collection=col)

        # Club Parcel 694 ground surfaces (convex chunks hugging Arq_Sul & Curva_Sudeste without entering under bowl + compacted bus yard!)
        lot694_chunks = [
            ("Lot_694_YardW", [p694_s0, p694_s1, p694_s2, p694_s3, (0.5, -77.6), (-32.5, -77.6)]),
            ("Lot_694_YardC", [p694_s3, p694_s4, p694_s5, p694_s6, (34.8, -77.6), (0.5, -77.6)]),
            ("Lot_694_YardE", [p694_s6, pV, (54.10, mid_v(54.10)), p_jss_s, p_jss_n, (49.5, -65.0), (34.8, -77.6)]),
        ]
        for cname, cpts in lot694_chunks:
            add_polygon_prism(cname, [local_to_world(*p) for p in cpts], -0.18, -0.02, mats["ground_grass"], collection=col)
        # Dirt access lane flowing straight through the 90-deg Rua João da Silva Silveira Gate into visiting bus yard behind Arquibancada Sul
        bus_lane_pts = [(58.2, -57.0), (58.2, -66.9), (48.0, -96.0), (14.0, -96.0), (14.0, -82.0), (42.0, -76.5), (54.3, -52.3)]
        add_polygon_prism("Lot_694_BusDriveway", [local_to_world(*p) for p in bus_lane_pts], -0.16, 0.02, mats["dirt_road"], collection=col)
        # (Veículos removidos do pátio 694 atrás da Arquibancada Sul conforme solicitado)
        for (tu, tv, th, tr) in (
            (-23.0, -82.5, float(rng.uniform(7.5, 10.5)), float(rng.uniform(3.2, 4.2))),
            (47.5, -110.5, float(rng.uniform(7.5, 10.5)), float(rng.uniform(3.2, 4.2))),
            (-2.0, -82.2, 5.2, 2.0),
        ):
            tx, ty = local_to_world(tu, tv)
            add_tree(f"Tree_694_{tu:.0f}", tx, ty, th, tr, mats, col, rng)

        # Build yard grounds and boundary walls for ALL 31 house/commercial lots
        for lot_id, pts, yard_mat, street_edges in parcels:
            if lot_id == "72A":
                add_polygon_prism("Lot_72A_YardFront", [local_to_world(*p) for p in [pts[0], pts[1], (u56W, -125.0), (u72M, -125.0)]], -0.18, -0.01, yard_mat, collection=col)
                add_polygon_prism("Lot_72A_YardBack", [local_to_world(*p) for p in [(u72W, -125.0), (u56W, -125.0), pts[2], pts[3]]], -0.18, -0.01, yard_mat, collection=col)
            else:
                add_polygon_prism(f"Lot_{lot_id}_Yard", [local_to_world(*p) for p in pts], -0.18, -0.01, yard_mat, collection=col)
            n_p = len(pts)
            for ei in range(n_p):
                pa, pb = pts[ei], pts[(ei + 1) % n_p]
                is_front = ei in street_edges
                add_masonry_wall(
                    f"Wall_{lot_id}_{ei}", pa, pb,
                    height=1.22 if is_front else 1.95,
                    wall_mat=mats["concrete"] if is_front else mats["building_cream"],
                )

        def add_quad_house(tag, pts_loc, h_wall, wall_mat, roof_mat, roof_type="gable", ridge_axis="fb"):
            """Builds a street-and-lot-aligned polygon house [fl, fr, br, bl] with watertight roof."""
            add_quad_house_world(tag, [local_to_world(*p) for p in pts_loc], h_wall, wall_mat, roof_mat, roof_type=roof_type, ridge_axis=ridge_axis)

        def jss_house(u_wl, u_wr, setback, depth):
            fl = (u_wl + 0.45, jss_s_v(u_wl + 0.45) - setback)
            fr = (u_wr - 0.45, jss_s_v(u_wr - 0.45) - setback)
            bl = (fl[0] - 0.0965 * depth, fl[1] - depth)
            br = (fr[0] - 0.0965 * depth, fr[1] - depth)
            return [fr, fl, bl, br]  # CCW facing north (+v toward JSS)

        def bb_house(u_wl, u_wr, setback, depth, tilt=0.0, pad=0.45):
            fl = (u_wl + pad, bb_n_v(u_wl + pad) + setback)
            fr = (u_wr - pad, bb_n_v(u_wr - pad) + setback)
            bl = (fl[0] + tilt * depth, fl[1] + depth)
            br = (fr[0] + tilt * depth, fr[1] + depth)
            return [fl, fr, br, bl]  # CCW facing south (-v toward Barão de Butuí)

        def rect_loc(u0, u1, v0, v1):
            return [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]

        # Corner-beveled footprint for #5 (JSS x Av. JK)
        fl5 = (u5_t + 0.55, jss_s_v(u5_t + 0.55) - 0.55)
        fr5_v = jss_s_v(p_ne[0] - 0.65) - 0.55
        fr5 = (xf_w_u(fr5_v) - 0.55, fr5_v)
        br5_v = fr5[1] - 15.5
        br5 = (xf_w_u(br5_v) - 0.55, br5_v)
        bl5 = (fl5[0] - 0.0965 * 15.5, fl5[1] - 15.5)

        # Authentic street-and-lot-aligned houses matching Prefeitura aerial imagery
        quad_houses = [
            # West João Pessoa row (662..642) flush with João Pessoa
            ("H_662", rect_loc(uW + 0.45, uW + 15.0, v662_bot + 0.45, v662_top - 0.45), 3.6, mats["concrete"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_656", rect_loc(uW + 0.45, uW + 14.3, v656_bot + 0.45, v662_bot - 0.45), 3.8, mats["wall_peach"], mats["roof_terracotta"], "gable", "lr"),
            ("H_654", rect_loc(uW + 0.45, uW + 13.0, v654_bot + 0.35, v656_bot - 0.35), 3.6, mats["white"], mats["roof_metal_dark"], "platibanda", "lr"),
            ("H_650_F", rect_loc(uW + 0.45, uW + 14.8, v650_bot + 0.8, v654_bot - 0.8), 4.0, mats["building_cream"], mats["roof_terracotta"], "gable", "lr"),
            ("H_650_B", rect_loc(uW + 16.5, u78W - 0.6, v650_bot + 1.4, v654_bot - 1.4), 3.4, mats["white"], mats["concrete_dark"], "flat", "lr"),
            ("H_646", rect_loc(uW + 0.6, u78W - 0.8, v646_bot + 4.0, v650_bot - 2.2), 4.0, mats["concrete_dark"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_642", rect_loc(uW + 0.45, u84 - 0.45, v642_bot + 0.5, v646_bot - 0.5), 3.8, mats["white"], mats["concrete_dark"], "platibanda", "lr"),
            # Barão de Butuí corner & West-Mid row (640, 84, 80, 78, 72, 72A, 56, 76, 50, 38)
            ("H_640", bb_house(uW, u84, 0.45, 7.6), 4.2, mats["wall_salmon"], mats["roof_terracotta"], "gable", "lr"),
            ("H_84", bb_house(u84, u80, 0.45, 9.6), 3.8, mats["building_cream"], mats["roof_terracotta"], "gable", "lr"),
            ("H_80", bb_house(u80, u78W, 0.45, 9.8), 3.6, mats["white"], mats["roof_terracotta"], "gable", "lr"),
            ("H_78_F", bb_house(u78W + 2.8, u72W, 0.50, 16.2), 3.8, mats["wall_peach"], mats["roof_terracotta"], "gable", "fb"),
            ("H_78_B", rect_loc(u78W + 3.2, u72W - 0.6, -118.0, -100.5), 3.4, mats["exposed_brick"], mats["roof_terracotta"], "gable", "fb"),
            ("H_72", bb_house(u72W, u72M, 0.45, 10.6), 3.7, mats["building_cream"], mats["roof_terracotta"], "gable", "fb"),
            ("H_72A", rect_loc(u72W + 1.2, u56W - 0.6, -122.0, -104.0), 3.5, mats["white"], mats["concrete_dark"], "flat", "fb"),
            ("H_56_Main", bb_house(u56W + 1.0, u50W - 0.5, 0.65, 16.5), 4.4, mats["building_cream"], mats["roof_terracotta"], "gable", "fb"),
            ("H_56_Shed", rect_loc(u56W + 0.8, u76W + 3.5, -120.0, -113.8), 3.2, mats["concrete"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_76", [(u76W + 0.65, -111.85), (u50W - 0.65, -111.85), (u50W - 0.65, -110.15), (u76W + 0.65, -104.25)], 3.2, mats["concrete_dark"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_50_Main", bb_house(u50W + 0.6, u38W - 4.2, 0.85, 14.8), 4.6, mats["wall_ochre"], mats["roof_terracotta"], "gable", "fb"),
            ("H_50_Annex", rect_loc(u50W + 0.70, u38W - 9.2, -122.0, -115.6), 3.5, mats["white"], mats["concrete_dark"], "flat", "fb"),
            ("H_38", bb_house(u38W + 0.6, u22W_bot - 2.6, 0.55, 12.8), 3.8, mats["concrete"], mats["roof_metal_dark"], "flat", "fb"),
            # East upper row (25, 21, 17, 13, 9, 5) — 100% aligned to R. João da Silva Silveira (+14.86 deg) & parcel sides!
            ("H_25", jss_house(u25_t, u21_t, 1.4, 14.5), 3.8, mats["concrete_dark"], mats["concrete_dark"], "flat", "fb"),
            ("H_21", jss_house(u21_t, u17_t, 0.6, 13.5), 3.8, mats["building_cream"], mats["roof_terracotta"], "gable", "fb"),
            ("H_17", jss_house(u17_t, u13_t, 0.6, 13.0), 3.7, mats["white"], mats["roof_metal_dark"], "platibanda", "fb"),
            ("H_13", jss_house(u13_t, u9_t, 0.6, 17.5), 4.0, mats["concrete"], mats["concrete_dark"], "flat", "fb"),
            ("H_9", jss_house(u9_t, u5_t, 1.4, 12.0), 3.6, mats["wall_peach"], mats["roof_metal_dark"], "platibanda", "fb"),
            ("H_5", [fr5, fl5, bl5, br5], 4.2, mats["white"], mats["roof_terracotta"], "gable", "fb"),
            # East lower row (22, 20, 18, 16, 14, 10, 8) — strictly inside parcel walls!
            ("H_22", bb_house(50.0, 59.0, 0.6, 18.0, tilt=0.08, pad=0.75), 3.7, mats["concrete_dark"], mats["roof_metal_dark"], "flat", "fb"),
            ("H_20", bb_house(59.0, 72.5, 0.6, 10.2, tilt=0.055, pad=0.55), 3.6, mats["wall_ochre"], mats["roof_terracotta"], "gable", "lr"),
            ("H_18", bb_house(72.5, 82.0, 1.2, 28.5, tilt=0.042, pad=0.60), 3.8, mats["concrete"], mats["concrete_dark"], "flat", "fb"),
            ("H_16", bb_house(82.0, 92.0, 0.6, 19.0, tilt=0.035, pad=0.55), 3.8, mats["white"], mats["roof_metal_dark"], "platibanda", "fb"),
            ("H_14", bb_house(92.0, 101.0, 0.6, 16.0, tilt=0.02), 3.8, mats["building_cream"], mats["roof_terracotta"], "gable", "fb"),
            ("H_10", bb_house(101.0, 108.5, 1.0, 21.0, tilt=0.02), 3.6, mats["wall_peach"], mats["roof_terracotta"], "gable", "fb"),
            ("H_8", bb_house(108.5, 117.5, 0.6, 16.5, tilt=0.01, pad=0.55), 3.8, mats["wall_salmon"], mats["roof_terracotta"], "gable", "fb"),
        ]
        for hs in quad_houses:
            add_quad_house(*hs)

        # Lot 50 iconic blue backyard swimming pool + white pool deck (recessed cleanly inside Lot 50 & Wall_694_Perim!)
        px_50, py_50 = local_to_world(30.2, -121.4)
        bb_yaw_50 = -PITCH_AZIMUTH_RAD + math.radians(1.53)
        add_box("Lot_50_PoolDeck", (px_50, py_50, 0.05), (4.8, 3.2, 0.14), mats["white"], rot_z=bb_yaw_50, collection=col)
        add_box("Lot_50_PoolWater", (px_50, py_50, 0.08), (4.0, 2.4, 0.12), mats["sky_blue"], rot_z=bb_yaw_50, collection=col)

        # Lot 20 landmark large dark-green backyard tree (exact match to aerial photo!)
        tx_20, ty_20 = local_to_world(67.0, -113.5)
        add_tree("Tree_Lot20_Main", tx_20, ty_20, 10.2, 4.8, mats, col, rng)

    build_south_cadastre_lots()

    # 5c. SOUTH OPPOSITE SIDE of Rua Barão de Butuí aligned flush to south outer sidewalk edge & street angle!
    south_opp_row = [
        ("S_Opp1", -52.0, 18.0, 15.0, 6.8, mats["wall_peach"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, True, 2),
        ("S_Opp2_ComMartins", -33.5, 19.0, 15.0, 6.6, mats["white"], mats["roof_metal_dark"], "platibanda", "+v", "COMERCIAL MARTINS", mats["blue_sign"], mats["blue_sign"], False, True, 2),
        ("S_Opp3", -14.5, 19.0, 15.0, 4.8, mats["building_cream"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, False, 1),
        ("S_Opp4", 4.5, 19.0, 15.0, 7.0, mats["wall_peach"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, True, 2),
        ("S_Opp5", 41.0, 19.0, 15.0, 6.4, mats["white"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, True, 2),
        ("S_Opp6", 60.5, 20.0, 15.0, 5.2, mats["building_cream"], mats["roof_terracotta"], "gable", "+v", None, None, None, True, False, 1),
        ("S_Opp7", 80.5, 20.0, 15.0, 6.8, mats["wall_salmon"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, True, 2),
        ("S_Opp8", 101.0, 21.0, 15.0, 5.0, mats["white"], mats["roof_metal_dark"], "platibanda", "+v", None, None, None, True, False, 1),
    ]
    for s in south_opp_row:
        lv = bb_south_front(s[1], s[3])
        bb_seg_yaw = _seg_yaw(_bb_loc, s[1], 0, rot_offset=0.0) - PITCH_AZIMUTH_RAD
        add_pelotas_building(s[0], s[1], lv, s[2], s[3], s[4], s[5], s[6], mats, col, roof_type=s[7], face_dir=s[8], sign_text=s[9], sign_bg=s[10], awning_mat=s[11], front_wall=s[12], balcony=s[13], floors=s[14], custom_yaw=bb_seg_yaw)

    # 6. EAST BANK (Exact Prefeitura cadastral mapping across Av. Juscelino: 1550, 1516..1438, 1408..1358, 1330..47, 1240..1230!)
    def build_east_avjk_cadastre():
        def avjk_sw_x(wy):
            return _interp_along(_avjk_w, wy, 1, 0) + 7.42

        def east_cut_x(wy):
            return 145.50 - 0.050 * wy - 0.45

        def quad_band(x0_a, x1_a, y0, y1):
            return [(x0_a(y0), y0), (x1_a(y0), y0), (x1_a(y1), y1), (x0_a(y1), y1)]

        # Diagonal Baldomero Trápaga ((114.9,80.0)->(144.0,56.0), half=5.8 => dy_perp=7.52)
        def baldo_n_y(wx):
            return 80.0 + ((wx - 114.9) / 29.1) * (-24.0) + 7.60

        def baldo_s_y(wx):
            return 80.0 + ((wx - 114.9) / 29.1) * (-24.0) - 7.60

        def baldo_s_x(wy):
            return 114.9 + ((wy - (80.0 - 7.60)) / (-24.0)) * 29.1

        # Curved Ernestina Mursa ((119.4,-7.0)->(134.0,-5.0)->(146.0,7.0), half=5.8)
        def ern_n_y(wx):
            if wx <= 134.0:
                return -7.0 + ((wx - 119.4) / 14.6) * 2.0 + 5.95
            return -5.0 + ((wx - 134.0) / 12.0) * 12.0 + 8.20

        def ern_s_y(wx):
            if wx <= 134.0:
                return -7.0 + ((wx - 119.4) / 14.6) * 2.0 - 5.95
            return -5.0 + ((wx - 134.0) / 12.0) * 12.0 - 8.20

        east_drawn_walls = set()

        def _ew_key(a, b):
            ka = (round(a[0], 2), round(a[1], 2))
            kb = (round(b[0], 2), round(b[1], 2))
            return (ka, kb) if ka <= kb else (kb, ka)

        def add_east_wall(tag, w0, w1, height=1.75, wall_mat=None):
            k = _ew_key(w0, w1)
            if k in east_drawn_walls:
                return
            east_drawn_walls.add(k)
            L = math.hypot(w1[0] - w0[0], w1[1] - w0[1])
            if L < 0.25:
                return
            wyaw = math.atan2(w1[1] - w0[1], w1[0] - w0[0])
            mx, my = 0.5 * (w0[0] + w1[0]), 0.5 * (w0[1] + w1[1])
            add_box(f"{tag}_Wall", (mx, my, height * 0.5), (L, 0.20, height), wall_mat or mats["building_cream"], rot_z=wyaw, collection=col, uv_scale=0.35)
            add_box(f"{tag}_Cap", (mx, my, height + 0.04), (L + 0.04, 0.26, 0.08), mats["concrete_weathered"], rot_z=wyaw, collection=col)

        def strip_poly(y0, y1, f0, f1):
            return [(f0(y0), y0), (f1(y0), y0), (f1(y1), y1), (f0(y1), y1)]

        def x_front(wy): return avjk_sw_x(wy) + 0.35
        def x_mid10(wy): return avjk_sw_x(wy) + 10.20
        def x_mid11(wy): return avjk_sw_x(wy) + 11.20
        def x_mid14(wy): return avjk_sw_x(wy) + 14.30
        def x_back(wy): return east_cut_x(wy)

        # Clipped lot polygons matching Prefeitura Maps 1..4: (lot_id, num_label, poly_world, yard_mat, low_front_edges)
        # 1516 triangle clipped strictly below Baldomero South edge
        x1516_w = avjk_sw_x(60.0)
        x1516_e = min(east_cut_x(60.0), baldo_s_x(60.0))
        y1516_n = baldo_s_y(x1516_w)
        # 1550 complex North of Baldomero, South of Stub_OlavoAfonso (wy=109.6)
        x1550_sw = avjk_sw_x(baldo_n_y(avjk_sw_x(82.0)))
        y1550_sw = baldo_n_y(x1550_sw)
        x1550_se = east_cut_x(baldo_n_y(141.0))
        y1550_se = baldo_n_y(x1550_se)

        east_parcels = [
            # Block 0
            ("E1550", "1550", [(x1550_sw, y1550_sw), (x1550_se, y1550_se), (east_cut_x(109.5), 109.5), (avjk_sw_x(109.5), 109.5)], mats["concrete"], {0, 2, 3}),
            # Block 1: 1516, 1508, 30, 1498, 40, 1488, 42, 1478, 52, 1468, 1458, 89, 1438, 79
            ("E1516", "1516", [(x1516_w, 60.0), (x1516_e, 60.0), (avjk_sw_x(y1516_n), y1516_n)], mats["concrete_dark"], {1, 2}),
            ("E1508", "1508", strip_poly(52.5, 60.0, avjk_sw_x, x_mid10), mats["concrete"], {3}),
            ("EB1_30", "30", [(x_mid10(52.5), 52.5), (east_cut_x(52.5), 52.5), (min(east_cut_x(57.0), baldo_s_x(57.0)), 57.0), (x1516_e, 60.0), (x_mid10(60.0), 60.0)], mats["dirt_lot"], {2}),
            ("E1498", "1498", strip_poly(45.5, 52.5, avjk_sw_x, x_mid10), mats["concrete_dark"], {3}),
            ("EB1_40", "40", [(x_mid10(45.5), 45.5), (east_cut_x(45.5), 45.5), (east_cut_x(52.5), 52.5), (x_mid10(52.5), 52.5)], mats["concrete"], {1}),
            ("E1488", "1488", strip_poly(39.0, 45.5, avjk_sw_x, x_mid10), mats["concrete"], {3}),
            ("E42", "42", strip_poly(39.0, 45.5, x_mid10, x_back), mats["concrete_dark"], set()),
            ("E1478", "1478", strip_poly(29.0, 39.0, avjk_sw_x, x_mid10), mats["concrete"], {3}),
            ("E52", "52", strip_poly(29.0, 39.0, x_mid10, x_back), mats["dirt_lot"], set()),
            ("E1468", "1468", strip_poly(20.0, 29.0, avjk_sw_x, x_mid10), mats["concrete_dark"], {3}),
            ("E1458", "1458", strip_poly(9.5, 20.0, avjk_sw_x, x_mid10), mats["concrete"], {3}),
            ("E89", "89", strip_poly(13.0, 29.0, x_mid10, x_back), mats["concrete_dark"], set()),
            ("E1438", "1438", [(avjk_sw_x(-0.8), -0.8), (x_mid10(2.5), 2.5), (x_mid10(9.5), 9.5), (avjk_sw_x(9.5), 9.5)], mats["concrete"], {0, 3}),
            ("E79", "79", [(x_mid10(2.5), 2.5), (east_cut_x(9.5), 9.5), (east_cut_x(13.0), 13.0), (x_mid10(13.0), 13.0)], mats["concrete_dark"], {0}),
            # Block 2: 1408, 40, 44, 1398, 46, 1388, 1378, 1368, 31, 53, 1358
            ("E1408", "1408", [(avjk_sw_x(-24.0), -24.0), (x_mid10(-24.0), -24.0), (x_mid10(-11.5), -11.5), (avjk_sw_x(-13.2), -13.2)], mats["concrete"], {2, 3}),
            ("EB2_40", "40", [(x_mid10(-22.0), -22.0), (x_mid14(-22.0), -22.0), (x_mid14(-10.5), -10.5), (x_mid10(-11.5), -11.5)], mats["concrete_dark"], {2}),
            ("EB2_44", "44", [(x_mid14(-22.0), -22.0), (east_cut_x(-22.0), -22.0), (east_cut_x(-6.5), -6.5), (x_mid14(-10.5), -10.5)], mats["concrete"], {2}),
            ("E1398", "1398", strip_poly(-33.5, -24.0, avjk_sw_x, x_mid10), mats["concrete_dark"], {3}),
            ("E46", "46", strip_poly(-33.5, -22.0, x_mid10, x_back), mats["dirt_lot"], set()),
            ("E1388", "1388", strip_poly(-42.5, -33.5, avjk_sw_x, x_back), mats["concrete"], {3}),
            ("E1378", "1378", strip_poly(-51.5, -42.5, avjk_sw_x, x_back), mats["sidewalk"], {3}),
            ("E1368", "1368", strip_poly(-62.5, -51.5, avjk_sw_x, x_mid10), mats["concrete"], {3}),
            ("E31", "31", strip_poly(-62.5, -51.5, x_mid10, x_mid14), mats["concrete_dark"], set()),
            ("E53", "53", strip_poly(-62.5, -51.5, x_mid14, x_back), mats["dirt_lot"], set()),
            ("E1358", "1358", strip_poly(-73.4, -62.5, avjk_sw_x, x_back), mats["concrete_dark"], {0, 3}),
            # Block 3: 1330, 1320, 44, 47 (above Rua Barão de Butuí wy=-185.0)
            ("E1330", "1330", strip_poly(-96.5, -85.2, avjk_sw_x, x_mid11), mats["concrete"], {2, 3}),
            ("E1320", "1320", strip_poly(-108.0, -96.5, avjk_sw_x, x_mid11), mats["concrete_dark"], {3}),
            ("EB3_44", "44", strip_poly(-108.0, -85.2, x_mid11, x_back), mats["concrete"], {2}),
            ("E47", "47", strip_poly(-184.8, -108.0, avjk_sw_x, x_back), mats["concrete"], {0, 3}),
            # Block 4: 1240 (South of Rua Barão de Butuí wy=-200.0; 1230 removed from street end)
            ("E1240", "1240", strip_poly(-209.5, -200.0, avjk_sw_x, x_back), mats["concrete_dark"], {2, 3}),
        ]

        centroids = []
        for lid, num_str, wpts, ymat, front_e in east_parcels:
            add_polygon_prism(f"Lot_{lid}_Yard", wpts, -0.18, -0.01, ymat, collection=col)
            n_p = len(wpts)
            for ei in range(n_p):
                is_f = ei in front_e
                add_east_wall(f"Wall_{lid}_{ei}", wpts[ei], wpts[(ei + 1) % n_p], height=1.18 if is_f else 1.85, wall_mat=mats["concrete"] if is_f else mats["building_cream"])
            cx_l = sum(p[0] for p in wpts) / n_p
            cy_l = sum(p[1] for p in wpts) / n_p
            centroids.append((num_str, round(cx_l, 2), round(cy_l, 2)))

        print("EAST_CADASTRE_CENTROIDS:", centroids)

        def _inset_quad(y0, y1, f0, f1, pad_x=0.45, pad_y=0.45):
            ya, yb = y0 + pad_y, y1 - pad_y
            return [(f0(ya) + pad_x, ya), (f1(ya) - pad_x, ya), (f1(yb) - pad_x, yb), (f0(yb) + pad_x, yb)]

        east_houses = [
            # Block 0 (1550 complex)
            ("H_E1550_N", _inset_quad(94.5, 108.5, x_front, lambda y: east_cut_x(y) - 0.8), 5.4, mats["concrete"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_E1550_S", [(x1550_sw + 0.8, y1550_sw + 0.9), (x1550_se - 0.8, y1550_se + 0.9), (east_cut_x(92.0) - 0.8, 92.0), (x_front(92.0) + 0.8, 92.0)], 4.2, mats["building_cream"], mats["roof_terracotta"], "gable", "lr"),
            # Block 1
            ("H_E1516", [(x1516_w + 0.6, 60.5), (x1516_e - 1.0, 60.5), (x_front(66.5) + 0.6, 66.5), (x_front(65.8) + 0.6, 65.8)], 4.0, mats["wall_peach"], mats["roof_terracotta"], "gable", "lr"),
            ("H_E1508", _inset_quad(52.5, 60.0, x_front, x_mid10, 0.4, 0.45), 3.9, mats["exposed_brick"], mats["roof_terracotta"], "gable", "lr"),
            ("H_EB1_30", _inset_quad(52.8, 56.8, x_mid10, lambda y: min(east_cut_x(y), baldo_s_x(y)), 0.45, 0.35), 3.5, mats["concrete"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_E1498", _inset_quad(45.5, 52.5, x_front, x_mid10, 0.4, 0.45), 3.8, mats["building_cream"], mats["roof_terracotta"], "gable", "lr"),
            ("H_EB1_40", _inset_quad(45.5, 52.0, x_mid10, east_cut_x, 0.45, 0.45), 3.6, mats["concrete_dark"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_E1488", _inset_quad(39.0, 45.5, x_front, x_mid10, 0.4, 0.45), 3.9, mats["concrete"], mats["roof_metal_dark"], "platibanda", "lr"),
            ("H_E42", _inset_quad(39.0, 45.5, x_mid10, east_cut_x, 0.45, 0.45), 3.7, mats["white"], mats["roof_terracotta"], "gable", "lr"),
            ("H_E1478_F", _inset_quad(29.0, 39.0, x_front, lambda y: avjk_sw_x(y) + 6.5, 0.4, 0.50), 4.1, mats["wall_peach"], mats["roof_terracotta"], "gable", "lr"),
            ("H_E1478_R", _inset_quad(29.5, 38.5, lambda y: avjk_sw_x(y) + 6.7, x_mid10, 0.3, 0.50), 3.5, mats["white"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_E52", _inset_quad(29.0, 39.0, x_mid10, east_cut_x, 0.45, 0.55), 3.8, mats["concrete_dark"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_E1468", _inset_quad(20.0, 29.0, x_front, x_mid10, 0.4, 0.45), 3.9, mats["wall_salmon"], mats["roof_terracotta"], "gable", "lr"),
            ("H_E1458", _inset_quad(9.5, 20.0, x_front, x_mid10, 0.4, 0.55), 4.0, mats["concrete_dark"], mats["roof_metal_dark"], "gable", "lr"),
            ("H_E89", _inset_quad(13.5, 28.5, x_mid10, east_cut_x, 0.45, 0.55), 3.8, mats["wall_ochre"], mats["roof_terracotta"], "gable", "fb"),
            ("H_E1438", [(x_front(0.0) + 0.4, 0.0), (x_mid10(3.2) - 0.45, 3.2), (x_mid10(9.0) - 0.45, 9.0), (x_front(9.0) + 0.4, 9.0)], 4.2, mats["wall_peach"], mats["roof_terracotta"], "platibanda", "lr"),
            ("H_E79", [(x_mid10(3.4) + 0.45, 3.4), (east_cut_x(10.0) - 0.5, 10.0), (east_cut_x(12.6) - 0.5, 12.6), (x_mid10(12.6) + 0.45, 12.6)], 3.6, mats["concrete"], mats["roof_metal_dark"], "flat", "lr"),
            # Block 2
            ("H_E1408", [(x_front(-23.5) + 0.4, -23.5), (x_mid10(-23.5) - 0.45, -23.5), (x_mid10(-12.2) - 0.45, -12.2), (x_front(-14.0) + 0.4, -14.0)], 4.1, mats["building_cream"], mats["roof_terracotta"], "gable", "lr"),
            ("H_EB2_40", [(x_mid10(-21.5) + 0.35, -21.5), (x_mid14(-21.5) - 0.35, -21.5), (x_mid14(-11.2) - 0.35, -11.2), (x_mid10(-12.2) + 0.35, -12.2)], 3.5, mats["concrete"], mats["roof_metal_dark"], "flat", "fb"),
            ("H_EB2_44", [(x_mid14(-21.5) + 0.35, -21.5), (east_cut_x(-21.5) - 0.5, -21.5), (east_cut_x(-7.4) - 0.5, -7.4), (x_mid14(-11.2) + 0.35, -11.2)], 3.7, mats["wall_peach"], mats["roof_terracotta"], "gable", "fb"),
            ("H_E1398", _inset_quad(-33.5, -24.0, x_front, x_mid10, 0.4, 0.45), 4.0, mats["concrete_dark"], mats["roof_metal_dark"], "platibanda", "lr"),
            ("H_E46", _inset_quad(-33.0, -22.5, x_mid10, east_cut_x, 0.45, 0.55), 3.8, mats["white"], mats["roof_terracotta"], "gable", "fb"),
            ("H_E1388", _inset_quad(-42.5, -33.5, x_front, lambda y: avjk_sw_x(y) + 12.5, 0.4, 0.45), 3.9, mats["concrete"], mats["roof_metal_dark"], "gable", "lr"),
            ("H_E1378", _inset_quad(-51.5, -42.5, x_front, lambda y: avjk_sw_x(y) + 14.0, 0.4, 0.45), 4.3, mats["white"], mats["white"], "platibanda", "lr"),
            ("H_E1368", _inset_quad(-62.5, -51.5, x_front, x_mid10, 0.4, 0.50), 4.0, mats["building_cream"], mats["concrete_dark"], "flat", "lr"),
            ("H_E31", _inset_quad(-62.0, -52.0, x_mid10, x_mid14, 0.35, 0.50), 3.5, mats["concrete_dark"], mats["roof_metal_dark"], "flat", "fb"),
            ("H_E53", _inset_quad(-62.0, -52.0, x_mid14, east_cut_x, 0.35, 0.50), 3.7, mats["wall_peach"], mats["roof_terracotta"], "gable", "fb"),
            ("H_E1358", _inset_quad(-73.0, -62.5, x_front, lambda y: avjk_sw_x(y) + 14.5, 0.4, 0.55), 4.4, mats["concrete_dark"], mats["roof_metal_dark"], "platibanda", "lr"),
            # Block 3 (1330, 1320, 44, 47 institutional with green sports mini-court!)
            ("H_E1330", _inset_quad(-96.5, -85.5, x_front, x_mid11, 0.4, 0.55), 4.1, mats["wall_peach"], mats["roof_terracotta"], "gable", "lr"),
            ("H_E1320", _inset_quad(-107.8, -96.5, x_front, x_mid11, 0.4, 0.55), 4.0, mats["building_cream"], mats["roof_terracotta"], "gable", "lr"),
            ("H_EB3_44", _inset_quad(-107.5, -85.6, x_mid11, east_cut_x, 0.45, 0.65), 4.2, mats["white"], mats["concrete_dark"], "flat", "fb"),
            ("H_E47_N", _inset_quad(-123.0, -108.5, x_front, east_cut_x, 0.5, 0.6), 4.5, mats["concrete"], mats["roof_metal_dark"], "flat", "lr"),
            ("H_E47_W", _inset_quad(-162.0, -123.0, x_front, lambda y: avjk_sw_x(y) + 6.4, 0.45, 0.4), 4.6, mats["white"], mats["roof_metal_dark"], "platibanda", "fb"),
            ("H_E47_S", _inset_quad(-183.5, -162.0, x_front, east_cut_x, 0.5, 0.7), 4.5, mats["building_cream"], mats["roof_metal_dark"], "flat", "lr"),
            # Block 4 (South of Rua Barão de Butuí: 1240; H_E1230 removed from street end)
            ("H_E1240", _inset_quad(-209.5, -200.4, x_front, lambda y: east_cut_x(y) - 0.6, 0.45, 0.5), 4.2, mats["concrete_dark"], mats["roof_metal_dark"], "gable", "lr"),
        ]
        for hs in east_houses:
            add_quad_house_world(*hs)

        # Quadra esportiva verde dentro do lote 47 (fiel à foto aérea imagem 4!)
        court_pts = _inset_quad(-150.0, -129.0, lambda y: avjk_sw_x(y) + 7.2, lambda y: east_cut_x(y) - 0.8, 0.2, 0.2)
        add_polygon_prism("Lot_E47_GreenCourt", court_pts, 0.0, 0.06, mats["ground_grass"], collection=col)

    build_east_avjk_cadastre()

    # 7. TREES & YOUNG PALMS (exact Street View + Satellite clusters!)
    tree_idx = 0
    for i in range(len(CANAL_POLYLINE) - 1):
        ax, ay = CANAL_POLYLINE[i]
        bx, by = CANAL_POLYLINE[i + 1]
        seg_len = math.hypot(bx - ax, by - ay)
        steps = max(1, int(seg_len / 13.5))
        nx_v, ny_v = -(by - ay) / max(0.1, seg_len), (bx - ax) / max(0.1, seg_len)
        for s in range(steps):
            t = (s + 0.5) / steps
            px, py = ax + (bx - ax) * t, ay + (by - ay) * t
            if abs(py - 121.0) < 14.0 or abs(py + 189.0) < 15.0 or abs(py + 59.9) < 7.5:
                continue
            for side in (-1.0, 1.0):
                tx = px + nx_v * side * float(rng.uniform(5.2, 7.0))
                ty = py + ny_v * side * float(rng.uniform(5.2, 7.0))
                is_palm = (tree_idx % 5 == 0)
                add_tree(f"Tree_Canal_{tree_idx}", tx, ty, float(rng.uniform(6.0, 9.5)), float(rng.uniform(2.5, 4.0)), mats, col, rng, palm=is_palm)
                tree_idx += 1

    # (Coqueiros do canto NW do posto removidos conforme solicitação do usuário)

    # (SE/South Stand perimeter trees now placed cleanly inside Lot 694 & Lot 20 by build_south_cadastre_lots!)

    # NE Park trees across Canal (strictly inside clipped NE_Park_Grass, North & East cuts!)
    for (wx, wy) in ((128, 129), (134, 129)):
        add_tree(f"Tree_NEPark_{tree_idx}", float(wx), float(wy), float(rng.uniform(7.5, 10.5)), float(rng.uniform(3.2, 4.4)), mats, col, rng)
        tree_idx += 1

    # Small street trees in sidewalk cutouts along R. Barão de Butuí (East unpaved wedge lot kept clear per user request!)
    for (lu, lv) in ((-40, -141.6), (-12, -141.1), (20, -140.5), (54, -139.7)):
        wx, wy = local_to_world(lu, lv)
        add_tree(f"Tree_Urban_{tree_idx}", wx, wy, float(rng.uniform(5.2, 8.0)), float(rng.uniform(2.2, 3.3)), mats, col, rng)
        tree_idx += 1

    # 8. VEHICLES (including angled cars parked under Pavilhão Social overhang just like final_step_184.png!)
    car_paints = [mats["white"], mats["car_silver"], mats["car_dark"], mats["car_blue"], mats["red_brasil"], mats["car_grey"]]
    jp_yaw = math.atan2(157.7 - (-117.4), -13.7 - (-112.8))
    gn_yaw = math.atan2(125.5 - 157.7, 80.3 - (-13.7))
    xf_yaw = math.atan2(-187.4 - 125.5, 98.1 - 80.3)

    v_idx = 0
    # Parallel parked cars along R. Dr. João Pessoa (strictly on asphalt, clear of corners, ramp & SW forecourt!)
    for lv, side_u in ((-105, -69.5), (-88, -69.5), (-44, -69.5), (-14, -69.5), (8, -69.5), (28, -62.5), (58, -69.5), (84, -62.5), (112, -69.5)):
        wx, wy = local_to_world(side_u, lv)
        add_vehicle(f"Car_JP_{v_idx}", wx, wy, jp_yaw + (0.0 if side_u > -66 else math.pi), "suv" if v_idx % 3 == 0 else "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1
    for lv in (-78, -2, 72):
        wx, wy = local_to_world(-65.5, lv)
        add_vehicle(f"Car_JP_Move_{v_idx}", wx, wy, jp_yaw, "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1

    # (Broadcast/service trucks in NW yard next to Cabines de Rádio removed per user request)

    # (Nenhum carro nem pessoa dentro do Posto RodOil conforme solicitado)

    # Pelotas city bus + traffic on R. Xavier Ferreira, Av. JK, R. Gen. Neto & R. Barão de Butuí
    add_vehicle("Bus_XavierFerreira", 81.8, 72.0, xf_yaw, "bus", mats["white"], mats, col)
    for ty in (92.0, 18.0, -42.0, -118.0, -162.0):
        frac = (125.5 - ty) / (125.5 - (-187.4))
        tx = 80.3 + frac * (98.1 - 80.3) + (1.8 if v_idx % 2 == 0 else -1.8)
        add_vehicle(f"Car_XF_{v_idx}", tx, ty, xf_yaw, "suv" if v_idx % 3 == 0 else "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1
    for ty in (-150.0, -78.0, -10.0, 52.0, 72.0, 105.0):
        frac = (ty - (-192.3)) / (116.5 - (-192.3))
        tx = 131.0 + frac * (113.9 - 131.0) + (1.8 if v_idx % 2 == 0 else -1.8)
        add_vehicle(f"Car_AvJK_{v_idx}", tx, ty, xf_yaw + math.pi, "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1
    for frac in (0.18, 0.48, 0.78):
        add_vehicle(f"Car_GenNeto_{v_idx}", -13.7 + frac * 94.0, 157.7 + frac * (-32.2), gn_yaw + math.pi, "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1
    for frac in (0.20, 0.52, 0.82):
        add_vehicle(f"Car_Butui_{v_idx}", -112.8 + frac * 210.9, -117.4 + frac * (-70.0), gn_yaw, "suv" if v_idx % 2 == 0 else "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1

    # 9. PEOPLE (Pedestrians & Xavante supporters)
    shirts = [mats["white"], mats["car_blue"], mats["yellow_stair"], mats["purple_sign"], mats["car_grey"]]
    pants = [mats["car_dark"], mats["car_blue"], mats["black"]]
    skins = [mats["skin_light"], mats["skin_med"], mats["skin_dark"]]
    p_idx = 0
    crowd_local = [
        # Fans gathered along the outer edge of the "ESTÁDIO BENTO FREITAS" checkerboard plaza (clear of outward-swinging gate leaves)
        (-59.5, -75.0), (-59.6, -66.8), (-59.4, -59.5), (-59.6, -54.0), (-59.5, -62.5),
        # Pedestrians WALKING UNDERNEATH THE PAVILHÃO SOCIAL inside the covered colonnade (u = -57.5, v = -50..-25)!
        (-57.6, -50.2), (-57.2, -44.2), (-58.0, -37.7), (-57.4, -30.2), (-57.8, -25.5),
        # Pedestrians on the RECESSED wide northern sidewalk past the ramp (u = -58.2)
        (-58.4, -5.0), (-57.8, 10.0), (-58.2, 26.0), (-58.0, 42.0),
        # Opposite sidewalk (Bar Xavante, Bendito Açaí, etc.) — centered squarely on sidewalk!
        (-72.7, -56.0), (-72.7, -51.5), (-72.5, -47.0),
        (-72.2, -22.0), (-71.9, 2.5), (-71.9, 5.0), (-71.7, 22.0), (-71.7, 52.0),
        (-58.2, 118.0), (-58.6, 126.0), (-32.0, 150.6), (-8.0, 150.8), (16.0, 151.0),
        (-48.0, -142.1), (-22.0, -141.7), (12.0, -141.1), (42.0, -140.4),
    ]
    for (lu, lv) in crowd_local:
        wx, wy = local_to_world(lu, lv)
        add_person(f"Person_{p_idx}", wx, wy, 0.15, float(rng.uniform(0, 2 * math.pi)), shirts[p_idx % len(shirts)], pants[p_idx % len(pants)], skins[p_idx % len(skins)], mats, col, xavante_fan=(p_idx % 2 == 0))
        p_idx += 1
    opp_sw_p1 = local_to_world(-72.8, -32.0)
    opp_sw_p2 = local_to_world(-72.4, -33.5)
    for (wx, wy, wz) in [(73.1, 97.2, 0.15), (73.0, 99.4, 0.15), (120.5, 96.5, 0.15), (opp_sw_p1[0], opp_sw_p1[1], 0.15), (opp_sw_p2[0], opp_sw_p2[1], 0.15), (107.7, -59.9, 0.20), (128.0, 44.0, 0.15), (132.0, -52.0, 0.15)]:
        add_person(f"Person_W_{p_idx}", wx, wy, wz, float(rng.uniform(0, 2 * math.pi)), shirts[p_idx % len(shirts)], pants[p_idx % len(pants)], skins[p_idx % len(skins)], mats, col, xavante_fan=(p_idx % 3 == 0))
        p_idx += 1


# ---------------------------------------------------------------------------
# Fast Material-Batched Mesh Merger
# ---------------------------------------------------------------------------

def merge_meshes_by_material(col):
    bpy.context.view_layer.update()
    groups = {}
    merged_objs = []
    ao_ray_mats = {
        "Mat_Concrete_Light", "Mat_Concrete_Weathered", "Mat_Concrete_Dark",
        "Mat_Brasil_Red", "Mat_Stand_RedDeck", "Mat_West_RedWall", "Mat_Entrance_CoralRed",
        "Mat_Sidewalk", "Mat_Pitch_Apron_Green", "Mat_Checker_Paver", "Mat_Precast_Wall",
        "Mat_White", "Mat_Black_Matte", "Mat_Asphalt", "Mat_Pitch_Turf",
        "Mat_Exposed_Brick", "Mat_Cobblestone", "Mat_Apt_Charcoal", "Mat_Neighbor_Cream",
    }

    # Precompute 6 cosine-hemisphere golden-spiral directions for ultra-fast baked Vertex AO
    ao_dirs = []
    golden_ang = math.pi * (3.0 - math.sqrt(5.0))
    n_rays = 6
    for ri in range(n_rays):
        z_h = (ri + 0.5) / n_rays
        r_h = math.sqrt(max(0.0, 1.0 - z_h * z_h))
        th = ri * golden_ang
        ao_dirs.append((r_h * math.cos(th), r_h * math.sin(th), z_h))

    mesh_objs = [o for o in list(col.objects) if o.type == "MESH"]
    occ_verts = []
    occ_polys = []
    for obj in mesh_objs:
        mat = obj.data.materials[0] if len(obj.data.materials) > 0 else None
        mat_name = mat.name if mat else "Default"
        is_nocollide = obj.name.startswith("NoCollide_")
        groups.setdefault((is_nocollide, mat_name), (mat, []))[1].append(obj)
        dims = obj.dimensions
        if (not is_nocollide) and (mat_name in ao_ray_mats) and max(dims.x, dims.y, dims.z) > 0.65 and len(obj.data.vertices) > 0:
            mw = obj.matrix_world
            me = obj.data
            v_off = len(occ_verts)
            occ_verts.extend(mw @ v.co for v in me.vertices)
            occ_polys.extend([tuple(v_off + vi for vi in p.vertices) for p in me.polygons])

    bvh = BVHTree.FromPolygons(occ_verts, occ_polys)

    ao_cache = {}
    max_ao_dist = 3.8

    def sample_vertex_ao(co, n_vec):
        # Snap to 0.9m spatial grid + normal direction to keep bake under 3 seconds
        key = (
            int(round(co.x * 1.1)), int(round(co.y * 1.1)), int(round(co.z * 1.1)),
            int(round(n_vec.x * 1.5)), int(round(n_vec.y * 1.5)), int(round(n_vec.z * 1.5)),
        )
        cached = ao_cache.get(key)
        if cached is not None:
            return cached
        ref = Vector((1.0, 0.0, 0.0)) if abs(n_vec.x) < 0.8 else Vector((0.0, 0.0, 1.0))
        t1 = n_vec.cross(ref).normalized()
        t2 = n_vec.cross(t1).normalized()
        orig = co + n_vec * 0.08
        occ = 0.0
        for rx, ry, rz in ao_dirs:
            d = Vector((
                t1.x * rx + t2.x * ry + n_vec.x * rz,
                t1.y * rx + t2.y * ry + n_vec.y * rz,
                t1.z * rx + t2.z * ry + n_vec.z * rz,
            ))
            loc, _, _, dist = bvh.ray_cast(orig, d, max_ao_dist)
            if loc is not None and dist > 0.02:
                occ += 1.0 - (dist / max_ao_dist)
        sky_bias = 0.94 + 0.06 * max(0.0, n_vec.z * 0.5 + 0.5)
        ao = max(0.52, min(1.0, sky_bias - (occ / n_rays) * 0.58))
        ao_cache[key] = ao
        return ao

    for (is_nocollide, mat_name), (mat, objs) in groups.items():
        new_name = f"{'NoCollide_' if is_nocollide else 'World_'}{mat_name}"
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
        col_layer = bm.loops.layers.color.new("Color")
        bake_ao = (not is_nocollide) and (mat_name in ao_ray_mats)
        for obj in objs:
            src_me = obj.data
            if len(src_me.vertices) == 0:
                continue
            tmp_bm = bmesh.new()
            tmp_bm.from_mesh(src_me)
            bmesh.ops.transform(tmp_bm, matrix=obj.matrix_world.copy(), verts=tmp_bm.verts)
            src_uv = tmp_bm.loops.layers.uv.active
            vert_map = [bm.verts.new(v.co) for v in tmp_bm.verts]
            for f in tmp_bm.faces:
                try:
                    nf = bm.faces.new([vert_map[v.index] for v in f.verts])
                    nf.smooth = f.smooth
                    n = f.normal
                    if n.length > 1e-6:
                        n = n.normalized()
                    else:
                        n = Vector((0.0, 0.0, 1.0))
                    ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
                    uv_s = 0.35
                    for nl, ol in zip(nf.loops, f.loops):
                        co = nl.vert.co
                        if src_uv is not None:
                            nl[uv_layer].uv = ol[src_uv].uv
                        else:
                            if az >= ax and az >= ay:
                                nl[uv_layer].uv = (co.x * uv_s, co.y * uv_s)
                            elif ax >= ay and ax >= az:
                                nl[uv_layer].uv = (co.y * uv_s, co.z * uv_s)
                            else:
                                nl[uv_layer].uv = (co.x * uv_s, co.z * uv_s)
                        if bake_ao:
                            v_ao = sample_vertex_ao(co, n)
                            nl[col_layer] = (v_ao, v_ao, v_ao, 1.0)
                        elif mat_name in ("Mat_Tree_Foliage", "Mat_Tree_FoliageDark"):
                            f_ao = 0.78 + 0.22 * max(0.0, n.z * 0.5 + 0.5)
                            nl[col_layer] = (f_ao, f_ao, f_ao, 1.0)
                        else:
                            nl[col_layer] = (1.0, 1.0, 1.0, 1.0)
                except ValueError:
                    pass
            tmp_bm.free()

        new_mesh = bpy.data.meshes.new(new_name)
        bm.to_mesh(new_mesh)
        bm.free()
        new_mesh.update()
        new_obj = bpy.data.objects.new(new_name, new_mesh)
        col.objects.link(new_obj)
        if mat is not None:
            new_obj.data.materials.append(mat)
        merged_objs.append(new_obj)

    for obj in list(col.objects):
        if obj not in merged_objs:
            bpy.data.objects.remove(obj, do_unlink=True)
    print(f"[Optimize] Merged {len(mesh_objs)} objects into {len(merged_objs)} material-batched meshes ({len(ao_cache)} baked AO samples).")


# ---------------------------------------------------------------------------
# Main Build Routine
# ---------------------------------------------------------------------------

def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection

    mats = {
        "pitch": make_pitch_texture(),
        "solar_panel": make_solar_panel_material(),
        "cobblestone": make_cobblestone_material(),
        "beige_tile": make_ceramic_tile_material(),
        "exposed_brick": make_brick_material(),
        "precast_wall": make_precast_panel_material(),
        "checker_paver": make_checker_paver_material(),
        "shutter_white": make_rollup_shutter_material(),
        "geb_crest": make_geb_crest_material(),
        "pav_memorial": _make_packed_asset_material("Mat_Pav_Memorial", "Pav_Memorial_Tex", "quadro_memorial_pav.png", roughness=0.22, metallic=0.06) or make_material("Mat_Pav_Memorial", (0.06, 0.06, 0.07), roughness=0.35),
        "rodoil_logo": make_rodoil_logo_material(),
        "bus_stop_sign": make_bus_stop_sign_material(),
        "hazard_plank": make_hazard_plank_material(),
        "proibido_tape": make_proibido_tape_material(),
        "gate10_sign": make_gate_sign_material("10"),
        "gate11_sign": make_gate_sign_material("11"),
        "pav_win_glass": make_pavilhao_window_material(),
        "frosted_glass": make_frosted_glass_material(),
        "chainlink_mesh": make_chainlink_mesh_material(),
        "corner_flag": make_corner_flag_material(),
        "yellow_gate": make_material("Mat_Yellow_Gate", (0.96, 0.80, 0.06), roughness=0.45, metallic=0.25),
        "concrete": make_material("Mat_Concrete_Light", (0.72, 0.70, 0.65), roughness=0.88),
        "concrete_weathered": make_material("Mat_Concrete_Weathered", (0.60, 0.59, 0.56), roughness=0.92),
        "concrete_dark": make_material("Mat_Concrete_Dark", (0.36, 0.36, 0.35), roughness=0.90),
        "wall_black": make_material("Mat_Wall_BlackPitch", (0.06, 0.06, 0.07), roughness=0.78),
        "red_brasil": make_material("Mat_Brasil_Red", (0.68, 0.08, 0.09), roughness=0.72),
        "entrance_red": make_entrance_wall_material(),
        "red_coral_deck": make_material("Mat_Stand_RedDeck", (0.58, 0.15, 0.14), roughness=0.84),
        "seat_red": make_chair_steel_material(),
        "pink_wall": make_material("Mat_West_RedWall", (0.68, 0.16, 0.18), roughness=0.82),
        "yellow_stair": make_material("Mat_Yellow_Stair", (0.90, 0.66, 0.12), roughness=0.78),
        "black": make_material("Mat_Black_Matte", (0.06, 0.06, 0.07), roughness=0.75),
        "white": make_material("Mat_White", (0.93, 0.93, 0.91), roughness=0.68),
        "white_road": make_material("Mat_Road_White", (0.92, 0.92, 0.90), roughness=0.85),
        "yellow_road": make_material("Mat_Road_Yellow", (0.88, 0.68, 0.10), roughness=0.85),
        "ciclovia_red": make_material("Mat_Ciclovia_Red", (0.52, 0.17, 0.13), roughness=0.90),
        "metal_roof": make_material("Mat_Metal_Roof", (0.68, 0.70, 0.72), roughness=0.45, metallic=0.55),
        "aluminum": make_material("Mat_Aluminum", (0.76, 0.78, 0.80), roughness=0.32, metallic=0.62),
        "glass_dark": make_material("Mat_Glass_Dark", (0.07, 0.11, 0.15), roughness=0.16, metallic=0.25),
        "pitch_win_glass": make_material("Mat_Pitch_Win_Glass", (0.72, 0.86, 0.94), roughness=0.08, metallic=0.12, alpha=0.22),
        "smoked_glass": make_material("Mat_SalaoHonra_Glass", (0.14, 0.17, 0.21), roughness=0.08, metallic=0.18, alpha=0.40),
        "balcony_glass": make_material("Mat_Balcony_Glass", (0.52, 0.62, 0.68), roughness=0.14, metallic=0.18, alpha=0.55),
        "sage_green": make_material("Mat_Wall_SageGreen", (0.44, 0.56, 0.42), roughness=0.82),
        "steel_dark": make_material("Mat_Steel_Dark", (0.14, 0.14, 0.15), roughness=0.55, metallic=0.65),
        "truss_steel": make_material("Mat_Truss_Steel", (0.24, 0.25, 0.27), roughness=0.62, metallic=0.62),
        "scoreboard_socket": make_material("Mat_Scoreboard_Socket", (0.16, 0.16, 0.18), roughness=0.50, metallic=0.55),
        "scoreboard_bulb": make_material("Mat_Scoreboard_Bulb", (0.76, 0.72, 0.62), roughness=0.26, metallic=0.08),
        "scoreboard_blue": make_material("Mat_Scoreboard_Blue", (0.04, 0.19, 0.42), roughness=0.58, metallic=0.22),
        "scoreboard_banner": make_scoreboard_banner_material(),
        "scoreboard_matrix": make_scoreboard_matrix_material(),
        "rust_steel": make_material("Mat_Rust_Lattice", (0.36, 0.19, 0.12), roughness=0.78, metallic=0.48),
        "lamp": make_material("Mat_Lamp_Glow", (1.0, 0.97, 0.88), roughness=0.2, emission=(1.0, 0.95, 0.82), emission_strength=2.2),
        "net": make_goal_net_material(),
        "goal_pole_dark": make_material("Mat_Goal_PoleDark", (0.065, 0.070, 0.078), roughness=0.55, metallic=0.35),
        "asphalt": make_material("Mat_Asphalt", (0.16, 0.17, 0.18), roughness=0.94),
        "sidewalk": make_material("Mat_Sidewalk", (0.44, 0.44, 0.43), roughness=0.90),
        "pitch_apron_green": make_material("Mat_Pitch_Apron_Green", (0.09, 0.24, 0.12), roughness=0.90),
        "urban_ground": make_material("Mat_Urban_Ground", (0.17, 0.17, 0.15), roughness=0.95),
        "ground_grass": make_material("Mat_Outer_Ground", (0.20, 0.30, 0.15), roughness=0.95),
        "dirt_lot": make_material("Mat_Dirt_Lot", (0.36, 0.34, 0.25), roughness=0.96),
        "dirt_road": make_dirt_road_material(),
        "canal_water": make_material("Mat_Canal_Water", (0.05, 0.11, 0.10), roughness=0.14, metallic=0.12),
        "wood_timber": make_material("Mat_Wood_Timber", (0.38, 0.25, 0.14), roughness=0.88),
        "shutter_brown": make_material("Mat_Shutter_Brown", (0.24, 0.14, 0.10), roughness=0.62, metallic=0.25),
        "building_cream": make_material("Mat_Neighbor_Cream", (0.84, 0.80, 0.72), roughness=0.84),
        "wall_peach": make_material("Mat_Wall_Peach", (0.86, 0.72, 0.58), roughness=0.84),
        "wall_pink": make_material("Mat_Wall_Pink", (0.82, 0.62, 0.62), roughness=0.84),
        "wall_ochre": make_material("Mat_Wall_Ochre", (0.78, 0.64, 0.44), roughness=0.85),
        "wall_salmon": make_material("Mat_Wall_Salmon", (0.76, 0.52, 0.44), roughness=0.84),
        "sky_blue": make_material("Mat_Wall_SkyBlue", (0.45, 0.68, 0.84), roughness=0.82),
        "cobalt_blue": make_material("Mat_Wall_CobaltBlue", (0.10, 0.28, 0.72), roughness=0.80),
        "mustard_yellow": make_material("Mat_Wall_Mustard", (0.78, 0.62, 0.18), roughness=0.82),
        "apt_dark": make_material("Mat_Apt_Charcoal", (0.18, 0.20, 0.23), roughness=0.72),
        "roof_terracotta": make_material("Mat_Roof_Terracotta", (0.56, 0.23, 0.13), roughness=0.85),
        "roof_metal_dark": make_material("Mat_Roof_MetalDark", (0.30, 0.32, 0.34), roughness=0.58, metallic=0.45),
        "foliage": make_material("Mat_Tree_Foliage", (0.11, 0.30, 0.09), roughness=0.92),
        "foliage_dark": make_material("Mat_Tree_FoliageDark", (0.07, 0.21, 0.06), roughness=0.92),
        "trunk": make_material("Mat_Tree_Trunk", (0.25, 0.17, 0.11), roughness=0.95),
        "blue_sign": make_material("Mat_Sign_Blue", (0.08, 0.24, 0.58), roughness=0.55),
        "lime_green": make_material("Mat_SaquePague_Green", (0.28, 0.72, 0.14), roughness=0.45),
        "gold_accent": make_material("Mat_RodOil_Gold", (0.86, 0.72, 0.40), roughness=0.52),
        "blue_tank": make_material("Mat_WaterTank_Blue", (0.10, 0.38, 0.68), roughness=0.45),
        "toilet_black": make_material("Mat_Toilet_Black", (0.06, 0.065, 0.075), roughness=0.42),
        "toilet_red": make_material("Mat_Toilet_Red", (0.76, 0.09, 0.11), roughness=0.42),
        "toilet_roof": make_material("Mat_Toilet_Roof", (0.90, 0.89, 0.83), roughness=0.52),
        "toilet_sign_f": make_toilet_sign_material(True),
        "toilet_sign_m": make_toilet_sign_material(False),
        "purple_sign": make_material("Mat_Sign_Purple", (0.36, 0.10, 0.48), roughness=0.55),
        "car_silver": make_material("Mat_Car_Silver", (0.72, 0.74, 0.76), roughness=0.28, metallic=0.65),
        "car_dark": make_material("Mat_Car_Dark", (0.10, 0.11, 0.13), roughness=0.30, metallic=0.50),
        "car_blue": make_material("Mat_Car_Blue", (0.10, 0.24, 0.48), roughness=0.30, metallic=0.55),
        "car_grey": make_material("Mat_Car_Grey", (0.34, 0.36, 0.38), roughness=0.32, metallic=0.50),
        "tire": make_material("Mat_Tire_Black", (0.04, 0.04, 0.05), roughness=0.90),
        "skin_light": make_material("Mat_Skin_Light", (0.85, 0.68, 0.56), roughness=0.80),
        "skin_med": make_material("Mat_Skin_Med", (0.68, 0.48, 0.36), roughness=0.80),
        "skin_dark": make_material("Mat_Skin_Dark", (0.40, 0.25, 0.17), roughness=0.82),
        "vest_wall_grey": make_material("Mat_Vest_Wall_Grey", (0.76, 0.76, 0.74), roughness=0.82),
        "vest_tile_grid": make_white_square_tile_material(),
        "vest_pvc_ceil": make_white_pvc_ceiling_material(),
        "vest_upper_white": make_material("Mat_Vest_Upper_White", (0.85, 0.84, 0.81), roughness=0.88),
        "vest_shower_floor": make_material("Mat_Vest_Shower_Floor", (0.14, 0.27, 0.28), roughness=0.32, metallic=0.06),
        "vest_epoxy_green": make_material("Mat_Vest_Epoxy_Green", (0.24, 0.42, 0.30), roughness=0.38, metallic=0.04),
        "vest_tile": make_material("Mat_Vest_Tile", (0.86, 0.85, 0.81), roughness=0.25, metallic=0.04),
        "vest_granite": make_material("Mat_Vest_Granite", (0.08, 0.08, 0.09), roughness=0.18, metallic=0.12),
        "vest_locker_header": _make_packed_asset_material("Mat_Vest_LockerHeader", "Vest_LockerHeader_Tex", "vest_locker_headers.png", roughness=0.38, metallic=0.06) or make_material("Mat_Vest_LockerHeader", (0.68, 0.08, 0.09), roughness=0.55),
        "vest_mirror": make_material("Mat_Vest_Mirror", (0.78, 0.84, 0.88), roughness=0.04, metallic=0.96),
        "vest_chair_red": make_material("Mat_Vest_Chair_Red", (0.82, 0.12, 0.08), roughness=0.36, metallic=0.04),
        "vest_led": make_material("Mat_Vest_LED", (0.98, 0.99, 1.0), roughness=0.15, emission=(0.98, 0.99, 1.0), emission_strength=2.6),
        "vest_exit_sign": make_material("Mat_Vest_ExitSign", (0.08, 0.65, 0.24), roughness=0.35, emission=(0.08, 0.65, 0.24), emission_strength=1.2),
    }

    # STADIUM ROOT rotated to TRUE GEOGRAPHIC ORIENTATION (19.585 deg NNE-SSW)
    stadium_root = bpy.data.objects.new("Stadium_Root", None)
    col.objects.link(stadium_root)
    stadium_root.location = Vector((0.0, 0.0, 0.0))
    stadium_root.rotation_euler = Euler((0.0, 0.0, -math.pi / 2.0 - PITCH_AZIMUTH_RAD), "XYZ")

    # 1. GRAMADO OFICIAL (com abertura exata em x = 6.53..8.88, y = -39.00..-38.775 para a saída do túnel na faixa verde-clara!)
    pitch_mesh = bpy.data.meshes.new("Pitch_Turf")
    pitch_obj = bpy.data.objects.new("Pitch_Turf", pitch_mesh)
    col.objects.link(pitch_obj)
    pitch_obj.parent = stadium_root
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for px0, py0, px1, py1 in (
        (-58.0, -39.0, 6.53, 39.0),
        (8.88, -39.0, 58.0, 39.0),
        (6.53, -38.775, 8.88, 39.0),
    ):
        pts_q = [(px0, py0), (px1, py0), (px1, py1), (px0, py1)]
        face = bm.faces.new([bm.verts.new((px_q, py_q, 0.0)) for (px_q, py_q) in pts_q])
        for loop, (px_q, py_q) in zip(face.loops, pts_q):
            loop[uv_layer].uv = ((px_q + 58.0) / 116.0, (py_q + 39.0) / 78.0)
    bm.to_mesh(pitch_mesh)
    bm.free()
    pitch_obj.data.materials.append(mats["pitch"])

    build_goal("Goal_North", -52.5, 1.0, mats["white"], mats["net"], mats["goal_pole_dark"], parent_root=stadium_root, collection=col)
    build_goal("Goal_South", 52.5, -1.0, mats["white"], mats["net"], mats["goal_pole_dark"], parent_root=stadium_root, collection=col)
    for cx in (-52.5, 52.5):
        for cy in (-34.0, 34.0):
            add_cylinder(f"CornerFlag_Pole_{cx}_{cy}", (cx, cy, 0.78), 0.025, 1.56, mats["white"], 8, parent=stadium_root, collection=col)
            add_double_flag_panel(f"NoCollide_CornerFlag_Cloth_{cx}_{cy}", (cx + 0.42, cy, 1.26), 0.84, 0.56, mats["corner_flag"], segs_x=8, parent=stadium_root, collection=col)

    bowl_steps, bowl_step_d, bowl_step_h, bowl_base_z = 16, 0.92, 0.48, 2.45
    bowl_top_z = bowl_base_z + bowl_steps * bowl_step_h  # 10.13m (Geral, Norte e Curvas SE/NE)
    south_steps = 22
    south_parapet_h = 2.4
    east_north_parapet_h = 2.2  # mureta uniforme na altura baixa (12.33m) na Geral, Norte e Curvas SE/NE
    corner_r_se, corner_r_ne = 4.2, 10.5

    # 2. ARQUIBANCADA LESTE ("GERAL" — 6 vomitórios na distribuição real da foto + 6 escadas vazadas de ferro + 6 portas!)
    # - Vai do túnel da ambulância (x = -46.0) até a Curva Sudeste (x = +52.3) -> 98.3m, centro em east_cx = +3.15
    # - Distribuição real da foto: 1º vomitório próximo ao túnel (-39.0), vão central mais largo (-8.5 .. +10.0)
    #   emoldurando o meio-campo (x = 0) e 6º vomitório próximo à Curva SE (+41.5)!
    east_x_min, east_x_max = -56.5 + corner_r_ne, 56.5 - corner_r_se
    east_len, east_cx = east_x_max - east_x_min, (east_x_min + east_x_max) * 0.5
    east_vom_xs = [-39.0, -23.5, -8.5, 10.0, 26.0, 41.5]
    east_vom_lxs = [wx - east_cx for wx in east_vom_xs]
    east_win_xs = [-43.1, -32.3, -30.2, -19.6, -16.0, -12.4, -0.8, 2.2, 14.2, 18.0, 21.8, 32.7, 34.8, 45.6, 49.2]
    east_win_lxs = [wx - east_cx for wx in east_win_xs]
    build_stepped_stand(
        name="Arquibancada_Leste", length=east_len, num_steps=bowl_steps, step_depth=bowl_step_d, step_height=bowl_step_h, base_z=bowl_base_z,
        mat_concrete=mats["concrete"], mat_wall=mats["wall_black"], mat_rail=mats["steel_dark"], mat_parapet=mats["black"],
        origin=(east_cx, 39.0, 0.0), rot_z=0.0, vomitory_positions=east_vom_lxs,
        mat_yellow=mats["yellow_stair"], mat_red=mats["red_brasil"], mat_dark=mats["black"], mat_back_ext=mats["concrete_weathered"],
        paint_red_tiers=False, open_back_frame=True, parapet_height=east_north_parapet_h, side_wall_left=False, side_wall_right=False,
        lower_door_positions=east_vom_lxs, lower_door_w=1.48, lower_door_h=2.08,
        lower_win_positions=east_win_lxs, lower_win_w=1.05, lower_win_z0=1.60, lower_win_z1=2.10,
        mat_win_glass=mats["pitch_win_glass"],
        parent_root=stadium_root, collection=col,
    )
    # 6 ESCADAS VAZADAS DE FERRO DE ACESSO AO CAMPO + 6 PORTAS INTERATIVAS SOB OS VOMITÓRIOS DA GERAL!
    east_emerg_spec = [
        ("GE1", -39.0, +1.0),  # norte 1 (próximo ao túnel) -> desce para sul
        ("GE2", -23.5, -1.0),  # norte 2 -> desce para norte (par simétrico com GE1)
        ("GE3",  -8.5, +1.0),  # centro-norte -> desce para sul (emoldura o meio-campo)
        ("GE4",  10.0, -1.0),  # centro-sul -> desce para norte (par simétrico com GE3)
        ("GE5",  26.0, +1.0),  # sul 1 -> desce para sul
        ("GE6",  41.5, -1.0),  # sul 2 (próximo à Curva SE) -> desce para norte (par simétrico com GE5)
    ]
    for etag, ex, dir_x in east_emerg_spec:
        build_iron_emergency_stair_east(f"East_Emerg_{etag}", ex, dir_x, 39.0, bowl_base_z, mats, stadium_root, col)
        # Batente metálico real no vão de 1.48x2.08m dando acesso livre direto à parte abaixo da Arquibancada Leste!
        add_box(f"East_DoorFrameL_{etag}", (ex - 0.72, 38.75, 1.04), (0.08, 0.56, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"East_DoorFrameR_{etag}", (ex + 0.72, 38.75, 1.04), (0.08, 0.56, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"East_DoorFrameT_{etag}", (ex, 38.75, 2.06), (1.52, 0.56, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"East_UnderLamp_{etag}", (ex, 41.2, 2.41), (1.10, 0.24, 0.06), mats["lamp"], parent=stadium_root, collection=col)
        add_box(f"NoCollide_East_CeilingLamp_{etag}", (ex, 46.5, 2.41), (1.30, 0.28, 0.06), mats["lamp"], parent=stadium_root, collection=col)

    # Banheiros químicos na Geral da Juscelino (lado direito interno, longe do parapeito):
    # - 2 conjuntos de 4 no início/Sul (GE5-GE6 e GE4-GE5)
    # - 1 conjunto de 8 (4 Fem + 4 Masc) entre o penúltimo (GE2=-23.5) e último (GE1=-39.0) vomitório
    east_wc_sets = [
        ("Geral_WC", 46.22, ((32.40, 33.82), (35.58, 37.00))),
        ("Geral2_WC", 46.22, ((17.40, 18.82), (20.58, 22.00))),
        ("GeralN_WC", 46.76, ((-35.95, -34.63, -33.31, -31.99), (-30.51, -29.19, -27.87, -26.55))),
    ]
    for prefix_wc, y_wc_stad, (fem_xs, masc_xs) in east_wc_sets:
        for g_tag, xs_list, body_m, sign_m in (
            ("Fem", fem_xs, mats["toilet_red"], mats["toilet_sign_f"]),
            ("Masc", masc_xs, mats["toilet_black"], mats["toilet_sign_m"]),
        ):
            for ui, xs_wc in enumerate(xs_list):
                add_chemical_toilet_unit(
                    f"{prefix_wc}_{g_tag}_{ui}",
                    local_to_world(y_wc_stad, -xs_wc),
                    2.66,
                    (COS_AZ, -SIN_AZ),
                    body_m,
                    sign_m,
                    mats,
                    col,
                )

    # 3. ARQUIBANCADA SUL ("A MAIOR E MAIS FIEL", 22 degraus reais com passo 0.48m -> 13.01m + mureta 2.4m = 15.41m!)
    south_depth = south_steps * bowl_step_d
    south_step_h = bowl_step_h
    south_top_z = bowl_base_z + south_steps * south_step_h  # 13.01m (topo com mureta = 15.41m)
    south_y_west, south_y_east = -32.5, 39.0 - corner_r_se  # -32.5 .. +34.8 -> length = 67.3m (centrada em +1.15!)
    south_len, south_cy = south_y_east - south_y_west, (south_y_west + south_y_east) * 0.5
    # 4 vomitórios distribuídos na proporção real (os 2 centrais em y = +9.5 e -9.5 -> ~5.8m longe das traves em ±3.66!)
    # Lembrando que com rot_z = -pi/2, y_stad = south_cy - lx:
    south_vom_ys = [27.5, 9.5, -9.5, -26.5]
    south_vom_lxs = [south_cy - wy for wy in south_vom_ys]
    south_win_ys = [31.5, 19.6, 17.0, 5.8, 2.8, -2.8, -5.8, -17.0, -19.6, -29.8]
    south_win_lxs = [south_cy - wy for wy in south_win_ys]
    build_stepped_stand(
        name="Arquibancada_Sul", length=south_len, num_steps=south_steps, step_depth=bowl_step_d, step_height=south_step_h, base_z=bowl_base_z,
        mat_concrete=mats["concrete"], mat_wall=mats["wall_black"], mat_rail=mats["steel_dark"], mat_parapet=mats["black"],
        origin=(56.5, south_cy, 0.0), rot_z=-math.pi / 2.0, vomitory_positions=south_vom_lxs,
        mat_yellow=mats["yellow_stair"], mat_red=mats["red_brasil"], mat_dark=mats["black"], mat_back_ext=mats["concrete_weathered"],
        paint_red_tiers=False, open_back_frame=True, parapet_height=south_parapet_h, side_wall_left=False, side_wall_right=False,
        lower_door_positions=south_vom_lxs, lower_door_w=1.48, lower_door_h=2.08,
        lower_win_positions=south_win_lxs, lower_win_w=1.05, lower_win_z0=1.60, lower_win_z1=2.10,
        mat_win_glass=mats["pitch_win_glass"],
        inner_pillar_z0_span=(-20.0, -10.0, 3.62),
        parent_root=stadium_root, collection=col,
    )

    # Fechamento liso em rampa contínua nos cantos SE (12.33m->15.41m) e SW (12.81m->15.41m):
    # face interna (voltada ao campo/degraus) preta e face externa voltada para fora em concreto!
    sw_steps = 17
    sw_corner_top = bowl_base_z + sw_steps * bowl_step_h + 2.2
    se_corner_top = bowl_top_z + east_north_parapet_h
    sx_par_in = 56.5 + south_depth + 0.28
    sx_par_out = 56.5 + south_depth + 0.56
    add_x_sloped_corner_wall(
        "South_SE_CornerParapet_In",
        56.5 + bowl_steps * bowl_step_d,
        56.5 + south_depth,
        sx_par_in,
        south_y_east - 0.05,
        south_y_east + 0.17,
        bowl_top_z - 0.55,
        south_top_z - 0.55,
        se_corner_top,
        south_top_z + south_parapet_h,
        mats["black"],
        parent=stadium_root,
        collection=col,
    )
    add_x_sloped_corner_wall(
        "South_SE_CornerParapet_Out",
        56.5 + bowl_steps * bowl_step_d,
        56.5 + south_depth,
        sx_par_out,
        south_y_east + 0.17,
        south_y_east + 0.45,
        bowl_top_z - 0.55,
        south_top_z - 0.55,
        se_corner_top,
        south_top_z + south_parapet_h,
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )
    add_box(
        "South_SE_CornerBackCap",
        ((sx_par_in + sx_par_out) * 0.5, south_y_east + 0.13, (south_top_z - 0.55 + south_top_z + south_parapet_h) * 0.5),
        (sx_par_out - sx_par_in, 0.12, south_parapet_h + 0.55),
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )
    add_x_sloped_corner_wall(
        "South_SW_CornerParapet_In",
        56.5 + sw_steps * bowl_step_d,
        56.5 + south_depth,
        sx_par_in,
        south_y_west - 0.17,
        south_y_west + 0.05,
        bowl_base_z + sw_steps * bowl_step_h - 0.55,
        south_top_z - 0.55,
        sw_corner_top,
        south_top_z + south_parapet_h,
        mats["black"],
        parent=stadium_root,
        collection=col,
    )
    add_x_sloped_corner_wall(
        "South_SW_CornerParapet_Out",
        56.5 + sw_steps * bowl_step_d,
        56.5 + south_depth,
        sx_par_out,
        south_y_west - 0.42,
        south_y_west - 0.17,
        bowl_base_z + sw_steps * bowl_step_h - 0.55,
        south_top_z - 0.55,
        sw_corner_top,
        south_top_z + south_parapet_h,
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )
    add_box(
        "South_SW_CornerBackCap",
        ((sx_par_in + sx_par_out) * 0.5, south_y_west - 0.13, (south_top_z - 0.55 + south_top_z + south_parapet_h) * 0.5),
        (sx_par_out - sx_par_in, 0.12, south_parapet_h + 0.55),
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )

    # -----------------------------------------------------------------------
    # 3A-1. 4 ESCADAS VERMELHAS DE SAÍDA DE EMERGÊNCIA NA LINHA DE CADA VOMITÓRIO
    # (Bem afastadas da goleira ±3.66m! Os dois lances centrais ficam em ±9.5m e descem
    #  para fora da área do gol, em pares simétricos idênticos às fotos reais!)
    # -----------------------------------------------------------------------
    emerg_stairs_spec = [
        ("E1", 27.5, -1.0),   # extremo leste -> desce para oeste (+27.5 -> +23.1)
        ("E2",  9.5, +1.0),   # centro-leste -> desce para leste (+9.5 -> +13.9, 5.8m longe da trave!)
        ("W1", -9.5, -1.0),   # centro-oeste -> desce para oeste (-9.5 -> -13.9, 5.8m longe da trave!)
        ("W2", -26.5, +1.0),  # extremo oeste -> desce para leste (-26.5 -> -22.1)
    ]
    for etag, ey, dir_y in emerg_stairs_spec:
        build_iron_emergency_stair(f"South_Emerg_{etag}", ey, dir_y, 56.5, -1.0, bowl_base_z, mats, stadium_root, col)
        # Batente metálico real no vão de 1.48x2.08m dando acesso livre direto à parte abaixo da Arquibancada Sul!
        # (A folha articulada da porta é montada dinamicamente em Three.js para abrir e fechar em tempo real!)
        add_box(f"South_DoorFrameL_{etag}", (56.25, ey - 0.72, 1.04), (0.56, 0.08, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"South_DoorFrameR_{etag}", (56.25, ey + 0.72, 1.04), (0.56, 0.08, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"South_DoorFrameT_{etag}", (56.25, ey, 2.06), (0.56, 1.52, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"South_UnderLamp_{etag}", (58.7, ey, 2.85), (0.24, 1.10, 0.06), mats["lamp"], parent=stadium_root, collection=col)
        add_box(f"NoCollide_South_CeilingLamp_{etag}", (65.0, ey, 3.37), (0.28, 1.30, 0.06), mats["lamp"], parent=stadium_root, collection=col)

    # Nível do piso superior da Arquibancada Sul (z=3.62m) + escadaria de transição na mudança de nível entre Curva Sudeste (2.66m) e Sul (3.62m)
    south_v_step_start = max(3, int(south_steps * 0.34))
    south_v_floor_zc = max(0.2, bowl_base_z + south_v_step_start * south_step_h - 2.3)  # 3.51m
    south_floor_bot = south_v_floor_zc - 0.11  # 3.40m
    south_floor_top = south_v_floor_zc + 0.11  # 3.62m
    south_guard_top = south_floor_top + 1.35   # 4.97m

    for si in range(5):
        t_s = (si + 1) / 5.0
        sy_c = south_y_east + (2.40 - (si * 0.48 + 0.24))
        sy_outer = south_y_east + (2.40 - si * 0.48)
        sz_top = 2.66 + t_s * (south_floor_top - 2.66)
        sx_min = 60.15
        sx_max = 52.3 + math.sqrt(18.92 ** 2 - (sy_outer - south_y_east) ** 2) + 0.08
        add_box(
            f"South_SE_UpperStair_{si:02d}",
            ((sx_min + sx_max) * 0.5, sy_c, (2.66 + sz_top) * 0.5),
            (sx_max - sx_min, 0.52, sz_top - 2.66),
            mats["concrete_weathered"],
            parent=stadium_root,
            collection=col,
        )

    # Fechamento em concreto do 1º nível apenas na metade SE (do placar y=+1.15 até a Curva SE y=+34.8),
    # com vão de porta real caminhável em y=+27.5 alinhado com a última porta de acesso ao campo (E1),
    # duas janelas na parede do fundo do vestiário iguais à do banheiro (y=12.10..14.00 e 15.10..17.00, z=1.65..2.25)
    # e janela central ao fundo do corredor do banheiro do vestiário (y=21.92..23.82, z=1.65..2.25)!
    ext_door_y = 27.5
    ext_door_w = 1.48
    ext_door_h = 2.08
    ext_wall_x = 56.5 + south_depth + 0.14
    vest_wins = ((12.10, 14.00), (15.10, 17.00))
    vest_win_z0, vest_win_z1 = 1.65, 2.25
    wet_win_y0, wet_win_y1 = 21.92, 23.82
    wet_win_z0, wet_win_z1 = 1.65, 2.25
    w1_y_cur = 1.15
    for wi_v, (vy0, vy1) in enumerate(vest_wins):
        add_box(
            f"South_SE_GroundWall_W1_{wi_v}",
            (ext_wall_x, 0.5 * (w1_y_cur + vy0), south_floor_bot * 0.5),
            (0.28, vy0 - w1_y_cur, south_floor_bot),
            mats["concrete_weathered"],
            parent=stadium_root,
            collection=col,
        )
        add_box(
            f"South_SE_GroundWall_VestWinBot_{wi_v}",
            (ext_wall_x, 0.5 * (vy0 + vy1), vest_win_z0 * 0.5),
            (0.28, vy1 - vy0 + 0.02, vest_win_z0),
            mats["concrete_weathered"],
            parent=stadium_root,
            collection=col,
        )
        add_box(
            f"South_SE_GroundWall_VestWinTop_{wi_v}",
            (ext_wall_x, 0.5 * (vy0 + vy1), 0.5 * (vest_win_z1 + south_floor_bot)),
            (0.28, vy1 - vy0 + 0.02, south_floor_bot - vest_win_z1),
            mats["concrete_weathered"],
            parent=stadium_root,
            collection=col,
        )
        vy_c = 0.5 * (vy0 + vy1)
        vz_c = 0.5 * (vest_win_z0 + vest_win_z1)
        vw_h = vest_win_z1 - vest_win_z0
        add_box(f"South_VestWin{wi_v}_Sill", (ext_wall_x - 0.02, vy_c, vest_win_z0 + 0.025), (0.38, vy1 - vy0 + 0.04, 0.05), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"South_VestWin{wi_v}_Head", (ext_wall_x - 0.02, vy_c, vest_win_z1 - 0.025), (0.38, vy1 - vy0 + 0.04, 0.05), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"South_VestWin{wi_v}_JambL", (ext_wall_x - 0.02, vy0 + 0.025, vz_c), (0.38, 0.05, vw_h), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"South_VestWin{wi_v}_JambR", (ext_wall_x - 0.02, vy1 - 0.025, vz_c), (0.38, 0.05, vw_h), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"South_VestWin{wi_v}_Glass", (ext_wall_x - 0.02, vy_c, vz_c), (0.03, vy1 - vy0 - 0.08, vw_h - 0.08), mats["pitch_win_glass"], parent=stadium_root, collection=col)
        w1_y_cur = vy1
    add_box(
        "South_SE_GroundWall_W1_End",
        (ext_wall_x, 0.5 * (w1_y_cur + wet_win_y0), south_floor_bot * 0.5),
        (0.28, wet_win_y0 - w1_y_cur, south_floor_bot),
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )
    add_box(
        "South_SE_GroundWall_W2",
        (ext_wall_x, 0.5 * (wet_win_y1 + (ext_door_y - ext_door_w * 0.5)), south_floor_bot * 0.5),
        (0.28, (ext_door_y - ext_door_w * 0.5) - wet_win_y1, south_floor_bot),
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )
    add_box(
        "South_SE_GroundWall_WinBot",
        (ext_wall_x, 0.5 * (wet_win_y0 + wet_win_y1), wet_win_z0 * 0.5),
        (0.28, wet_win_y1 - wet_win_y0 + 0.02, wet_win_z0),
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )
    add_box(
        "South_SE_GroundWall_WinTop",
        (ext_wall_x, 0.5 * (wet_win_y0 + wet_win_y1), 0.5 * (wet_win_z1 + south_floor_bot)),
        (0.28, wet_win_y1 - wet_win_y0 + 0.02, south_floor_bot - wet_win_z1),
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )
    add_box("South_WetWin_Sill", (ext_wall_x, 0.5 * (wet_win_y0 + wet_win_y1), wet_win_z0 + 0.025), (0.34, wet_win_y1 - wet_win_y0 + 0.04, 0.05), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("South_WetWin_Head", (ext_wall_x, 0.5 * (wet_win_y0 + wet_win_y1), wet_win_z1 - 0.025), (0.34, wet_win_y1 - wet_win_y0 + 0.04, 0.05), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("South_WetWin_JambL", (ext_wall_x, wet_win_y0 + 0.025, 0.5 * (wet_win_z0 + wet_win_z1)), (0.34, 0.05, wet_win_z1 - wet_win_z0), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("South_WetWin_JambR", (ext_wall_x, wet_win_y1 - 0.025, 0.5 * (wet_win_z0 + wet_win_z1)), (0.34, 0.05, wet_win_z1 - wet_win_z0), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("South_WetWin_Glass", (ext_wall_x, 0.5 * (wet_win_y0 + wet_win_y1), 0.5 * (wet_win_z0 + wet_win_z1)), (0.03, wet_win_y1 - wet_win_y0 - 0.08, wet_win_z1 - wet_win_z0 - 0.08), mats["pitch_win_glass"], parent=stadium_root, collection=col)
    add_box(
        "South_SE_GroundWall_E",
        (ext_wall_x, 0.5 * ((ext_door_y + ext_door_w * 0.5) + south_y_east), south_floor_bot * 0.5),
        (0.28, south_y_east - (ext_door_y + ext_door_w * 0.5), south_floor_bot),
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )
    add_box(
        "South_SE_GroundWall_Lintel",
        (ext_wall_x, ext_door_y, 0.5 * (ext_door_h + south_floor_bot)),
        (0.28, ext_door_w + 0.04, south_floor_bot - ext_door_h),
        mats["concrete_weathered"],
        parent=stadium_root,
        collection=col,
    )
    add_box("South_ExtDoorFrameL_E1", (ext_wall_x, ext_door_y - 0.72, 1.04), (0.34, 0.08, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("South_ExtDoorFrameR_E1", (ext_wall_x, ext_door_y + 0.72, 1.04), (0.34, 0.08, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("South_ExtDoorFrameT_E1", (ext_wall_x, ext_door_y, 2.06), (0.34, 1.52, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
    # Parede transversal logo após a porta E1 (y=28.55, da mureta do campo x=56.45 até a parede externa x=76.76) fechando a entrada da Curva SE com 2 portas!
    se_div_y = 28.55
    for si in range(4):
        sx0 = 56.45 if si == 0 else (56.5 + si * bowl_step_d)
        sx1 = 60.15 if si == 3 else (56.5 + (si + 1) * bowl_step_d)
        if si == 0:
            sz_top = 2.22
        else:
            sz_top = min(south_floor_bot, bowl_base_z + (si + 1) * south_step_h - (south_step_h + 0.55))
        add_box(f"South_SE_DivWall_Step_{si:02d}", (0.5 * (sx0 + sx1), se_div_y, sz_top * 0.5), (sx1 - sx0, 0.28, sz_top), mats["concrete_weathered"], parent=stadium_root, collection=col)
    div_door1_x = 61.50
    div_door2_x = 72.50
    div_hw = ext_door_w * 0.5  # 0.74
    for dtag, dx0, dx1 in (
        ("Mid0", 60.15, div_door1_x - div_hw),
        ("Mid1", div_door1_x + div_hw, div_door2_x - div_hw),
        ("Mid2", div_door2_x + div_hw, 76.76),
    ):
        add_box(f"South_SE_DivWall_{dtag}", (0.5 * (dx0 + dx1), se_div_y, south_floor_bot * 0.5), (dx1 - dx0, 0.28, south_floor_bot), mats["concrete_weathered"], parent=stadium_root, collection=col)
    for di, dx_c in enumerate((div_door1_x, div_door2_x), start=1):
        add_box(f"South_SE_DivWall_Lintel{di}", (dx_c, se_div_y, 0.5 * (ext_door_h + south_floor_bot)), (ext_door_w + 0.04, 0.28, south_floor_bot - ext_door_h), mats["concrete_weathered"], parent=stadium_root, collection=col)
        add_box(f"South_SE_DivDoorFrameL_{di}", (dx_c - 0.72, se_div_y, 1.04), (0.08, 0.34, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"South_SE_DivDoorFrameR_{di}", (dx_c + 0.72, se_div_y, 1.04), (0.08, 0.34, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"South_SE_DivDoorFrameT_{di}", (dx_c, se_div_y, 2.06), (1.52, 0.34, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)

    # Vestiário sob o 1º andar da Arquibancada Sul (fiel ao vídeo: corredor, banheiros, chuveiros, cadeiras e armários)
    build_south_locker_room(mats, stadium_root, col, bowl_step_d, bowl_base_z, south_step_h, south_floor_bot)
    # Mureta de proteção na ponta externa SE (x=71.22..77.30) e fechamento completo do 1º andar ligando à Curva SE + fechamento lateral na ponta SW
    add_box("South_SE_StepBackGroundWall", (0.5 * (71.22 + 77.02), south_y_east, south_floor_bot * 0.5), (77.02 - 71.22, 0.30, south_floor_bot), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("South_SE_SecondFloorGuardParapet", (0.5 * (71.22 + 77.30), south_y_east, 0.5 * (south_floor_bot + south_guard_top)), (77.30 - 71.22, 0.30, south_guard_top - south_floor_bot), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("South_SW_FirstFloorCloseWall", (68.70, south_y_west, south_floor_top * 0.5), (17.20, 0.30, south_floor_top), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("South_SW_SecondFloorGuardParapet", (0.5 * (63.10 + 77.30), south_y_west, 0.5 * (south_floor_bot + south_guard_top)), (77.30 - 63.10, 0.30, south_guard_top - south_floor_bot), mats["concrete_weathered"], parent=stadium_root, collection=col)
    for fi in range(4):
        fx_c = 56.5 + (fi + 0.5) * bowl_step_d
        fz_top = 2.22 if fi == 0 else min(south_floor_top, bowl_base_z + (fi + 1) * south_step_h - (south_step_h + 0.50))
        add_box(f"South_SW_FirstFloorCloseFront_{fi:02d}", (fx_c, south_y_west, fz_top * 0.5), (bowl_step_d + 0.04, 0.30, fz_top), mats["concrete_weathered"], parent=stadium_root, collection=col)
    # Pilar estrutural de concreto bem na ponta SW da Arquibancada Sul (apoio da mureta superior e da quina externa)
    add_box("South_SW_CornerCol", (56.5 + south_depth + 0.45, south_y_west + 0.22, (south_top_z + south_parapet_h) * 0.5), (0.72, 0.65, south_top_z + south_parapet_h), mats["concrete_weathered"], parent=stadium_root, collection=col)

    # Conjuntos de 4 banheiros químicos (2 Fem + 2 Masc) nos cantos SE e SW da Arquibancada Sul (lado interno sob as arquibancadas, longe do parapeito)
    south_wc_sets = [
        ("SouthSE_WC", ((19.00, 20.42), (22.18, 23.60))),
        ("SouthSW_WC", ((-18.20, -16.78), (-15.02, -13.60))),
    ]
    for prefix_wc, (fem_ys, masc_ys) in south_wc_sets:
        for g_tag, ys_list, body_m, sign_m in (
            ("Fem", fem_ys, mats["toilet_red"], mats["toilet_sign_f"]),
            ("Masc", masc_ys, mats["toilet_black"], mats["toilet_sign_m"]),
        ):
            for ui, ys_wc in enumerate(ys_list):
                add_chemical_toilet_unit(
                    f"{prefix_wc}_{g_tag}_{ui}",
                    local_to_world(ys_wc, -65.55),
                    south_floor_top,
                    (-SIN_AZ, -COS_AZ),
                    body_m,
                    sign_m,
                    mats,
                    col,
                )

    # -----------------------------------------------------------------------
    # 3A-3. INÍCIO DE CURVA NO CANTO SUDOESTE (2 segmentos curvos: 0° -> -24° -> -48°)
    # -----------------------------------------------------------------------
    sw_depth = sw_steps * bowl_step_d
    sw_step_h = bowl_step_h  # 0.48m -> 17 degraus até 10.61m + mureta 2.2m = 12.81m
    sw_top_z = bowl_base_z + sw_steps * sw_step_h
    sw_parapet_h = 2.2
    sw_r_inner = 12.0
    sw_cx, sw_cy = 56.5 - sw_r_inner, south_y_west  # (44.5, -32.5)
    sw_ang_mid = -math.radians(24.0)
    sw_ang_end = -math.radians(48.0)

    def sw_arc_pt(ang, radial_offset):
        r = sw_r_inner + radial_offset
        return (sw_cx + math.cos(ang) * r, sw_cy + math.sin(ang) * r)

    # Muro inferior curvo em 2 segmentos + guarda-corpo frontal (janelinha apenas no seg_i==0; sem janela abaixo do vomitório em seg_i==1!)
    for seg_i, (a0, a1) in enumerate(((0.0, sw_ang_mid), (sw_ang_mid, sw_ang_end))):
        add_curved_lower_wall_with_window(
            f"SW_Curve_LowerWall_{seg_i}", sw_arc_pt, a0, a1, bowl_base_z,
            mats["wall_black"], mats["concrete"], mats["pitch_win_glass"],
            has_window=(seg_i == 0), parent=stadium_root, collection=col,
        )
        add_sloped_railing(f"SW_Curve_FrontRail_{seg_i}", (*sw_arc_pt(a0, -0.08), bowl_base_z), (*sw_arc_pt(a1, -0.08), bowl_base_z), mats["steel_dark"], height=1.44, parent=stadium_root, collection=col)

    # Grande vomitório aberto integrado ao 2º segmento da curva (ang in [-28°, -48°], degraus 0..10)
    # SEM paredes laterais projetadas para frente! Os 6 degraus superiores (11..16) passam por cima!
    sw_ang_stair0 = -math.radians(22.0)
    sw_ang_vom0 = -math.radians(28.0)
    sw_vom_i1 = 11
    sw_vom_floor_z = bowl_base_z  # 2.45m

    for i in range(sw_steps):
        r0, r1 = i * bowl_step_d, (i + 1) * bowl_step_d + 0.04
        z_top = bowl_base_z + (i + 1) * sw_step_h
        # Segmento 0 (0° -> -24°): curva completa em todos os 17 degraus
        add_quad_prism(f"SW_Curve_Seg0_Tier_{i:02d}", sw_arc_pt(0.0, r0), sw_arc_pt(sw_ang_mid, r0), sw_arc_pt(sw_ang_mid, r1), sw_arc_pt(0.0, r1), z_top - (sw_step_h + 0.55), z_top, mats["concrete"], parent=stadium_root, collection=col)
        if i < sw_vom_i1:
            # Segmento 1 (-24° -> -28°): faixa estreita junto à escada amarela; de -28° a -48° é o grande vão aberto!
            add_quad_prism(f"SW_Curve_Seg1L_Tier_{i:02d}", sw_arc_pt(sw_ang_mid, r0), sw_arc_pt(sw_ang_vom0, r0), sw_arc_pt(sw_ang_vom0, r1), sw_arc_pt(sw_ang_mid, r1), z_top - (sw_step_h + 0.55), z_top, mats["concrete"], parent=stadium_root, collection=col)
        else:
            # Os 6 degraus superiores (11..16) continuam a curva completa de -24° até -48° sobre o grande vomitório!
            add_quad_prism(f"SW_Curve_Seg1_Tier_{i:02d}", sw_arc_pt(sw_ang_mid, r0), sw_arc_pt(sw_ang_end, r0), sw_arc_pt(sw_ang_end, r1), sw_arc_pt(sw_ang_mid, r1), z_top - (sw_step_h + 0.55), z_top, mats["concrete"], parent=stadium_root, collection=col)
        # Escada amarela subindo ao longo da dobra da curva (-22° -> -28°, fiel às fotos reais!)
        add_quad_prism(f"SW_Curve_Stair_{i:02d}", sw_arc_pt(sw_ang_stair0, i * bowl_step_d), sw_arc_pt(sw_ang_vom0, i * bowl_step_d), sw_arc_pt(sw_ang_vom0, (i + 1) * bowl_step_d), sw_arc_pt(sw_ang_stair0, (i + 1) * bowl_step_d), z_top - 0.02, z_top + 0.03, mats["yellow_stair"], parent=stadium_root, collection=col)
        if i >= 1:
            zh_sw = bowl_base_z + (i + 0.5) * sw_step_h + 0.04
            add_quad_prism(f"SW_Curve_StairH_{i:02d}", sw_arc_pt(sw_ang_stair0, (i - 0.48) * bowl_step_d), sw_arc_pt(sw_ang_vom0, (i - 0.48) * bowl_step_d), sw_arc_pt(sw_ang_vom0, i * bowl_step_d + 0.04), sw_arc_pt(sw_ang_stair0, i * bowl_step_d + 0.04), bowl_base_z + i * sw_step_h, zh_sw, mats["yellow_stair"], parent=stadium_root, collection=col)

    # Piso plano do grande vomitório aberto + paredes em U no mesmo padrão dos outros vomitórios
    # (faces internas vermelhas, faces externas pretas e barra preta de proteção no topo, mantendo o túnel de fundo aberto!)
    vr1 = sw_vom_i1 * bowl_step_d
    lintel_z_top = bowl_base_z + sw_vom_i1 * sw_step_h
    sw_r_start = bowl_step_d  # deixa todo o 1º degrau (0..0.92m) aberto para passagem livre
    sw_vom_guard_h = sw_step_h + 0.95
    sw_z_step_start = bowl_base_z + sw_step_h
    sw_top_front0 = bowl_base_z + sw_vom_guard_h
    sw_top_front1 = sw_z_step_start + sw_vom_guard_h
    sw_top_back = lintel_z_top + sw_vom_guard_h
    add_quad_prism("SW_MainVom_Floor", sw_arc_pt(sw_ang_vom0, 0.0), sw_arc_pt(sw_ang_end, 0.0), sw_arc_pt(sw_ang_end, vr1 + 0.4), sw_arc_pt(sw_ang_vom0, vr1 + 0.4), sw_vom_floor_z - 0.35, sw_vom_floor_z, mats["concrete"], parent=stadium_root, collection=col)
    # Parede esquerda (borda -28°): interna vermelha + externa preta (i=1..10)
    add_sloped_quad_prism("SW_MainVom_WallIn_L", sw_arc_pt(sw_ang_vom0 - 0.011, sw_r_start), sw_arc_pt(sw_ang_vom0 - 0.001, sw_r_start), sw_arc_pt(sw_ang_vom0 - 0.001, vr1 + 0.12), sw_arc_pt(sw_ang_vom0 - 0.011, vr1 + 0.12), sw_vom_floor_z, sw_vom_floor_z, sw_top_front1, sw_top_back, mats["red_brasil"], parent=stadium_root, collection=col)
    add_sloped_quad_prism("SW_MainVom_WallOut_L", sw_arc_pt(sw_ang_vom0 - 0.001, sw_r_start), sw_arc_pt(sw_ang_vom0 + 0.010, sw_r_start), sw_arc_pt(sw_ang_vom0 + 0.010, vr1 + 0.12), sw_arc_pt(sw_ang_vom0 - 0.001, vr1 + 0.12), sw_z_step_start - 0.25, lintel_z_top - 0.25, sw_top_front1, sw_top_back, mats["black"], parent=stadium_root, collection=col)
    # Fechamento traseiro sobre a escadaria de acesso (interno vermelho sobre a verga; externo preto acima do 11º degrau)
    add_quad_prism("SW_MainVom_BackWallIn", sw_arc_pt(sw_ang_vom0 - 0.001, vr1 - 0.30), sw_arc_pt(sw_ang_end + 0.001, vr1 - 0.30), sw_arc_pt(sw_ang_end + 0.001, vr1 + 0.12), sw_arc_pt(sw_ang_vom0 - 0.001, vr1 + 0.12), lintel_z_top - 0.85, sw_top_back, mats["red_brasil"], parent=stadium_root, collection=col)
    add_quad_prism("SW_MainVom_BackWallOut", sw_arc_pt(sw_ang_vom0 + 0.010, vr1 + 0.12), sw_arc_pt(sw_ang_end - 0.010, vr1 + 0.12), sw_arc_pt(sw_ang_end - 0.010, vr1 + 0.35), sw_arc_pt(sw_ang_vom0 + 0.010, vr1 + 0.35), lintel_z_top - 0.25, sw_top_back, mats["black"], parent=stadium_root, collection=col)

    # BORDA DIREITA (-48°, voltada ao Pavilhão Social): vão triangular abaixo da viga inclinada 100% VAZADO,
    # apenas com a mureta inclinada superior (interna vermelha, externa preta) sobre a viga e guarda-corpo no piso inferior!
    add_sloped_quad_prism("SW_MainVom_WallIn_R", sw_arc_pt(sw_ang_end + 0.001, 0.0), sw_arc_pt(sw_ang_end + 0.011, 0.0), sw_arc_pt(sw_ang_end + 0.011, vr1 + 0.12), sw_arc_pt(sw_ang_end + 0.001, vr1 + 0.12), bowl_base_z - 0.25, lintel_z_top - 0.25, sw_top_front0, sw_top_back, mats["red_brasil"], parent=stadium_root, collection=col)
    add_sloped_quad_prism("SW_MainVom_WallOut_R", sw_arc_pt(sw_ang_end - 0.010, 0.0), sw_arc_pt(sw_ang_end + 0.001, 0.0), sw_arc_pt(sw_ang_end + 0.001, vr1 + 0.12), sw_arc_pt(sw_ang_end - 0.010, vr1 + 0.12), bowl_base_z - 0.25, lintel_z_top - 0.25, sw_top_front0, sw_top_back, mats["black"], parent=stadium_root, collection=col)
    add_sloped_railing("SW_MainVom_FloorEdgeRail", (*sw_arc_pt(sw_ang_end, 0.0), sw_vom_floor_z), (*sw_arc_pt(sw_ang_end, vr1), sw_vom_floor_z), mats["black"], height=1.05, post_spacing=1.6, parent=stadium_root, collection=col)
    add_sloped_railing("SW_MainVom_TopBarL", (*sw_arc_pt(sw_ang_vom0 - 0.001, sw_r_start), sw_top_front1), (*sw_arc_pt(sw_ang_vom0 - 0.001, vr1 + 0.12), sw_top_back), mats["black"], height=0.26, post_spacing=1.0, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)
    add_sloped_railing("SW_MainVom_TopBarR", (*sw_arc_pt(sw_ang_end + 0.001, 0.0), sw_top_front0), (*sw_arc_pt(sw_ang_end + 0.001, vr1 + 0.12), sw_top_back), mats["black"], height=0.26, post_spacing=1.0, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)
    add_sloped_railing("SW_MainVom_TopBarBack", (*sw_arc_pt(sw_ang_vom0 - 0.001, vr1 + 0.12), sw_top_back), (*sw_arc_pt(sw_ang_end + 0.001, vr1 + 0.12), sw_top_back), mats["black"], height=0.26, post_spacing=1.1, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)

    # Coluna/viga inclinada estrutural externa ligando o canto frontal até a viga vermelha superior (marcação azul!)
    col_p0 = sw_arc_pt(sw_ang_end, 0.0)
    col_p1 = sw_arc_pt(sw_ang_end, vr1)
    col_dx, col_dy = col_p1[0] - col_p0[0], col_p1[1] - col_p0[1]
    col_h_len = math.hypot(col_dx, col_dy)
    col_dz = lintel_z_top - bowl_base_z
    col_yaw = math.atan2(col_dy, col_dx)
    add_box(
        "SW_Curve_OuterSlopeColumn",
        ((col_p0[0] + col_p1[0]) * 0.5, (col_p0[1] + col_p1[1]) * 0.5, (bowl_base_z + lintel_z_top) * 0.5),
        (math.hypot(col_h_len, col_dz) + 0.35, 0.56, 0.56),
        mats["concrete"],
        rot_y=-math.atan2(col_dz, col_h_len),
        rot_z=col_yaw,
        parent=stadium_root,
        collection=col,
    )
    # Pilares verticais de concreto na borda externa (-48°, -24°, -12° e 0°): estrutura vazada exposta sem placas fechando a curva SW!
    add_box("SW_Curve_FrontCornerCol", (col_p0[0], col_p0[1], bowl_base_z * 0.5), (0.58, 0.58, bowl_base_z + 0.2), mats["concrete"], parent=stadium_root, collection=col)
    add_box("SW_Curve_MidSupportCol", (col_p1[0], col_p1[1], lintel_z_top * 0.5), (0.62, 0.62, lintel_z_top + 0.1), mats["concrete"], parent=stadium_root, collection=col)
    pc_back = sw_arc_pt(sw_ang_end, sw_depth + 0.35)
    add_box("SW_Curve_BackSupportCol", (pc_back[0], pc_back[1], (sw_top_z + sw_parapet_h) * 0.5), (0.62, 0.62, sw_top_z + sw_parapet_h), mats["concrete_weathered"], parent=stadium_root, collection=col)
    pc_0 = sw_arc_pt(0.0, sw_depth + 0.43)
    pc_mid = sw_arc_pt(sw_ang_mid, sw_depth + 0.43)
    pc_seg0_mid = ((pc_0[0] + pc_mid[0]) * 0.5, (pc_0[1] + pc_mid[1]) * 0.5)
    for cname, cpt in (("SW_Curve_BackCol_0", pc_0), ("SW_Curve_BackCol_Seg0Mid", pc_seg0_mid), ("SW_Curve_BackCol_Mid", pc_mid)):
        col_h = sw_top_z if cname == "SW_Curve_BackCol_0" else (sw_top_z + sw_parapet_h)
        add_box(cname, (cpt[0], cpt[1], col_h * 0.5), (0.62, 0.62, col_h), mats["concrete_weathered"], parent=stadium_root, collection=col)

    # Mureta superior acompanhando os 2 segmentos da curva SW (apenas no topo sw_top_z - 0.35 .. 12.33m, sem saia abaixo da laje!)
    for seg_i, (a0, a1) in enumerate(((0.0, sw_ang_mid), (sw_ang_mid, sw_ang_end))):
        add_quad_prism(f"SW_Curve_ParapetIn_{seg_i}", sw_arc_pt(a0, sw_depth), sw_arc_pt(a1, sw_depth), sw_arc_pt(a1, sw_depth + 0.30), sw_arc_pt(a0, sw_depth + 0.30), sw_top_z - 0.35, sw_top_z + sw_parapet_h, mats["black"], parent=stadium_root, collection=col)
        add_quad_prism(f"SW_Curve_ParapetOut_{seg_i}", sw_arc_pt(a0, sw_depth + 0.28), sw_arc_pt(a1, sw_depth + 0.28), sw_arc_pt(a1, sw_depth + 0.58), sw_arc_pt(a0, sw_depth + 0.58), sw_top_z - 0.35, sw_top_z + sw_parapet_h, mats["concrete_weathered"], parent=stadium_root, collection=col, uv_scale=0.35)
    add_sloped_railing("SW_Curve_EndRail", (*sw_arc_pt(sw_ang_end, vr1 + 0.12), lintel_z_top), (*sw_arc_pt(sw_ang_end, sw_depth), sw_top_z), mats["steel_dark"], height=1.12, parent=stadium_root, collection=col)

    # -----------------------------------------------------------------------
    # 3A-4. ESCADARIA PRINCIPAL DE ACESSO VINDO DO FUNDO DO GRANDE VOMITÓRIO SW!
    # (Desce direto pelo fundo aberto sob a viga vermelha, passando sob os degraus 11..16
    #  em túnel iluminado até o pátio da Entrada Principal "ESTÁDIO BENTO FREITAS"!)
    # -----------------------------------------------------------------------
    vom_mid_ang = (sw_ang_vom0 + sw_ang_end) * 0.5  # -38° (eixo central do grande vomitório)
    st_top_pt = sw_arc_pt(vom_mid_ang, vr1 + 0.25)  # começa direto no fundo do vomitório (r = 10.37m, z = 2.45m)
    st_bot_pt = sw_arc_pt(vom_mid_ang, sw_depth - 0.04)  # inicia exatamente abaixo da borda externa da estrutura (r_offset = 15.60m, sem invadir o pátio)
    st_dx, st_dy = st_bot_pt[0] - st_top_pt[0], st_bot_pt[1] - st_top_pt[1]
    st_len = math.hypot(st_dx, st_dy)
    st_yaw = math.atan2(st_dy, st_dx)
    st_ux, st_uy = st_dx / st_len, st_dy / st_len
    st_nx, st_ny = -st_uy, st_ux
    st_w = 5.4

    # 13 degraus largos de concreto descendo sob o túnel até imediatamente abaixo da borda da estrutura (z = 0.14m)
    n_main_steps = 13
    z_bot_land = 0.14
    for mi in range(n_main_steps):
        t0 = mi / float(n_main_steps)
        t1 = (mi + 1) / float(n_main_steps)
        tm = (t0 + t1) * 0.5
        mx = st_top_pt[0] + st_dx * tm
        my = st_top_pt[1] + st_dy * tm
        mz_top = sw_vom_floor_z * (1.0 - t1) + z_bot_land * t1
        add_box(
            f"SW_MainStair_Step_{mi:02d}",
            (mx, my, mz_top * 0.5),
            (st_len / n_main_steps + 0.08, st_w, max(0.22, mz_top)),
            mats["concrete"],
            rot_z=st_yaw,
            parent=stadium_root,
            collection=col,
        )

    # Corrimãos da escadaria sob os degraus superiores (r = vr1 .. sw_depth) sem paredes laterais obstruindo + luminárias no teto
    for side in (-1.0, 1.0):
        ox, oy = st_nx * side * (st_w * 0.52), st_ny * side * (st_w * 0.52)
        add_sloped_railing(
            f"SW_MainStair_Rail_{side:+.0f}",
            (st_top_pt[0] + ox * 0.92, st_top_pt[1] + oy * 0.92, sw_vom_floor_z),
            (st_bot_pt[0] + ox * 0.92, st_bot_pt[1] + oy * 0.92, z_bot_land),
            mats["steel_dark"],
            height=1.05,
            post_spacing=1.6,
            parent=stadium_root,
            collection=col,
        )
    # Luminárias embutidas rente à face inferior dos degraus superiores iluminando a subida da escadaria principal
    for ti_lamp in (12, 15):
        lr = (ti_lamp + 0.5) * bowl_step_d
        lz_bot = bowl_base_z + (ti_lamp + 1) * sw_step_h - (sw_step_h + 0.55)
        lp = sw_arc_pt(vom_mid_ang, lr)
        add_box(f"NoCollide_SW_MainTunnel_LampBox_{ti_lamp}", (lp[0], lp[1], lz_bot - 0.03), (0.38, 2.24, 0.06), mats["steel_dark"], rot_z=st_yaw, parent=stadium_root, collection=col)
        add_box(f"NoCollide_SW_MainTunnel_Lamp_{ti_lamp}", (lp[0], lp[1], lz_bot - 0.06), (0.30, 2.16, 0.04), mats["lamp"], rot_z=st_yaw, parent=stadium_root, collection=col)

    # Frase pintada ENTRE o 1º vomitório (+27.5) e o 4º vomitório (-26.5), deixando mureta preta livre nas pontas!
    south_text_cy = (south_vom_ys[0] + south_vom_ys[-1]) * 0.5  # +0.5 (exatamente entre o 1º e o 4º vomitório)
    add_3d_text(
        "Text_A_Maior_E_Mais_Fiel",
        "A MAIOR E MAIS FIEL",
        (56.5 + south_depth - 0.06, south_text_cy, south_top_z + south_parapet_h * 0.50),
        (math.pi / 2.0, 0.0, -math.pi / 2.0),
        2.4,
        mats["white"],
        extrude=0.03,
        space_character=1.32,
        space_word=1.70,
        offset=0.055,
        target_width=46.5,
        target_height=south_parapet_h * 0.84,
        parent=stadium_root,
        collection=col,
    )

    # Placar eletrônico clássico "TIMESPORT Informa / BRASIL x PEL" afastado atrás da Arquibancada Sul no pátio 694,
    # com estrutura inteira de sustentação em CONCRETO (base inferior 0..7.05m, casa de máquinas elevada 7.35..12.60m,
    # pilar central de concreto conectando ao placar e pilares laterais em concreto sem treliças/grades de ferro),
    # e gabinete superior preto (18.80..27.35m) 100% visível acima da Arquibancada Sul (15.41m)!
    sb_x = 56.5 + south_depth + 11.2
    sb_w = 20.6
    sb_d = 2.4
    sb_front_x = sb_x - sb_d * 0.5
    sb_back_x = sb_x + sb_d * 0.5
    sb_cab_mat = mats["black"]
    sb_frame_mat = mats["steel_dark"]

    # Cotas verticais exatas do conjunto (base em concreto -> casa de máquinas elevada -> pilares curtos -> placar)
    base_top_z = 9.50
    house_bot_z = 9.80
    house_h = 14.40
    roof_top_z = 14.75
    soffit_bot_z = 16.70
    screen_z0 = 17.30
    screen_z1 = 23.00
    banner_z1 = 24.90
    cornice_z1 = 25.25

    # 1. BASE INFERIOR EM CONCRETO VAZADA (Ponto 4: z = 0.00 .. 7.05m, vãos abertos entre pilares e vigas de concreto)
    mh_y0 = south_cy - 3.60
    mh_y1 = south_cy + 7.10
    mh_cy = (mh_y0 + mh_y1) * 0.5
    mh_w = mh_y1 - mh_y0
    mh_x = sb_x - 0.25
    mh_d = 3.40
    base_cx = sb_x + 0.25
    base_d = 2.40
    for btag, by_c, bw_b in (("L", south_cy + 5.75, 2.70), ("R", south_cy - 2.25, 2.70)):
        add_box(f"South_Scoreboard_BaseFooting_{btag}", (base_cx, by_c, 0.14), (base_d + 0.36, bw_b + 0.28, 0.28), mats["concrete_weathered"], parent=stadium_root, collection=col)
        add_box(f"South_Scoreboard_BasePier_{btag}", (base_cx, by_c, 0.28 + (base_top_z - 0.28) * 0.5), (base_d, bw_b, base_top_z - 0.28), mats["concrete"], parent=stadium_root, collection=col)
    add_box("South_Scoreboard_BaseTopBeam", (base_cx, mh_cy, base_top_z - 0.35), (base_d + 0.16, mh_w + 0.12, 0.70), mats["concrete_weathered"], parent=stadium_root, collection=col)
    for ci_c, cy_cb in enumerate((south_cy + 6.65, south_cy + 3.45, south_cy - 0.05, south_cy - 3.15)):
        add_box(f"South_Scoreboard_BaseCorbel_{ci_c}", (mh_x - 0.90, cy_cb, base_top_z - 0.32), (1.70, 0.44, 0.64), mats["concrete_weathered"], parent=stadium_root, collection=col)

    # 2. CASA DE MÁQUINAS ELEVADA EM CONCRETO (z = 7.35 .. 12.60m, interior oco caminhável + janelas panorâmicas + porta + escada de acesso!)
    add_box("South_Scoreboard_HouseFloorSlab", (mh_x, mh_cy, (base_top_z + house_bot_z) * 0.5), (mh_d + 0.34, mh_w + 0.34, house_bot_z - base_top_z), mats["concrete_weathered"], parent=stadium_root, collection=col)
    mh_wt = 0.24
    mh_room_h = house_h - house_bot_z
    mh_room_zc = (house_bot_z + house_h) * 0.5
    mh_in_y0, mh_in_y1 = mh_y0 + mh_wt, mh_y1 - mh_wt
    add_box("South_Scoreboard_HouseWallL", (mh_x, mh_y0 + mh_wt * 0.5, mh_room_zc), (mh_d, mh_wt, mh_room_h), mats["concrete"], parent=stadium_root, collection=col)
    add_box("South_Scoreboard_HouseWallR", (mh_x, mh_y1 - mh_wt * 0.5, mh_room_zc), (mh_d, mh_wt, mh_room_h), mats["concrete"], parent=stadium_root, collection=col)

    # Parede frontal (voltada para o estádio) recortada ao redor das 2 grandes janelas panorâmicas
    win_z0, win_z1 = house_bot_z + 1.55, house_bot_z + 3.55
    win_zc = (win_z0 + win_z1) * 0.5
    win_h = win_z1 - win_z0
    win_x = mh_x - mh_d * 0.5
    mh_front_x = win_x + mh_wt * 0.5
    add_box("South_Scoreboard_HouseFrontSill", (mh_front_x, mh_cy, (house_bot_z + win_z0) * 0.5), (mh_wt, mh_w - mh_wt * 2.0, win_z0 - house_bot_z), mats["concrete"], parent=stadium_root, collection=col)
    add_box("South_Scoreboard_HouseFrontHead", (mh_front_x, mh_cy, (win_z1 + house_h) * 0.5), (mh_wt, mh_w - mh_wt * 2.0, house_h - win_z1), mats["concrete"], parent=stadium_root, collection=col)
    win0_y, win1_y, win_w = south_cy + 4.25, south_cy - 0.65, 4.25
    for ptag, py0_f, py1_f in (
        ("R", mh_in_y0, win1_y - win_w * 0.5),
        ("Mid", win1_y + win_w * 0.5, win0_y - win_w * 0.5),
        ("L", win0_y + win_w * 0.5, mh_in_y1),
    ):
        if py1_f - py0_f > 0.05:
            add_box(f"South_Scoreboard_HouseFrontPier_{ptag}", (mh_front_x, (py0_f + py1_f) * 0.5, win_zc), (mh_wt, py1_f - py0_f, win_h), mats["concrete"], parent=stadium_root, collection=col)

    # Parede traseira com portal de entrada aberto alinhado ao patamar da escada de acesso
    mh_back_x = mh_x + mh_d * 0.5 - mh_wt * 0.5
    door_cy_h, door_hw_h, door_z1_h = south_cy + 2.95, 0.72, house_bot_z + 2.40
    door_y0_h, door_y1_h = door_cy_h - door_hw_h, door_cy_h + door_hw_h
    add_box("South_Scoreboard_HouseBackWall_R", (mh_back_x, (mh_in_y0 + door_y0_h) * 0.5, mh_room_zc), (mh_wt, door_y0_h - mh_in_y0, mh_room_h), mats["concrete"], parent=stadium_root, collection=col)
    add_box("South_Scoreboard_HouseBackWall_L", (mh_back_x, (door_y1_h + mh_in_y1) * 0.5, mh_room_zc), (mh_wt, mh_in_y1 - door_y1_h, mh_room_h), mats["concrete"], parent=stadium_root, collection=col)
    add_box("South_Scoreboard_HouseBackWall_Head", (mh_back_x, door_cy_h, (door_z1_h + house_h) * 0.5), (mh_wt, door_hw_h * 2.0, house_h - door_z1_h), mats["concrete"], parent=stadium_root, collection=col)
    add_box("South_Scoreboard_DoorFrame_R", (mh_back_x + 0.04, door_y0_h + 0.04, (house_bot_z + door_z1_h) * 0.5), (mh_wt + 0.08, 0.08, door_z1_h - house_bot_z), sb_frame_mat, parent=stadium_root, collection=col)
    add_box("South_Scoreboard_DoorFrame_L", (mh_back_x + 0.04, door_y1_h - 0.04, (house_bot_z + door_z1_h) * 0.5), (mh_wt + 0.08, 0.08, door_z1_h - house_bot_z), sb_frame_mat, parent=stadium_root, collection=col)
    add_box("South_Scoreboard_DoorFrame_T", (mh_back_x + 0.04, door_cy_h, door_z1_h - 0.04), (mh_wt + 0.08, door_hw_h * 2.0, 0.08), sb_frame_mat, parent=stadium_root, collection=col)

    # Console elétrico e luminárias internas da casa de máquinas
    add_box("South_Scoreboard_ControlConsole", (mh_back_x - 0.42, south_cy - 0.65, house_bot_z + 0.78), (0.56, 2.20, 1.56), sb_frame_mat, parent=stadium_root, collection=col)
    for l_i_h, ly_h in enumerate((south_cy - 0.50, south_cy + 4.00)):
        add_box(f"NoCollide_South_Scoreboard_HouseLamp_{l_i_h}", (mh_x, ly_h, house_h - 0.04), (0.28, 1.35, 0.06), mats["lamp"], parent=stadium_root, collection=col)

    # Laje de cobertura + marquise frontal
    add_box("South_Scoreboard_HouseRoof", (mh_x, mh_cy, (house_h + roof_top_z) * 0.5), (mh_d + 0.36, mh_w + 0.36, roof_top_z - house_h), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("South_Scoreboard_HouseCanopy", (win_x - 0.40, mh_cy, house_bot_z + 4.00), (0.90, mh_w + 0.30, 0.24), mats["concrete_weathered"], parent=stadium_root, collection=col)

    # Duas grandes janelas horizontais panorâmicas na fachada elevada (direita com postigo metálico; visão ampla do estádio lá de dentro!)
    for wi, (wy_c, has_shutter) in enumerate(((win0_y, False), (win1_y, True))):
        add_box(f"South_Scoreboard_WinFrameT_{wi}", (win_x - 0.05, wy_c, win_z1 + 0.04), (0.14, win_w + 0.16, 0.08), sb_frame_mat, parent=stadium_root, collection=col)
        add_box(f"South_Scoreboard_WinFrameB_{wi}", (win_x - 0.05, wy_c, win_z0 - 0.04), (0.18, win_w + 0.18, 0.09), mats["concrete_weathered"], parent=stadium_root, collection=col)
        for sx_w in (-win_w * 0.5, 0.0, win_w * 0.5):
            add_box(f"South_Scoreboard_WinMul_{wi}_{sx_w:+.2f}", (win_x - 0.05, wy_c + sx_w, win_zc), (0.12, 0.08, win_h), sb_frame_mat, parent=stadium_root, collection=col)
        add_box(f"South_Scoreboard_WinGlass_{wi}", (win_x + 0.04, wy_c, win_zc), (0.04, win_w - 0.08, win_h - 0.06), mats["pitch_win_glass"], parent=stadium_root, collection=col)
        for ri in (1, 2, 3):
            rz = win_z0 + (ri / 4.0) * win_h
            add_box(f"South_Scoreboard_WinBar_{wi}_{ri}", (win_x - 0.06, wy_c, rz), (0.07, win_w - 0.06, 0.045), sb_frame_mat, parent=stadium_root, collection=col)
        if has_shutter:
            sh_cy = wy_c + win_w * 0.24
            sh_w = win_w * 0.44
            add_box("South_Scoreboard_WinShutter", (win_x - 0.075, sh_cy, win_zc), (0.08, sh_w, win_h - 0.16), mats["concrete_weathered"], parent=stadium_root, collection=col)
            for l_i in range(5):
                lz_s = win_z0 + 0.25 + l_i * 0.38
                add_box(f"South_Scoreboard_WinShutterSlat_{l_i}", (win_x - 0.11, sh_cy, lz_s), (0.04, sh_w - 0.14, 0.05), sb_frame_mat, parent=stadium_root, collection=col)

    # Patamar traseiro de concreto na porta da casa de máquinas + escada vertical marinheiro fixada no pilar lateral esquerdo
    rl_x0, rl_x1 = base_cx + base_d * 0.5, base_cx + base_d * 0.5 + 1.46
    rl_y0, rl_y1 = south_cy + 1.95, south_cy + 4.25
    rl_cx, rl_cy = (rl_x0 + rl_x1) * 0.5, (rl_y0 + rl_y1) * 0.5
    add_box("South_Scoreboard_RearLanding", (rl_cx, rl_cy, (base_top_z + house_bot_z) * 0.5), (rl_x1 - rl_x0, rl_y1 - rl_y0, house_bot_z - base_top_z), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_sloped_railing("South_Scoreboard_RearLandRail_B", (rl_x1 - 0.06, rl_y0 + 0.06, house_bot_z), (rl_x1 - 0.06, rl_y1 - 0.06, house_bot_z), sb_frame_mat, height=1.05, post_spacing=1.2, parent=stadium_root, collection=col)
    add_sloped_railing("South_Scoreboard_RearLandRail_R", (rl_x0 + 0.06, rl_y0 + 0.06, house_bot_z), (rl_x1 - 0.06, rl_y0 + 0.06, house_bot_z), sb_frame_mat, height=1.05, post_spacing=1.2, parent=stadium_root, collection=col)
    lad_x_sb = rl_x0 + 0.08
    lad_y_sb = south_cy + 4.75
    for ly_off, ltag in ((-0.22, "L"), (0.22, "R")):
        add_box(f"NoCollide_South_Scoreboard_LadRail_{ltag}", (lad_x_sb, lad_y_sb + ly_off, (0.25 + house_bot_z + 0.45) * 0.5), (0.045, 0.045, house_bot_z + 0.20), sb_frame_mat, parent=stadium_root, collection=col)
    for lrz in np.arange(0.38, house_bot_z + 0.25, 0.32):
        add_box(f"NoCollide_South_Scoreboard_LadRung_{lrz:.2f}", (lad_x_sb, lad_y_sb, float(lrz)), (0.032, 0.44, 0.032), sb_frame_mat, parent=stadium_root, collection=col)

    # 3. PILARES E ESTRUTURA DE CONCRETO CONECTANDO A CASA DE MÁQUINAS AO PLACAR (Pontos 1, 2 e 3, SEM estrutura de ferro!)
    # Ponto 1: bloco/torre central maciça de concreto conectando diretamente o teto da central de máquinas ao placar
    add_box(
        "South_Scoreboard_CenterShaft",
        (sb_x, south_cy, (house_h + soffit_bot_z) * 0.5),
        (2.15, 3.60, soffit_bot_z - house_h + 0.16),
        mats["concrete"],
        parent=stadium_root,
        collection=col,
    )
    # Ponto 2: pilar maciço de concreto na extremidade esquerda (chão até a base do placar, sobre sapata de concreto)
    add_box("South_Scoreboard_Footing_L", (sb_x, south_cy - 7.10, 0.16), (2.55, 1.30, 0.32), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box(
        "South_Scoreboard_Pillar_L",
        (sb_x, south_cy - 7.10, (0.30 + soffit_bot_z + 0.10) * 0.5),
        (2.15, 0.90, soffit_bot_z - 0.20),
        mats["concrete"],
        parent=stadium_root,
        collection=col,
    )
    # Ponto 3: pilar maciço de concreto na lateral direita conectando a central de máquinas ao placar
    add_box(
        "South_Scoreboard_Pillar_R",
        (sb_x, south_cy + 6.65, (house_h + soffit_bot_z + 0.10) * 0.5),
        (2.15, 0.90, soffit_bot_z - house_h + 0.20),
        mats["concrete"],
        parent=stadium_root,
        collection=col,
    )

    # 4. GABINETE SUPERIOR DO PLACAR "TIMESPORT Informa" (20.6m x 8.55m): CAIXA E SOFITE PRETOS + PAINEL DE LED + BANNER SUPERIOR!
    # Chanfro inferior preto ligando as colunas ao gabinete (19.9m x 2.24m em X/Y)
    add_box("South_Scoreboard_UnderBelly", (sb_x, south_cy, (soffit_bot_z + screen_z0) * 0.5), (sb_d - 0.16, sb_w - 0.70, screen_z0 - soffit_bot_z + 0.04), sb_cab_mat, parent=stadium_root, collection=col)
    cab_h = cornice_z1 - screen_z0
    cab_cz = (screen_z0 + cornice_z1) * 0.5
    add_box("South_Scoreboard_Body", (sb_x, south_cy, cab_cz), (sb_d, sb_w, cab_h), sb_cab_mat, parent=stadium_root, collection=col)
    add_box("South_Scoreboard_TopCornice", (sb_x - 0.04, south_cy, cornice_z1 - 0.16), (sb_d + 0.24, sb_w + 0.28, 0.32), sb_cab_mat, parent=stadium_root, collection=col)
    add_box("South_Scoreboard_MidDivider", (sb_front_x - 0.05, south_cy, screen_z1), (0.14, sb_w + 0.10, 0.16), sb_cab_mat, parent=stadium_root, collection=col)
    add_box("South_Scoreboard_BotBezel", (sb_front_x - 0.05, south_cy, screen_z0 + 0.18), (0.14, sb_w + 0.10, 0.36), sb_cab_mat, parent=stadium_root, collection=col)
    for side in (-1.0, 1.0):
        add_box(f"South_Scoreboard_SideBezel_{side:+.0f}", (sb_front_x - 0.05, south_cy + side * (sb_w * 0.5 - 0.18), cab_cz), (0.14, 0.36, cab_h), sb_cab_mat, parent=stadium_root, collection=col)

    # Placa luminosa principal "BRASIL x PEL / 1º TEMPO / 1 0 / A MAIOR E MAIS FIEL"
    scr_p = add_plaque_box(
        "South_Scoreboard_MatrixScreen",
        (sb_front_x - 0.02, south_cy, (screen_z0 + 0.34 + screen_z1 - 0.08) * 0.5),
        sb_w - 0.72,
        0.08,
        (screen_z1 - 0.08) - (screen_z0 + 0.34),
        mats["scoreboard_matrix"],
        parent=stadium_root,
        collection=col,
    )
    scr_p.rotation_euler = Euler((0.0, 0.0, -math.pi / 2.0), "XYZ")

    # Placa superior em concreto claro "TIMESPORT   Informa"
    ban_p = add_plaque_box(
        "South_Scoreboard_TimesportBanner",
        (sb_front_x - 0.02, south_cy, (screen_z1 + 0.08 + banner_z1 - 0.02) * 0.5),
        sb_w - 0.72,
        0.08,
        (banner_z1 - 0.02) - (screen_z1 + 0.08),
        mats["scoreboard_banner"],
        parent=stadium_root,
        collection=col,
    )
    ban_p.rotation_euler = Euler((0.0, 0.0, -math.pi / 2.0), "XYZ")

    # Face traseira do gabinete do placar 100% preta (sem painel cinza ou venezianas claras)
    add_box("South_Scoreboard_BackPanel", (sb_back_x + 0.02, south_cy, (screen_z0 + banner_z1) * 0.5), (0.06, sb_w - 0.10, banner_z1 - screen_z0 - 0.10), mats["black"], parent=stadium_root, collection=col)

    # -----------------------------------------------------------------------
    # 3B. SW MAIN ENTRANCE WALL "ESTÁDIO BENTO FREITAS" — AUTHENTIC STREET VIEW FACADE!
    # Spans cleanly from South end of Pavilhão Social (x_stad = +51.70) to Bar Estrela Dalva (+79.10)
    # -----------------------------------------------------------------------
    ent_y = -55.4
    ent_cx = 65.40
    ent_w = 27.40
    # Wide red-and-grey checkerboard forecourt plaza (spanning Pavilhão + Entrance flush to +79.10!)
    add_box("West_CheckerPlaza_Colonnade", (51.40, -57.675, 0.07), (55.40, 4.95, 0.16), mats["checker_paver"], parent=stadium_root, collection=col, uv_scale=0.35)
    # Pátio interno contínuo em concreto ligando os 3 portões da entrada principal até toda a área sob a Curva SW e Arquibancada Sul!
    sw_patio_pts = [
        (51.70, -55.40),
        (79.10, -55.40),
        (79.10, -35.50),
        (77.85, -32.45),
        (56.55, -32.45),
        sw_arc_pt(-math.radians(12.0), 0.12),
        sw_arc_pt(-math.radians(24.0), 0.12),
        sw_arc_pt(-math.radians(36.0), 0.12),
        sw_arc_pt(-math.radians(48.0), 0.12),
        (51.70, -41.42),
    ]
    add_polygon_prism("SW_InnerEntrancePatio", sw_patio_pts, -0.02, 0.145, mats["concrete"], parent=stadium_root, collection=col)
    # Normal concrete-slab wide sidewalk north of Pavilhão Social up to Studio Xavante (flush with curb y_stad=-59.35!)
    add_box("West_NorthWideSidewalk", (-24.05, -57.275, 0.07), (95.5, 4.15, 0.16), mats["sidewalk"], parent=stadium_root, collection=col)

    # Tall weathered coral-red masonry fascia + dark horizontal mid-beam + 2 dark end piers (exact Street View layout!)
    add_box("Entrance_LeftEndPier", (52.05, ent_y - 0.10, 2.60), (0.70, 0.68, 5.20), mats["apt_dark"], parent=stadium_root, collection=col, bevel=0.025)
    add_box("Entrance_RightEndPier", (78.725, ent_y - 0.10, 2.60), (0.75, 0.68, 5.20), mats["apt_dark"], parent=stadium_root, collection=col, bevel=0.025)
    # Lower coral-red masonry piers: divider (59.30..60.05) + narrowed GEB crest wall section (66.95..71.25 = 4.30m!)
    add_box("Entrance_DividerPier", (59.675, ent_y, 1.54), (0.75, 0.55, 3.08), mats["entrance_red"], parent=stadium_root, collection=col)
    add_box("Entrance_DividerTrim", (59.675, ent_y - 0.28, 1.50), (0.24, 0.10, 3.00), mats["apt_dark"], parent=stadium_root, collection=col)
    add_box("Entrance_CrestWall", (69.10, ent_y, 1.54), (4.30, 0.55, 3.08), mats["entrance_red"], parent=stadium_root, collection=col)
    add_box("Entrance_CrestTrimL", (67.05, ent_y - 0.28, 1.50), (0.20, 0.10, 3.00), mats["apt_dark"], parent=stadium_root, collection=col)
    add_box("Entrance_CrestTrimR", (71.15, ent_y - 0.28, 1.50), (0.20, 0.10, 3.00), mats["apt_dark"], parent=stadium_root, collection=col)
    # Official GEB crest on solid black 3D plaque strictly centered horizontally and vertically in Entrance_CrestWall (69.10, z=1.56)
    add_plaque_box("Entrance_ClubPlaque_Crest", (69.10, ent_y - 0.295, 1.56), 1.16, 0.05, 1.30, mats["geb_crest"], parent=stadium_root, collection=col)
    for badge_x in (66.40, 71.85):
        add_box(f"Entrance_GateBadge_{badge_x:.1f}", (badge_x, ent_y - 0.34, 3.06), (0.42, 0.08, 0.26), mats["building_cream"], parent=stadium_root, collection=col)

    # Dark horizontal lintel beam + tall unbroken coral-red upper signboard frieze + slim dark top cornice
    clear_frieze_w = 25.95  # 52.40 .. 78.35
    add_box("Entrance_MidBeam", (65.375, ent_y - 0.08, 3.10), (clear_frieze_w, 0.64, 0.28), mats["apt_dark"], parent=stadium_root, collection=col)
    add_box("Entrance_Red_Frieze", (65.375, ent_y - 0.02, 4.18), (clear_frieze_w, 0.58, 1.90), mats["entrance_red"], parent=stadium_root, collection=col)
    add_box("Entrance_TopCap", (ent_cx, ent_y - 0.06, 5.19), (ent_w + 0.25, 0.68, 0.14), mats["black"], parent=stadium_root, collection=col, bevel=0.025)
    # Hollow steel jambs + top frame trim around the 3 main entrance gate bays (leaves built interactively in Three.js!)
    for bx_c, bw_g in ((55.85, 6.90), (63.50, 6.90), (74.80, 7.10)):
        add_box(f"Entrance_GateFrameL_{bx_c:.2f}", (bx_c - bw_g * 0.5 + 0.04, ent_y - 0.16, 1.48), (0.08, 0.34, 2.96), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"Entrance_GateFrameR_{bx_c:.2f}", (bx_c + bw_g * 0.5 - 0.04, ent_y - 0.16, 1.48), (0.08, 0.34, 2.96), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"Entrance_GateFrameT_{bx_c:.2f}", (bx_c, ent_y - 0.16, 2.94), (bw_g, 0.34, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
    add_3d_text(
        "Text_Estadio_Bento_Freitas",
        "ESTÁDIO BENTO FREITAS",
        (65.375, ent_y - 0.34, 4.18),
        (math.pi / 2.0, 0.0, 0.0),
        1.45,
        mats["white"],
        extrude=0.042,
        space_character=1.06,
        space_word=1.18,
        target_width=22.8,
        target_height=1.34,
        font_path=r"C:\Windows\Fonts\NotoSans-CondensedBold.ttf",
        outline_mat=mats["black"],
        outline_offset=0.036,
        parent=stadium_root,
        collection=col,
    )

    # 4. ARQUIBANCADA NORTE (4 VOMITÓRIOS PROPORCIONAIS + 4 ESCADAS DE ACESSO AO CAMPO NO PADRÃO DA SUL!)
    # + CURVA NOROESTE COM VOMITÓRIO GRANDE E PÓRTICO DE CONCRETO (FIEL ÀS FOTOS REAIS!)
    north_y_west, north_y_east = -31.5, 39.0 - corner_r_ne  # -31.5 .. +28.5 -> length = 60.0m, cy = -1.5
    north_len, north_cy = north_y_east - north_y_west, (north_y_west + north_y_east) * 0.5
    # 4 vomitórios distribuídos proporcionalmente (os 2 centrais em y = -9.0 e +8.5, bem livres da goleira ±3.66m!)
    # Lembrando que com rot_z = +pi/2, y_stad = north_cy + lx -> lx = y_stad - north_cy:
    north_vom_ys = [-24.5, -9.0, 8.5, 23.5]
    north_vom_lxs = [wy - north_cy for wy in north_vom_ys]
    north_win_ys = [-28.6, -17.8, -15.6, -5.6, -2.6, 2.6, 5.6, 15.0, 17.0, 26.6]
    north_win_lxs = [wy - north_cy for wy in north_win_ys]
    build_stepped_stand(
        name="Arquibancada_Norte", length=north_len, num_steps=bowl_steps, step_depth=bowl_step_d, step_height=bowl_step_h, base_z=bowl_base_z,
        mat_concrete=mats["concrete"], mat_wall=mats["wall_black"], mat_rail=mats["steel_dark"], mat_parapet=mats["black"],
        origin=(-56.5, north_cy, 0.0), rot_z=math.pi / 2.0, vomitory_positions=north_vom_lxs,
        mat_yellow=mats["yellow_stair"], mat_red=mats["red_brasil"], mat_dark=mats["black"], mat_back_ext=mats["concrete_weathered"],
        paint_red_tiers=False, open_back_frame=True, parapet_height=east_north_parapet_h, side_wall_left=False, side_wall_right=False,
        lower_door_positions=north_vom_lxs, lower_door_w=1.48, lower_door_h=2.08,
        lower_win_positions=north_win_lxs, lower_win_w=1.05, lower_win_z0=1.60, lower_win_z1=2.10,
        mat_win_glass=mats["pitch_win_glass"],
        parapet_grille_max_lx=0.0,
        parent_root=stadium_root, collection=col,
    )
    # 4 ESCADAS VERMELHAS DE ACESSO AO CAMPO + 4 PORTAS INTERATIVAS SOB OS VOMITÓRIOS (MESMO PADRÃO DA SUL!)
    # Em pares simétricos afastados da goleira (idêntico à foto real da Arquibancada Norte!):
    north_emerg_spec = [
        ("NW2", -24.5, +1.0),  # extremo oeste -> desce para leste (-24.5 -> -20.2)
        ("NW1",  -9.0, -1.0),  # centro-oeste -> desce para oeste (-9.0 -> -13.3, longe da trave!)
        ("NE2",   8.5, +1.0),  # centro-leste -> desce para leste (+8.5 -> +12.8, longe da trave!)
        ("NE1",  23.5, -1.0),  # extremo leste -> desce para oeste (+23.5 -> +19.2)
    ]
    for etag, ey, dir_y in north_emerg_spec:
        build_iron_emergency_stair(f"North_Emerg_{etag}", ey, dir_y, -56.5, +1.0, bowl_base_z, mats, stadium_root, col)
        # Batente metálico real no vão de 1.48x2.08m dando acesso livre direto à parte abaixo da Arquibancada Norte!
        add_box(f"North_DoorFrameL_{etag}", (-56.25, ey - 0.72, 1.04), (0.56, 0.08, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"North_DoorFrameR_{etag}", (-56.25, ey + 0.72, 1.04), (0.56, 0.08, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"North_DoorFrameT_{etag}", (-56.25, ey, 2.06), (0.56, 1.52, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"North_UnderLamp_{etag}", (-58.7, ey, 2.41), (0.24, 1.10, 0.06), mats["lamp"], parent=stadium_root, collection=col)
        add_box(f"NoCollide_North_CeilingLamp_{etag}", (-64.0, ey, 2.41), (0.28, 1.30, 0.06), mats["lamp"], parent=stadium_root, collection=col)

    # Conjuntos de 4 banheiros químicos (2 Fem + 2 Masc) nos cantos NW e NE da Arquibancada Norte (lado interno sob as arquibancadas, longe do parapeito)
    north_wc_sets = [
        ("NorthNW_WC", ((-20.40, -18.98), (-17.22, -15.80))),
        ("NorthNE_WC", ((16.68, 18.00), (19.46, 20.78))),
    ]
    for prefix_wc, (fem_ys, masc_ys) in north_wc_sets:
        for g_tag, ys_list, body_m, sign_m in (
            ("Fem", fem_ys, mats["toilet_red"], mats["toilet_sign_f"]),
            ("Masc", masc_ys, mats["toilet_black"], mats["toilet_sign_m"]),
        ):
            for ui, ys_wc in enumerate(ys_list):
                add_chemical_toilet_unit(
                    f"{prefix_wc}_{g_tag}_{ui}",
                    local_to_world(ys_wc, 63.72),
                    2.66,
                    (SIN_AZ, COS_AZ),
                    body_m,
                    sign_m,
                    mats,
                    col,
                )

    # Guarda-corpo de concreto na borda oeste da laje superior (UnderCeiling z=2.66m) idêntico ao BackGuard interno
    nw_guard_y = north_y_west  # -31.50
    for idx_u, (ux0, ux1, uz_top) in enumerate(((-58.34, -59.26, 2.92), (-59.26, -60.18, 3.40), (-60.18, -61.10, 3.88), (-61.10, -71.50, 4.01))):
        add_box(f"North_WestEnd_BackGuard_{idx_u}", ((ux0 + ux1) * 0.5, nw_guard_y, (2.44 + uz_top) * 0.5), (abs(ux1 - ux0) + 0.04, 0.28, uz_top - 2.44), mats["concrete_weathered"], parent=stadium_root, collection=col)

    nw_r_inner, nw_ox, nw_oy = 12.0, -56.5 + 12.0, north_y_west
    nw_ang0 = math.pi
    nw_ang_mid = math.pi + math.radians(24.0)
    nw_ang1 = math.pi + math.radians(50.0)
    nw_ang_stair0 = math.pi + math.radians(20.0)
    nw_ang_vom0 = math.pi + math.radians(27.0)
    nw_vom_i1 = 11
    nw_vom_floor_z = bowl_base_z  # 2.45m

    def nw_arc_pt(t, radial_offset):
        ang = nw_ang0 + (nw_ang1 - nw_ang0) * t
        r = nw_r_inner + radial_offset
        return (nw_ox + math.cos(ang) * r, nw_oy + math.sin(ang) * r)

    def nw_ang_pt(ang, radial_offset):
        r = nw_r_inner + radial_offset
        return (nw_ox + math.cos(ang) * r, nw_oy + math.sin(ang) * r)

    nw_depth, nw_top_z = bowl_steps * bowl_step_d, bowl_base_z + bowl_steps * bowl_step_h
    nw_parapet_h = 2.2

    # Muro inferior preto curvo + guarda-corpo frontal:
    # - Segmento 0 (180° -> 204°): muro fechado com janelinha real vazada + guarda-corpo frontal
    # - Trecho estreito 204° -> 207° sob a escada amarela: mureta fechada + guarda-corpo frontal
    # - Vão 207° -> 230°: 100% ABERTO AO NÍVEL DO CHÃO para entrada de veículos / ambulância direto ao campo!
    add_curved_lower_wall_with_window(
        "NW_Curve_LowerWall_0", nw_ang_pt, nw_ang0, nw_ang_mid, bowl_base_z,
        mats["wall_black"], mats["concrete"], mats["pitch_win_glass"],
        has_window=True, parent=stadium_root, collection=col,
    )
    nw_cheek_a0 = nw_ang_vom0 - 0.012
    add_sloped_railing("NW_Curve_FrontRail_0", (*nw_ang_pt(nw_ang0, -0.08), bowl_base_z), (*nw_ang_pt(nw_ang_mid, -0.08), bowl_base_z), mats["steel_dark"], height=1.44, parent=stadium_root, collection=col)
    add_quad_prism("NW_Curve_LowerWall_1L", nw_ang_pt(nw_ang_mid, -0.5), nw_ang_pt(nw_cheek_a0, -0.5), nw_ang_pt(nw_cheek_a0, 0.05), nw_ang_pt(nw_ang_mid, 0.05), 0.0, bowl_base_z, mats["wall_black"], parent=stadium_root, collection=col)
    add_sloped_railing("NW_Curve_FrontRail_1L", (*nw_ang_pt(nw_ang_mid, -0.08), bowl_base_z), (*nw_ang_pt(nw_ang_vom0 - 0.001, -0.08), bowl_base_z), mats["steel_dark"], height=1.44, post_spacing=1.0, parent=stadium_root, collection=col)

    # Degraus da Curva NW + Vão de Entrada de Ambulância/Veículos (207°..230°) ao nível do chão sob os 6 degraus superiores!
    for i in range(bowl_steps):
        r0, r1 = i * bowl_step_d, (i + 1) * bowl_step_d + 0.04
        z_top = bowl_base_z + (i + 1) * bowl_step_h
        # Segmento 0 (180° -> 204°): curva completa em todos os 17 degraus
        add_quad_prism(f"NW_Curve_Seg0_Tier_{i:02d}", nw_ang_pt(nw_ang0, r0), nw_ang_pt(nw_ang_mid, r0), nw_ang_pt(nw_ang_mid, r1), nw_ang_pt(nw_ang0, r1), z_top - (bowl_step_h + 0.55), z_top, mats["concrete"], parent=stadium_root, collection=col)
        if i < nw_vom_i1:
            # Segmento 1 (204° -> 207°): faixa da escada na dobra; de 207° a 230° é o vão aberto da ambulância!
            add_quad_prism(f"NW_Curve_Seg1L_Tier_{i:02d}", nw_ang_pt(nw_ang_mid, r0), nw_ang_pt(nw_cheek_a0, r0), nw_ang_pt(nw_cheek_a0, r1), nw_ang_pt(nw_ang_mid, r1), z_top - (bowl_step_h + 0.55), z_top, mats["concrete"], parent=stadium_root, collection=col)
        else:
            # 6 degraus superiores (11..16) continuam a curva completa de 204° até 230° sobre o vão de veículos!
            add_quad_prism(f"NW_Curve_Seg1_Tier_{i:02d}", nw_ang_pt(nw_ang_mid, r0), nw_ang_pt(nw_ang1, r0), nw_ang_pt(nw_ang1, r1), nw_ang_pt(nw_ang_mid, r1), z_top - (bowl_step_h + 0.55), z_top, mats["concrete"], parent=stadium_root, collection=col)
        # Escada amarela subindo na dobra da curva NW (para antes da mureta lateral nos degraus 0..10)
        stair_a1 = nw_cheek_a0 if i < nw_vom_i1 else nw_ang_vom0
        add_quad_prism(f"NW_Curve_Stair_{i:02d}", nw_ang_pt(nw_ang_stair0, i * bowl_step_d), nw_ang_pt(stair_a1, i * bowl_step_d), nw_ang_pt(stair_a1, (i + 1) * bowl_step_d), nw_ang_pt(nw_ang_stair0, (i + 1) * bowl_step_d), z_top - 0.02, z_top + 0.03, mats["yellow_stair"], parent=stadium_root, collection=col)
        if i >= 1:
            zh_nw = bowl_base_z + (i + 0.5) * bowl_step_h + 0.04
            stair_h_a1 = nw_cheek_a0 if i <= nw_vom_i1 else nw_ang_vom0
            add_quad_prism(f"NW_Curve_StairH_{i:02d}", nw_ang_pt(nw_ang_stair0, (i - 0.48) * bowl_step_d), nw_ang_pt(stair_h_a1, (i - 0.48) * bowl_step_d), nw_ang_pt(stair_h_a1, i * bowl_step_d + 0.04), nw_ang_pt(nw_ang_stair0, i * bowl_step_d + 0.04), bowl_base_z + i * bowl_step_h, zh_nw, mats["yellow_stair"], parent=stadium_root, collection=col)

    # Vomitório padrão em U na Curva NW (parede interna vermelha, externa preta e barra preta superior contínua), mantendo 100% aberto o vão de veículos e a colunata externa!
    nw_vr1 = nw_vom_i1 * bowl_step_d
    nw_lintel_z = bowl_base_z + nw_vom_i1 * bowl_step_h
    nw_top_front0 = bowl_base_z + 0.94
    nw_top_back = nw_lintel_z + 0.94
    # Parede direita (207°, junto à escada amarela): bochecha frontal + rampa inclinada vermelha por dentro e preta por fora
    add_quad_prism("NW_MainVom_CheekIn_R", nw_ang_pt(nw_ang_vom0 - 0.001, -0.45), nw_ang_pt(nw_ang_vom0 + 0.011, -0.45), nw_ang_pt(nw_ang_vom0 + 0.011, 0.0), nw_ang_pt(nw_ang_vom0 - 0.001, 0.0), 0.0, nw_top_front0, mats["red_brasil"], parent=stadium_root, collection=col)
    add_quad_prism("NW_MainVom_CheekOut_R", nw_ang_pt(nw_cheek_a0, -0.45), nw_ang_pt(nw_ang_vom0 - 0.001, -0.45), nw_ang_pt(nw_ang_vom0 - 0.001, 0.0), nw_ang_pt(nw_cheek_a0, 0.0), bowl_base_z - 0.02, nw_top_front0, mats["black"], parent=stadium_root, collection=col)
    add_sloped_quad_prism("NW_MainVom_WallIn_R", nw_ang_pt(nw_ang_vom0 - 0.001, 0.0), nw_ang_pt(nw_ang_vom0 + 0.011, 0.0), nw_ang_pt(nw_ang_vom0 + 0.011, nw_vr1 + 0.12), nw_ang_pt(nw_ang_vom0 - 0.001, nw_vr1 + 0.12), 0.0, 0.0, nw_top_front0, nw_top_back, mats["red_brasil"], parent=stadium_root, collection=col)
    add_sloped_quad_prism("NW_MainVom_WallOut_R", nw_ang_pt(nw_cheek_a0, 0.0), nw_ang_pt(nw_ang_vom0 - 0.001, 0.0), nw_ang_pt(nw_ang_vom0 - 0.001, nw_vr1 + 0.12), nw_ang_pt(nw_cheek_a0, nw_vr1 + 0.12), bowl_base_z - 0.10, nw_lintel_z - 0.10, nw_top_front0, nw_top_back, mats["black"], parent=stadium_root, collection=col)
    # Parede esquerda (230°, bordo livre sobre o pátio): vermelha por dentro e preta por fora acima da viga inclinada (mantendo vão vazado embaixo!)
    add_sloped_quad_prism("NW_MainVom_WallIn_L", nw_ang_pt(nw_ang1 - 0.011, 0.0), nw_ang_pt(nw_ang1 + 0.001, 0.0), nw_ang_pt(nw_ang1 + 0.001, nw_vr1 + 0.12), nw_ang_pt(nw_ang1 - 0.011, nw_vr1 + 0.12), bowl_base_z - 0.25, nw_lintel_z - 0.25, nw_top_front0, nw_top_back, mats["red_brasil"], parent=stadium_root, collection=col)
    add_sloped_quad_prism("NW_MainVom_WallOut_L", nw_ang_pt(nw_ang1 + 0.001, 0.0), nw_ang_pt(nw_ang1 + 0.011, 0.0), nw_ang_pt(nw_ang1 + 0.011, nw_vr1 + 0.12), nw_ang_pt(nw_ang1 + 0.001, nw_vr1 + 0.12), bowl_base_z - 0.25, nw_lintel_z - 0.25, nw_top_front0, nw_top_back, mats["black"], parent=stadium_root, collection=col)
    # Viga/fundo traseiro em U no degrau 11: interior vermelho com passagem de ambulância livre embaixo, face externa preta para a arquibancada superior
    add_quad_prism("NW_MainVom_BackWallIn", nw_ang_pt(nw_ang_vom0 + 0.011, nw_vr1 - 0.32), nw_ang_pt(nw_ang1 - 0.011, nw_vr1 - 0.32), nw_ang_pt(nw_ang1 - 0.011, nw_vr1 + 0.12), nw_ang_pt(nw_ang_vom0 + 0.011, nw_vr1 + 0.12), nw_lintel_z - 0.95, nw_top_back, mats["red_brasil"], parent=stadium_root, collection=col)
    add_quad_prism("NW_MainVom_BackWallOut", nw_ang_pt(nw_cheek_a0, nw_vr1 + 0.12), nw_ang_pt(nw_ang1 + 0.011, nw_vr1 + 0.12), nw_ang_pt(nw_ang1 + 0.011, nw_vr1 + 0.35), nw_ang_pt(nw_cheek_a0, nw_vr1 + 0.35), nw_lintel_z - 0.25, nw_top_back, mats["black"], parent=stadium_root, collection=col)
    # Barra preta de proteção superior em toda a extensão em U do vomitório
    add_sloped_railing("NW_MainVom_TopBarFrontR", (*nw_ang_pt(nw_ang_vom0 - 0.001, -0.45), nw_top_front0), (*nw_ang_pt(nw_ang_vom0 - 0.001, 0.0), nw_top_front0), mats["black"], height=0.26, post_spacing=1.5, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)
    add_sloped_railing("NW_MainVom_TopBarR", (*nw_ang_pt(nw_ang_vom0 - 0.001, 0.0), nw_top_front0), (*nw_ang_pt(nw_ang_vom0 - 0.001, nw_vr1 + 0.12), nw_top_back), mats["black"], height=0.26, post_spacing=1.6, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)
    add_sloped_railing("NW_MainVom_TopBarBack", (*nw_ang_pt(nw_ang_vom0 - 0.001, nw_vr1 + 0.12), nw_top_back), (*nw_ang_pt(nw_ang1 + 0.001, nw_vr1 + 0.12), nw_top_back), mats["black"], height=0.26, post_spacing=1.6, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)
    add_sloped_railing("NW_MainVom_TopBarL", (*nw_ang_pt(nw_ang1 + 0.001, 0.0), nw_top_front0), (*nw_ang_pt(nw_ang1 + 0.001, nw_vr1 + 0.12), nw_top_back), mats["black"], height=0.26, post_spacing=1.6, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)

    # VIGA INCLINADA DE CONCRETO APARENTE + PÓRTICO ESTRUTURAL NA BORDA LIVRE OESTE (230°, assinatura da imagem 3!)
    nw_p0 = nw_ang_pt(nw_ang1, 0.0)
    nw_p1 = nw_ang_pt(nw_ang1, nw_depth)
    nw_dx, nw_dy = nw_p1[0] - nw_p0[0], nw_p1[1] - nw_p0[1]
    nw_hlen = math.hypot(nw_dx, nw_dy)
    nw_dz = nw_top_z - bowl_base_z
    nw_yaw = math.atan2(nw_dy, nw_dx)
    add_box(
        "NW_Curve_OuterSlopeBeam",
        ((nw_p0[0] + nw_p1[0]) * 0.5, (nw_p0[1] + nw_p1[1]) * 0.5, (bowl_base_z + nw_top_z) * 0.5 - 0.15),
        (math.hypot(nw_hlen, nw_dz) + 0.35, 0.54, 0.68),
        mats["concrete_weathered"],
        rot_y=-math.atan2(nw_dz, nw_hlen),
        rot_z=nw_yaw,
        parent=stadium_root,
        collection=col,
    )
    # Pilares estruturais verticais aparentes na borda oeste e no fundo curvo (estrutura aberta exposta para a rua!)
    add_box("NW_Curve_FrontCol", (nw_p0[0], nw_p0[1], bowl_base_z * 0.5), (0.58, 0.58, bowl_base_z + 0.2), mats["concrete_weathered"], parent=stadium_root, collection=col)
    nw_pmid = nw_ang_pt(nw_ang1, nw_vr1)
    add_box("NW_Curve_MidCol", (nw_pmid[0], nw_pmid[1], nw_lintel_z * 0.5), (0.64, 0.64, nw_lintel_z + 0.1), mats["concrete_weathered"], parent=stadium_root, collection=col)
    nw_pback = nw_ang_pt(nw_ang1, nw_depth + 0.35)
    add_box("NW_Curve_BackCol", (nw_pback[0], nw_pback[1], (nw_top_z + 0.42) * 0.5), (0.66, 0.66, nw_top_z + 0.42), mats["concrete_weathered"], parent=stadium_root, collection=col)
    nw_pc0 = nw_ang_pt(nw_ang0, nw_depth + 0.43)
    nw_pcmid = nw_ang_pt(nw_ang_mid, nw_depth + 0.43)
    nw_pcseg0 = ((nw_pc0[0] + nw_pcmid[0]) * 0.5, (nw_pc0[1] + nw_pcmid[1]) * 0.5)
    nw_pcseg1 = ((nw_pcmid[0] + nw_pback[0]) * 0.5, (nw_pcmid[1] + nw_pback[1]) * 0.5)
    for cname, cpt in (("NW_Curve_BackCol_0", nw_pc0), ("NW_Curve_BackCol_Seg0Mid", nw_pcseg0), ("NW_Curve_BackCol_Mid", nw_pcmid), ("NW_Curve_BackCol_Seg1Mid", nw_pcseg1)):
        add_box(cname, (cpt[0], cpt[1], (nw_top_z + 0.42) * 0.5), (0.62, 0.62, nw_top_z + 0.42), mats["concrete_weathered"], parent=stadium_root, collection=col)

    # Parapeito da Curva NW em grade vazada alinhado exatamente sobre a mureta baixa (sem flutuacao fora da corda!)
    for seg_i, (a0, a1) in enumerate(((nw_ang0, nw_ang_mid), (nw_ang_mid, nw_ang1))):
        add_quad_prism(f"NW_Curve_ParapetBaseIn_{seg_i}", nw_ang_pt(a0, nw_depth), nw_ang_pt(a1, nw_depth), nw_ang_pt(a1, nw_depth + 0.30), nw_ang_pt(a0, nw_depth + 0.30), nw_top_z - 0.35, nw_top_z + 0.42, mats["black"], parent=stadium_root, collection=col)
        add_quad_prism(f"NW_Curve_ParapetBaseOut_{seg_i}", nw_ang_pt(a0, nw_depth + 0.28), nw_ang_pt(a1, nw_depth + 0.28), nw_ang_pt(a1, nw_depth + 0.58), nw_ang_pt(a0, nw_depth + 0.58), nw_top_z - 0.35, nw_top_z + 0.42, mats["concrete_weathered"], parent=stadium_root, collection=col, uv_scale=0.35)
        gp_a = nw_ang_pt(a0, nw_depth + 0.28)
        gp_b = nw_ang_pt(a1, nw_depth + 0.28)
        gp_mid = ((gp_a[0] + gp_b[0]) * 0.5, (gp_a[1] + gp_b[1]) * 0.5)
        seg_yaw = math.atan2(gp_b[1] - gp_a[1], gp_b[0] - gp_a[0])
        for p_tag, pp in ((f"S{seg_i}_Mid", gp_mid), (f"S{seg_i}_End", gp_b)):
            add_box(f"NW_Curve_ParapetPillar_{p_tag}", (pp[0], pp[1], nw_top_z + nw_parapet_h * 0.5), (0.52, 0.54, nw_parapet_h), mats["black"], rot_z=seg_yaw, parent=stadium_root, collection=col)
        add_open_iron_grille(f"NW_Curve_ParapetGrille_{seg_i}_A", gp_a, gp_mid, nw_top_z + 0.42, nw_parapet_h - 0.46, mats["steel_dark"], bar_spacing=0.18, parent=stadium_root, collection=col)
        add_open_iron_grille(f"NW_Curve_ParapetGrille_{seg_i}_B", gp_mid, gp_b, nw_top_z + 0.42, nw_parapet_h - 0.46, mats["steel_dark"], bar_spacing=0.18, parent=stadium_root, collection=col)
    add_sloped_railing("NW_Curve_EndRail", (*nw_ang_pt(nw_ang1, nw_vr1 + 0.12), nw_lintel_z + 0.05), (*nw_ang_pt(nw_ang1, nw_depth + 0.28), nw_top_z + 0.42), mats["steel_dark"], height=1.15, parent=stadium_root, collection=col)

    # (Sem escadaria traseira: o vão Noroeste é entrada direta ao nível do chão para ambulância e veículos de serviço!)

    build_continuous_corner("Curva_Sudeste", (56.5, 39.0), (0.0, 1.0), (1.0, 0.0), bowl_steps, bowl_step_d, bowl_step_h, bowl_base_z, east_north_parapet_h, mats["concrete"], mats["wall_black"], mats["steel_dark"], mats["black"], mats["black"], mats["red_brasil"], mats["yellow_stair"], mat_back_ext=mats["concrete_weathered"], mat_win_glass=mats["pitch_win_glass"], segments=3, r_inner=corner_r_se, red_vomitory=True, open_back=True, close_ground_floor=True, parent_root=stadium_root, collection=col)
    build_continuous_corner("Curva_Nordeste", (-56.5, 39.0), (-1.0, 0.0), (0.0, 1.0), bowl_steps, bowl_step_d, bowl_step_h, bowl_base_z, east_north_parapet_h, mats["concrete"], mats["wall_black"], mats["steel_dark"], mats["black"], mats["black"], mats["red_brasil"], mats["yellow_stair"], mat_back_ext=mats["concrete_weathered"], mat_win_glass=mats["pitch_win_glass"], segments=3, r_inner=corner_r_ne, tunnel_opening=True, open_back=True, parent_root=stadium_root, collection=col)

    # 5. PAVILHÃO SOCIAL — RECUADO E ALINHADO EXATAMENTE ONDE TERMINA A CURVA DA ARQUIBANCADA SUL (y = -41.42)!
    # - Faixa de circulação ampla ao lado do campo (y = -38.8 .. -41.42) + corredor de circulação frontal antes
    #   do início dos degraus (y = -41.42 .. -43.00), contínuo entre Pavilhão Social e Cabines de Rádio!
    # - Mantém intacto o recuo/avanço real da fachada na Rua Dr. João Pessoa (pav_y_inner=-55.4, pav_y_outer=-59.8)!
    west_align_y = -41.42  # alinha exatamente com sw_arc_pt(-48°, 0.0).y = -41.42 e NW_Curve (-41.0)!
    circ_w = 1.58          # corredor de circulação frontal antes do 1º degrau (-41.42 .. -43.00)
    west_tiers_y0 = west_align_y - circ_w  # -43.00

    # Faixa verde-claro fosca de circulação à beira do gramado (recortada em x = 6.53..8.88 para a saída do túnel subterrâneo!)
    west_apron_n = [
        (-52.20, -38.775),
        (6.53, -38.775),
        (6.53, -41.24),
        (-50.15, -41.24),
        (-52.05, -40.55),
    ]
    west_apron_s = [
        (8.88, -38.775),
        (52.45, -38.775),
        (52.45, -41.24),
        (8.88, -41.24),
    ]
    add_polygon_prism("West_Pitchside_Circulation_N", west_apron_n, -0.005, 0.035, mats["pitch_apron_green"], parent=stadium_root, collection=col)
    add_polygon_prism("West_Pitchside_Circulation_S", west_apron_s, -0.005, 0.035, mats["pitch_apron_green"], parent=stadium_root, collection=col)
    add_polygon_prism("West_Pitchside_Circulation_TunFront", [(6.53, -38.84), (8.88, -38.84), (8.88, -38.775), (6.53, -38.775)], -0.005, 0.035, mats["pitch_apron_green"], parent=stadium_root, collection=col)

    # Pavilhão Social aproximado da Arquibancada Sul (x_stad in [+24.7, +51.7] -> 27.0m, 5 vãos, colado à Curva SW!)
    # Todos os módulos da lateral oeste deslocados +3.2m para o Sul ("para esquerda" visto do gramado), fiel à foto real!
    pav_len, pav_cx, pav_y_front = 27.0, 38.2, west_align_y  # x_stad in [+24.7, +51.7]
    pav_y_inner = -55.4   # Recessed ground-floor inner wall (aligned with entrance & north wall!)
    pav_y_outer = -59.8   # Advancing upper facade overhanging the walkable sidewalk colonnade!
    pav_h = 15.35
    colonnade_h = 3.70

    low_steps, low_d, low_h, low_base_z = 8, 0.56, 0.44, 0.05
    low_top_z = low_base_z + low_steps * low_h  # 3.57m (alinhado à arquibancada inferior real)
    low_y_end = west_tiers_y0 - low_steps * low_d  # -47.48

    # CONTENÇÃO EM TELA (ALAMBRADO) RETA NO PADRÃO TUBULAR VERMELHO SOBRE BASE FINA DE CONCRETO:
    # base baixa de concreto no chão (0..0.16m) + postes verticais e tela reta até o topo (z = 2.85m),
    # sem barra horizontal intermediária e sem inclinação superior!
    alam_x_start = 24.70   # encontra exatamente a porta de tela amarela no vão entre módulos (+23.60..+24.70)
    alam_x_end = 52.35     # colado diretamente no pilar frontal da Curva SW da Arquibancada Sul!
    alam_len = alam_x_end - alam_x_start  # 27.65m
    alam_cx = (alam_x_start + alam_x_end) * 0.5  # 38.525
    alam_z0 = 0.16         # topo da base fina de concreto no chão
    alam_top_z = 2.85      # altura total reta da tela e da porta amarela
    alam_vert_h = alam_top_z - alam_z0  # 2.69m
    alam_y = pav_y_front + 0.18  # -41.24

    # Base fina de concreto no chão sob toda a extensão da tela
    add_box("Pav_Alambrado_BaseCurb", (alam_cx, alam_y, alam_z0 * 0.5), (alam_len, 0.20, alam_z0), mats["concrete_weathered"], parent=stadium_root, collection=col)
    # Tela reta contínua (0.16..2.85m) em malha losangular escura nítida + postes e tubo superior vermelhos (sem barra no meio)
    add_mesh_panel("Pav_Alambrado_Mesh", (alam_cx, alam_y, alam_z0 + alam_vert_h * 0.5), alam_len, alam_vert_h, mats["chainlink_mesh"], uv_scale=1.25, parent=stadium_root, collection=col)
    add_cylinder("Pav_Alambrado_TopRail", (alam_cx, alam_y, alam_top_z), 0.032, alam_len, mats["red_brasil"], segments=10, rot=(0.0, math.pi * 0.5, 0.0), parent=stadium_root, collection=col)
    for pi, fx in enumerate(np.linspace(alam_x_start + 0.04, alam_x_end - 0.04, 10)):
        add_cylinder(f"Pav_Alambrado_Post_{pi:02d}", (float(fx), alam_y, alam_z0 + alam_vert_h * 0.5), 0.038, alam_vert_h, mats["red_brasil"], segments=10, parent=stadium_root, collection=col)
    # Piso de circulação frontal nivelado na altura normal do chão (SEM bloco branco elevado!)
    add_box("Pav_Front_Circulation", (pav_cx, (pav_y_front + 0.16 + west_tiers_y0) * 0.5, 0.015), (pav_len, circ_w + 0.24, 0.04), mats["sidewalk"], parent=stadium_root, collection=col)

    # Vão livre de 1.10m entre o Pavilhão Social (+24.70) e as Cabines (+23.60) para a porta de tela amarela interativa (criada em src/main.js)
    add_box("West_YellowGate_PostL", (23.615, alam_y, (0.02 + alam_top_z) * 0.5), (0.03, 0.065, alam_top_z - 0.02), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("West_YellowGate_PostR", (24.685, alam_y, (0.02 + alam_top_z) * 0.5), (0.03, 0.065, alam_top_z - 0.02), mats["steel_dark"], parent=stadium_root, collection=col)

    for i in range(low_steps):
        y_pos, z_top = west_tiers_y0 - (i + 0.5) * low_d, low_base_z + (i + 1) * low_h
        add_box(f"Pav_Low_Tier_{i:02d}", (pav_cx, y_pos, z_top / 2.0), (pav_len, low_d + 0.03, z_top), mats["red_brasil"], parent=stadium_root, collection=col)
    for sx in (pav_cx - 5.8, pav_cx + 5.8):
        for i in range(low_steps):
            add_box(f"Pav_Low_Stair_{sx}_{i:02d}", (sx, west_tiers_y0 - (i + 0.5) * low_d, low_base_z + (i + 1) * low_h + 0.025), (1.05, low_d * 0.95, 0.05), mats["yellow_stair"], parent=stadium_root, collection=col)

    mid_z_bot, mid_z_top = low_top_z, 5.95  # 3.57 .. 5.95
    ext_gx0, ext_gx1, ext_gz0, ext_gz1 = 25.375, 27.425, 4.05, 5.94
    ext_gcx, ext_gw = (ext_gx0 + ext_gx1) * 0.5, ext_gx1 - ext_gx0
    pav_x_min, pav_x_max = pav_cx - pav_len * 0.5, pav_cx + pav_len * 0.5
    # Marquise superior em concreto claro (Pav_Mid_Walkway z = 5.94..6.16) sem camada preta abaixo; parede recuada em y = -48.58
    add_box("Pav_Mid_RecessWall_L", (0.5 * ((pav_x_min + 0.47) + ext_gx0), low_y_end - 1.22, (mid_z_bot + mid_z_top) * 0.5), (ext_gx0 - (pav_x_min + 0.47), 0.24, mid_z_top - mid_z_bot), mats["black"], parent=stadium_root, collection=col)
    add_box("Pav_Mid_RecessWall_R", (0.5 * (ext_gx1 + (pav_x_max - 0.47)), low_y_end - 1.22, (mid_z_bot + mid_z_top) * 0.5), ((pav_x_max - 0.47) - ext_gx1, 0.24, mid_z_top - mid_z_bot), mats["black"], parent=stadium_root, collection=col)
    add_box("Pav_Mid_MarquiseLedge", (pav_cx, low_y_end - 0.55, mid_z_bot - 0.06), (pav_len, 1.10, 0.12), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_ExtStandGate_Threshold", (ext_gcx, low_y_end - 1.17, (mid_z_bot + ext_gz0) * 0.5), (ext_gw, 0.24, ext_gz0 - mid_z_bot), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_ExtStandGate_FrameL", (ext_gx0 + 0.03, low_y_end - 1.17, (ext_gz0 + ext_gz1) * 0.5), (0.06, 0.30, ext_gz1 - ext_gz0), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_ExtStandGate_FrameR", (ext_gx1 - 0.03, low_y_end - 1.17, (ext_gz0 + ext_gz1) * 0.5), (0.06, 0.30, ext_gz1 - ext_gz0), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_ExtStandGate_FrameT", (ext_gcx, low_y_end - 1.17, ext_gz1 - 0.03), (ext_gw, 0.30, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_Mid_BoothFrame", (pav_cx + 9.2, low_y_end - 1.09, 4.58), (3.1, 0.14, 1.32), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Pav_Mid_BoothGlass", (pav_cx + 9.2, low_y_end - 1.06, 4.58), (2.8, 0.12, 1.08), mats["glass_dark"], parent=stadium_root, collection=col)
    add_box("Pav_Mid_Walkway", (pav_cx, low_y_end - 0.65, mid_z_top + 0.1), (pav_len, 1.35, 0.22), mats["concrete"], parent=stadium_root, collection=col)
    add_box("Pav_Mid_RailTop", (pav_cx, low_y_end + 0.05, mid_z_top + 1.15), (pav_len, 0.08, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
    for rx in np.arange(pav_cx - pav_len / 2.0 + 1.0, pav_cx + pav_len / 2.0, 3.2):
        add_box("Pav_Mid_RailPost", (float(rx), low_y_end + 0.05, mid_z_top + 0.65), (0.07, 0.07, 1.0), mats["steel_dark"], parent=stadium_root, collection=col)

    # Elevated Social Grandstand (14 concrete steps at authentic ~29.8 deg stadium slope + ~709 red chairs!)
    # Termina em y = -48.73 - 14 * 0.75 = -59.23 (rente à face interna da fachada externa em -59.275!)
    up_steps, up_d, up_h = 14, 0.75, 0.43
    up_y_start, up_base_z = low_y_end - 1.25, mid_z_top + 0.2  # -48.73, 6.15m -> topo 12.17m (~29.8°)
    up_top_z = up_base_z + up_steps * up_h

    def make_pavilhao_chair_mesh(mat_chair):
        """High-detail smooth-shaded 3D bmesh model of the Bento Freitas Pavilhão Social chair."""
        bm = bmesh.new()
        col_layer = bm.loops.layers.color.new("Color")

        def bm_box(cx, cy, cz, sx, sy, sz, ao=1.0, chamfer=0.0):
            hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
            vs = [
                bm.verts.new((cx - hx, cy - hy, cz - hz)),
                bm.verts.new((cx + hx, cy - hy, cz - hz)),
                bm.verts.new((cx + hx, cy + hy, cz - hz)),
                bm.verts.new((cx - hx, cy + hy, cz - hz)),
                bm.verts.new((cx - hx, cy - hy, cz + hz)),
                bm.verts.new((cx + hx, cy - hy, cz + hz)),
                bm.verts.new((cx + hx, cy + hy, cz + hz)),
                bm.verts.new((cx - hx, cy + hy, cz + hz)),
            ]
            faces = []
            for f_idx in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
                f = bm.faces.new([vs[k] for k in f_idx])
                f.smooth = True
                for lp in f.loops:
                    lp[col_layer] = (ao, ao, ao, 1.0)
                faces.append(f)
            if chamfer > 0.0:
                vs_set = set(vs)
                edges_top = [e for e in bm.edges if all(v in vs_set and abs(v.co.z - (cz + hz)) < 1e-4 for v in e.verts)]
                if edges_top:
                    bmesh.ops.bevel(bm, geom=edges_top, offset=chamfer, segments=1, affect="EDGES")

        def bm_dome_rivet(cx, cy, cz, r_base=0.0095, h_dome=0.0065, normal_dir=(0.0, 1.0, 0.0)):
            """Smooth hemispherical rivet/bolt cap oriented along normal_dir."""
            nd = Vector(normal_dir).normalized()
            ref = Vector((1.0, 0.0, 0.0)) if abs(nd.x) < 0.8 else Vector((0.0, 0.0, 1.0))
            u_ax = nd.cross(ref).normalized()
            v_ax = nd.cross(u_ax).normalized()
            center = Vector((cx, cy, cz))
            n_seg = 8
            ring0 = []
            ring1 = []
            for k in range(n_seg):
                a = 2.0 * math.pi * k / n_seg
                dir_r = u_ax * math.cos(a) + v_ax * math.sin(a)
                ring0.append(bm.verts.new(center + dir_r * r_base - nd * 0.001))
                ring1.append(bm.verts.new(center + dir_r * (r_base * 0.62) + nd * (h_dome * 0.72)))
            v_top = bm.verts.new(center + nd * h_dome)
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                for verts, ao_v in (((ring0[k], ring0[kn], ring1[kn], ring1[k]), 0.92), ((ring1[k], ring1[kn], v_top), 1.0)):
                    f = bm.faces.new(verts)
                    f.smooth = True
                    for lp in f.loops:
                        lp[col_layer] = (ao_v, ao_v, ao_v, 1.0)

        def bm_sweep_yz(samples, ao_fn=None):
            """Sweeps a rectangular cross-section along YZ curve samples: (y, z, x0, x1, half_t)."""
            n = len(samples)
            rings = []
            for idx, (py, pz, x0, x1, half_t) in enumerate(samples):
                y_prev, z_prev = samples[max(0, idx - 1)][:2]
                y_next, z_next = samples[min(n - 1, idx + 1)][:2]
                dy, dz = y_next - y_prev, z_next - z_prev
                ln = math.hypot(dy, dz) or 1.0
                ny, nz = -dz / ln, dy / ln
                yu, zu = py + ny * half_t, pz + nz * half_t
                yd, zd = py - ny * half_t, pz - nz * half_t
                rings.append((
                    bm.verts.new((x0, yu, zu)),
                    bm.verts.new((x1, yu, zu)),
                    bm.verts.new((x1, yd, zd)),
                    bm.verts.new((x0, yd, zd)),
                ))
            for idx in range(n - 1):
                ao_v = ao_fn(idx / max(1, n - 1)) if ao_fn else 1.0
                r_a, r_b = rings[idx], rings[idx + 1]
                for quad in (
                    (r_a[0], r_b[0], r_b[1], r_a[1]),
                    (r_a[2], r_b[2], r_b[3], r_a[3]),
                    (r_a[3], r_b[3], r_b[0], r_a[0]),
                    (r_a[1], r_b[1], r_b[2], r_a[2]),
                ):
                    f = bm.faces.new(quad)
                    f.smooth = True
                    for lp in f.loops:
                        lp[col_layer] = (ao_v, ao_v, ao_v, 1.0)
            for end_quad in ((rings[0][3], rings[0][0], rings[0][1], rings[0][2]), (rings[-1][1], rings[-1][0], rings[-1][3], rings[-1][2])):
                f = bm.faces.new(end_quad)
                f.smooth = True
                for lp in f.loops:
                    lp[col_layer] = (0.85, 0.85, 0.85, 1.0)

        # 1. Smooth ')―(' Hourglass curved steel leg frames + chamfered bolted feet + hex mounting bolts
        leg_t_vals = [k / 11.0 for k in range(12)]
        for sx in (-0.205, 0.205):
            x0, x1 = sx - 0.011, sx + 0.011
            # Front leg arc (quadratic Bezier from foot -> pinch waist -> front seat frame)
            f_samples = []
            for t in leg_t_vals:
                u = 1.0 - t
                py = u * u * 0.220 + 2.0 * u * t * (-0.015) + t * t * 0.178
                pz = u * u * 0.018 + 2.0 * u * t * 0.210 + t * t * 0.398
                f_samples.append((py, pz, x0, x1, 0.0135))
            bm_sweep_yz(f_samples, ao_fn=lambda t: 0.72 + 0.24 * t)

            # Rear leg arc (quadratic Bezier from rear foot -> pinch waist -> rear seat frame)
            r_samples = []
            for t in leg_t_vals:
                u = 1.0 - t
                py = u * u * (-0.210) + 2.0 * u * t * 0.015 + t * t * (-0.180)
                pz = u * u * 0.018 + 2.0 * u * t * 0.210 + t * t * 0.410
                r_samples.append((py, pz, x0, x1, 0.0135))
            bm_sweep_yz(r_samples, ao_fn=lambda t: 0.72 + 0.24 * t)

            # Pinched hourglass central horizontal tie crossbar
            bm_box(sx, 0.00, 0.212, 0.022, 0.135, 0.032, ao=0.80)

            # Chamfered bolted mounting feet + raised mounting bolt heads
            bm_box(sx, 0.232, 0.008, 0.048, 0.078, 0.016, ao=0.72, chamfer=0.004)
            bm_box(sx, -0.222, 0.008, 0.048, 0.074, 0.016, ao=0.72, chamfer=0.004)
            bm_dome_rivet(sx, 0.252, 0.016, r_base=0.0085, h_dome=0.007, normal_dir=(0.0, 0.0, 1.0))
            bm_dome_rivet(sx, -0.240, 0.016, r_base=0.0085, h_dome=0.007, normal_dir=(0.0, 0.0, 1.0))

        # 2. High-res 2D-dished formed sheet-metal seat pan with smooth waterfall rolled front lip + 4 rivets
        seat_prof = [
            (-0.188, 0.426), (-0.150, 0.408), (-0.095, 0.396), (-0.025, 0.390),
            (0.055, 0.392), (0.130, 0.398), (0.182, 0.400), (0.208, 0.394),
            (0.224, 0.378), (0.230, 0.354), (0.224, 0.336),
        ]
        seat_xs = [-0.222, -0.155, -0.080, 0.0, 0.080, 0.155, 0.222]
        n_sp, n_sx = len(seat_prof), len(seat_xs)
        st_top = [[None] * n_sx for _ in range(n_sp)]
        st_bot = [[None] * n_sx for _ in range(n_sp)]
        for ip, (py, pz) in enumerate(seat_prof):
            p_prev, p_next = seat_prof[max(0, ip - 1)], seat_prof[min(n_sp - 1, ip + 1)]
            dy, dz = p_next[0] - p_prev[0], p_next[1] - p_prev[1]
            ln = math.hypot(dy, dz) or 1.0
            ny, nz = -dz / ln, dy / ln
            for ix, xk in enumerate(seat_xs):
                scoop = -0.010 * (1.0 - (xk / 0.222) ** 2) * (1.0 if 1 <= ip <= 7 else 0.45)
                st_top[ip][ix] = bm.verts.new((xk, py + ny * 0.0085, pz + nz * 0.0085 + scoop))
                st_bot[ip][ix] = bm.verts.new((xk, py - ny * 0.0085, pz - nz * 0.0085 + scoop))
        for ip in range(n_sp - 1):
            for ix in range(n_sx - 1):
                f_t = bm.faces.new((st_top[ip][ix], st_top[ip + 1][ix], st_top[ip + 1][ix + 1], st_top[ip][ix + 1]))
                f_b = bm.faces.new((st_bot[ip][ix + 1], st_bot[ip + 1][ix + 1], st_bot[ip + 1][ix], st_bot[ip][ix]))
                f_t.smooth = True
                f_b.smooth = True
                ao_t = 0.90 + 0.10 * (ip / max(1, n_sp - 2))
                for lp in f_t.loops:
                    lp[col_layer] = (ao_t, ao_t, ao_t, 1.0)
                for lp in f_b.loops:
                    lp[col_layer] = (0.68, 0.68, 0.68, 1.0)
        for ip in range(n_sp - 1):
            for q_side in (
                (st_bot[ip][0], st_bot[ip + 1][0], st_top[ip + 1][0], st_top[ip][0]),
                (st_top[ip][-1], st_top[ip + 1][-1], st_bot[ip + 1][-1], st_bot[ip][-1]),
            ):
                f = bm.faces.new(q_side)
                f.smooth = True
                for lp in f.loops:
                    lp[col_layer] = (0.88, 0.88, 0.88, 1.0)
        for ix in range(n_sx - 1):
            for q_end in (
                (st_bot[0][ix], st_top[0][ix], st_top[0][ix + 1], st_bot[0][ix + 1]),
                (st_top[-1][ix], st_bot[-1][ix], st_bot[-1][ix + 1], st_top[-1][ix + 1]),
            ):
                f = bm.faces.new(q_end)
                f.smooth = True
                for lp in f.loops:
                    lp[col_layer] = (0.86, 0.86, 0.86, 1.0)
        for rx in (-0.194, 0.194):
            for ry, rz in ((-0.140, 0.411), (0.115, 0.402)):
                bm_dome_rivet(rx, ry, rz, r_base=0.0085, h_dome=0.0055, normal_dir=(0.0, 0.0, 1.0))

        # 3. Flared sculpted saddle armrests + curved front C-support + smooth rear uprights
        for sx in (-0.205, 0.205):
            # Flared saddle armrest (widens cleanly from 2.8cm at upright to 4.4cm front handrest paddle!)
            arm_t = [k / 11.0 for k in range(12)]
            arm_samples = []
            for t in arm_t:
                u = 1.0 - t
                py = u * u * (-0.208) + 2.0 * u * t * (-0.050) + t * t * 0.116
                pz = u * u * 0.632 + 2.0 * u * t * 0.505 + t * t * 0.612
                hw = 0.014 + 0.008 * math.sin(math.pi * min(1.0, t * 0.9 + 0.1)) + 0.004 * t
                arm_samples.append((py, pz, sx - hw, sx + hw, 0.0085))
            bm_sweep_yz(arm_samples, ao_fn=lambda t: 0.92 + 0.08 * t)

            # Curved front C-arch supporting the armrest from the front side edge of the seat pan
            strut_samples = []
            for t in [k / 9.0 for k in range(10)]:
                u = 1.0 - t
                py = u * u * 0.082 + 2.0 * u * t * 0.165 + t * t * 0.115
                pz = u * u * 0.598 + 2.0 * u * t * 0.505 + t * t * 0.402
                strut_samples.append((py, pz, sx - 0.012, sx + 0.012, 0.010))
            bm_sweep_yz(strut_samples, ao_fn=lambda t: 0.88 + 0.08 * (1.0 - t))

            # Smooth reclined rear backrest upright (slightly proud above backrest top just like photo!)
            up_samples = []
            for t in [k / 8.0 for k in range(9)]:
                u = 1.0 - t
                py = u * u * (-0.178) + 2.0 * u * t * (-0.212) + t * t * (-0.252)
                pz = u * u * 0.405 + 2.0 * u * t * 0.655 + t * t * 0.914
                up_samples.append((py, pz, sx - 0.013, sx + 0.013, 0.012))
            bm_sweep_yz(up_samples, ao_fn=lambda t: 0.86 + 0.14 * t)

        # 4. Rounded-corner curved rectangular backrest plate (open gap z=0.42..0.675 below) + 4 dome rivets
        bk_w, bk_z0, bk_z1 = 0.232, 0.675, 0.900
        bk_rad = 0.022
        xs_bk = [-bk_w + bk_rad * k for k in (0.0, 0.35, 1.0)] + [-0.145, -0.072, 0.0, 0.072, 0.145] + [bk_w - bk_rad * k for k in (1.0, 0.35, 0.0)]
        zs_bk = [bk_z0, bk_z0 + bk_rad * 0.35, bk_z0 + bk_rad, 0.750, 0.825, bk_z1 - bk_rad, bk_z1 - bk_rad * 0.35, bk_z1]
        # Inset corner vertical bounds per column so the 4 corners form real smooth rounded quarters
        vb_grid_f = [[None] * len(xs_bk) for _ in range(len(zs_bk))]
        vb_grid_b = [[None] * len(xs_bk) for _ in range(len(zs_bk))]
        half_th = 0.0085
        for iz, zk in enumerate(zs_bk):
            for ix, xk in enumerate(xs_bk):
                dx_c = max(0.0, abs(xk) - (bk_w - bk_rad))
                if zk < bk_z0 + bk_rad:
                    dz_c = (bk_z0 + bk_rad) - zk
                    z_eff = max(zk, (bk_z0 + bk_rad) - math.sqrt(max(0.0, bk_rad * bk_rad - dx_c * dx_c)))
                elif zk > bk_z1 - bk_rad:
                    z_eff = min(zk, (bk_z1 - bk_rad) + math.sqrt(max(0.0, bk_rad * bk_rad - dx_c * dx_c)))
                else:
                    z_eff = zk
                frac_z = (z_eff - 0.675) / (0.900 - 0.675)
                y_plane = -0.214 - 0.032 * frac_z
                bow = -0.026 * (1.0 - (xk / bk_w) ** 2)
                vb_grid_f[iz][ix] = bm.verts.new((xk, y_plane + bow + half_th, z_eff))
                vb_grid_b[iz][ix] = bm.verts.new((xk, y_plane + bow - half_th, z_eff))
        for iz in range(len(zs_bk) - 1):
            for ix in range(len(xs_bk) - 1):
                f_f = bm.faces.new((vb_grid_f[iz][ix], vb_grid_f[iz][ix + 1], vb_grid_f[iz + 1][ix + 1], vb_grid_f[iz + 1][ix]))
                f_b = bm.faces.new((vb_grid_b[iz][ix + 1], vb_grid_b[iz][ix], vb_grid_b[iz + 1][ix], vb_grid_b[iz + 1][ix + 1]))
                f_f.smooth = True
                f_b.smooth = True
                for lp in f_f.loops:
                    lp[col_layer] = (1.0, 1.0, 1.0, 1.0)
                for lp in f_b.loops:
                    lp[col_layer] = (0.88, 0.88, 0.88, 1.0)
        for ix in range(len(xs_bk) - 1):
            for q_rim in (
                (vb_grid_b[0][ix], vb_grid_f[0][ix], vb_grid_f[0][ix + 1], vb_grid_b[0][ix + 1]),
                (vb_grid_f[-1][ix], vb_grid_b[-1][ix], vb_grid_b[-1][ix + 1], vb_grid_f[-1][ix + 1]),
            ):
                f = bm.faces.new(q_rim)
                f.smooth = True
                for lp in f.loops:
                    lp[col_layer] = (0.92, 0.92, 0.92, 1.0)
        for iz in range(len(zs_bk) - 1):
            for q_rim in (
                (vb_grid_b[iz][0], vb_grid_b[iz + 1][0], vb_grid_f[iz + 1][0], vb_grid_f[iz][0]),
                (vb_grid_f[iz][-1], vb_grid_f[iz + 1][-1], vb_grid_b[iz + 1][-1], vb_grid_b[iz][-1]),
            ):
                f = bm.faces.new(q_rim)
                f.smooth = True
                for lp in f.loops:
                    lp[col_layer] = (0.92, 0.92, 0.92, 1.0)

        # 4 real painted dome rivets on backrest front face
        for rx in (-0.195, 0.195):
            r_bow = -0.026 * (1.0 - (rx / bk_w) ** 2)
            for rz in (0.703, 0.870):
                frac_z = (rz - 0.675) / (0.900 - 0.675)
                ry_f = -0.214 - 0.032 * frac_z + r_bow + half_th
                bm_dome_rivet(rx, ry_f, rz, r_base=0.009, h_dome=0.006, normal_dir=(0.0, 1.0, 0.12))

        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        # Mantém quinas vivas >40° nítidas enquanto superfícies e curvas ficam perfeitamente suaves!
        sharp_edges = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(40.0)]
        if sharp_edges:
            bmesh.ops.split_edges(bm, edges=sharp_edges)
        _apply_box_uv(bm, scale=2.2)
        mesh = bpy.data.meshes.new("Pav_Chair_MeshTemplate")
        bm.to_mesh(mesh)
        bm.free()
        for ca in list(mesh.color_attributes):
            if ca.name != "Color" and len(mesh.color_attributes) > 1:
                mesh.color_attributes.remove(ca)
        mesh.materials.append(mat_chair)
        return mesh

    pav_chair_mesh = make_pavilhao_chair_mesh(mats["seat_red"])

    def make_pavilhao_chair_lod1_mesh(mat_chair):
        """Mid-range (~260 tris) Pavilhão Social chair LOD for 18m..48m."""
        bm = bmesh.new()
        col_layer = bm.loops.layers.color.new("Color")

        def bm_box(cx, cy, cz, sx, sy, sz, ao=1.0):
            hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
            vs = [
                bm.verts.new((cx - hx, cy - hy, cz - hz)), bm.verts.new((cx + hx, cy - hy, cz - hz)),
                bm.verts.new((cx + hx, cy + hy, cz - hz)), bm.verts.new((cx - hx, cy + hy, cz - hz)),
                bm.verts.new((cx - hx, cy - hy, cz + hz)), bm.verts.new((cx + hx, cy - hy, cz + hz)),
                bm.verts.new((cx + hx, cy + hy, cz + hz)), bm.verts.new((cx - hx, cy + hy, cz + hz)),
            ]
            for f_idx in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
                f = bm.faces.new([vs[k] for k in f_idx])
                f.smooth = True
                for lp in f.loops:
                    lp[col_layer] = (ao, ao, ao, 1.0)

        def bm_sweep(samples):
            n = len(samples)
            rings = []
            for idx, (py, pz, x0, x1, ht) in enumerate(samples):
                yp, zp = samples[max(0, idx - 1)][:2]
                yn, zn = samples[min(n - 1, idx + 1)][:2]
                dy, dz = yn - yp, zn - zp
                ln = math.hypot(dy, dz) or 1.0
                ny, nz = -dz / ln, dy / ln
                rings.append((
                    bm.verts.new((x0, py + ny * ht, pz + nz * ht)),
                    bm.verts.new((x1, py + ny * ht, pz + nz * ht)),
                    bm.verts.new((x1, py - ny * ht, pz - nz * ht)),
                    bm.verts.new((x0, py - ny * ht, pz - nz * ht)),
                ))
            for idx in range(n - 1):
                ra, rb = rings[idx], rings[idx + 1]
                for quad in ((ra[0], rb[0], rb[1], ra[1]), (ra[2], rb[2], rb[3], ra[3]), (ra[3], rb[3], rb[0], ra[0]), (ra[1], rb[1], rb[2], ra[2])):
                    f = bm.faces.new(quad)
                    f.smooth = True
                    for lp in f.loops:
                        lp[col_layer] = (1.0, 1.0, 1.0, 1.0)
            for eq in ((rings[0][3], rings[0][0], rings[0][1], rings[0][2]), (rings[-1][1], rings[-1][0], rings[-1][3], rings[-1][2])):
                f = bm.faces.new(eq)
                for lp in f.loops:
                    lp[col_layer] = (1.0, 1.0, 1.0, 1.0)

        for sx in (-0.205, 0.205):
            x0, x1 = sx - 0.012, sx + 0.012
            bm_sweep([(0.220, 0.018, x0, x1, 0.014), (0.055, 0.210, x0, x1, 0.014), (0.178, 0.398, x0, x1, 0.014)])
            bm_sweep([(-0.210, 0.018, x0, x1, 0.014), (-0.055, 0.210, x0, x1, 0.014), (-0.180, 0.410, x0, x1, 0.014)])
            bm_box(sx, 0.0, 0.212, 0.022, 0.13, 0.032)
            bm_sweep([(-0.208, 0.632, sx - 0.016, sx + 0.016, 0.009), (-0.045, 0.542, sx - 0.020, sx + 0.020, 0.009), (0.116, 0.612, sx - 0.018, sx + 0.018, 0.009)])
            bm_sweep([(0.082, 0.598, sx - 0.012, sx + 0.012, 0.010), (0.145, 0.500, sx - 0.012, sx + 0.012, 0.010), (0.115, 0.402, sx - 0.012, sx + 0.012, 0.010)])
            bm_sweep([(-0.178, 0.405, sx - 0.013, sx + 0.013, 0.012), (-0.252, 0.914, sx - 0.013, sx + 0.013, 0.012)])
        bm_sweep([(-0.188, 0.422, -0.222, 0.222, 0.009), (-0.020, 0.388, -0.222, 0.222, 0.009), (0.195, 0.398, -0.222, 0.222, 0.009), (0.226, 0.345, -0.222, 0.222, 0.009)])
        bm_box(0.0, -0.235, 0.788, 0.464, 0.020, 0.225)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        sharp_e = [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > math.radians(40.0)]
        if sharp_e:
            bmesh.ops.split_edges(bm, edges=sharp_e)
        _apply_box_uv(bm, scale=2.2)
        mesh = bpy.data.meshes.new("Pav_Chair_LOD1_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat_chair)
        return mesh

    def make_pavilhao_chair_lod2_mesh(mat_chair):
        """Far (~60 tris) Pavilhão Social chair LOD for >48m stadium views."""
        bm = bmesh.new()
        col_layer = bm.loops.layers.color.new("Color")

        def bm_box(cx, cy, cz, sx, sy, sz):
            hx, hy, hz = sx * 0.5, sy * 0.5, sz * 0.5
            vs = [
                bm.verts.new((cx - hx, cy - hy, cz - hz)), bm.verts.new((cx + hx, cy - hy, cz - hz)),
                bm.verts.new((cx + hx, cy + hy, cz - hz)), bm.verts.new((cx - hx, cy + hy, cz - hz)),
                bm.verts.new((cx - hx, cy - hy, cz + hz)), bm.verts.new((cx + hx, cy - hy, cz + hz)),
                bm.verts.new((cx + hx, cy + hy, cz + hz)), bm.verts.new((cx - hx, cy + hy, cz + hz)),
            ]
            for f_idx in ((3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)):
                f = bm.faces.new([vs[k] for k in f_idx])
                for lp in f.loops:
                    lp[col_layer] = (1.0, 1.0, 1.0, 1.0)

        bm_box(0.0, 0.015, 0.395, 0.44, 0.39, 0.024)
        bm_box(0.0, -0.232, 0.788, 0.464, 0.022, 0.225)
        for sx in (-0.205, 0.205):
            bm_box(sx, 0.0, 0.20, 0.028, 0.38, 0.40)
            bm_box(sx, -0.05, 0.585, 0.032, 0.30, 0.024)
            bm_box(sx, -0.21, 0.65, 0.026, 0.026, 0.50)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        _apply_box_uv(bm, scale=2.2)
        mesh = bpy.data.meshes.new("Pav_Chair_LOD2_Mesh")
        bm.to_mesh(mesh)
        bm.free()
        mesh.materials.append(mat_chair)
        return mesh

    pav_chair_lod1_mesh = make_pavilhao_chair_lod1_mesh(mats["seat_red"])
    pav_chair_lod2_mesh = make_pavilhao_chair_lod2_mesh(mats["seat_red"])

    def place_chair_span(row_idx, x_start, x_end, y_pos, z_top):
        pitch = 0.45
        n_chairs = max(1, int((x_end - x_start) / pitch) + 1)
        span_len = (n_chairs - 1) * pitch
        cx0 = (x_start + x_end - span_len) * 0.5
        cy = y_pos - 0.04
        for k in range(n_chairs):
            cx = cx0 + k * pitch
            obj = bpy.data.objects.new(f"NoCollide_Pav_Chair_r{row_idx:02d}_{int(round((cx + 100) * 100)):05d}", pav_chair_mesh)
            col.objects.link(obj)
            obj.location = Vector((cx, cy, z_top))
            obj.scale = Vector((0.94, 1.0, 1.0))
            obj.parent = stadium_root

    for i in range(up_steps):
        y_pos, z_top = up_y_start - (i + 0.5) * up_d, up_base_z + (i + 1) * up_h
        if i >= 4:
            add_box(f"Pav_Up_Tier_{i:02d}", (pav_cx, y_pos, z_top - 0.35), (pav_len, up_d + 0.04, 0.70), mats["concrete"], parent=stadium_root, collection=col)
            add_box(f"Pav_Up_RiserRed_{i:02d}", (pav_cx, y_pos + up_d * 0.5 + 0.015, z_top - 0.33), (pav_len, 0.04, 0.62), mats["red_brasil"], parent=stadium_root, collection=col)
            place_chair_span(i, pav_cx - 13.15, pav_cx - 6.60, y_pos, z_top)
            place_chair_span(i, pav_cx - 5.00, pav_cx + 5.00, y_pos, z_top)
            place_chair_span(i, pav_cx + 6.60, pav_cx + 13.15, y_pos, z_top)
        else:
            side_w = (pav_len - 4.08) / 2.0
            tier_h_u = 0.50 if i == 0 else 0.70
            riser_h_u = 0.46 if i == 0 else 0.62
            add_box(f"Pav_Up_TierL_{i:02d}", (pav_cx - 2.04 - side_w / 2.0, y_pos, z_top - tier_h_u * 0.5), (side_w, up_d + 0.04, tier_h_u), mats["concrete"], parent=stadium_root, collection=col)
            add_box(f"Pav_Up_TierR_{i:02d}", (pav_cx + 2.04 + side_w / 2.0, y_pos, z_top - tier_h_u * 0.5), (side_w, up_d + 0.04, tier_h_u), mats["concrete"], parent=stadium_root, collection=col)
            add_box(f"Pav_Up_RiserRedL_{i:02d}", (pav_cx - 2.04 - side_w / 2.0, y_pos + up_d * 0.5 + 0.015, z_top - riser_h_u * 0.5 - 0.02), (side_w, 0.04, riser_h_u), mats["red_brasil"], parent=stadium_root, collection=col)
            add_box(f"Pav_Up_RiserRedR_{i:02d}", (pav_cx + 2.04 + side_w / 2.0, y_pos + up_d * 0.5 + 0.015, z_top - riser_h_u * 0.5 - 0.02), (side_w, 0.04, riser_h_u), mats["red_brasil"], parent=stadium_root, collection=col)
            place_chair_span(i, pav_cx - 13.15, pav_cx - 6.60, y_pos, z_top)
            place_chair_span(i, pav_cx - 5.00, pav_cx - 2.32, y_pos, z_top)
            place_chair_span(i, pav_cx + 2.32, pav_cx + 5.00, y_pos, z_top)
            place_chair_span(i, pav_cx + 6.60, pav_cx + 13.15, y_pos, z_top)

    # Escada interna ligando o saguão do 2º pavimento (z = 4.05) ao vomitório superior (z = 6.15)!
    add_box("Pav_Up_VomFloor", (pav_cx, up_y_start - 0.41, up_base_z - 0.15), (3.6, 0.86, 0.30), mats["concrete"], parent=stadium_root, collection=col)
    stair_y0, stair_y1 = up_y_start - 0.82, up_y_start - 3.82  # -49.55 .. -52.55 (pé direito > 2.0m sob degrau i=3!)
    n_vom_stairs = 10
    stair_dz = (up_base_z - 4.05) / n_vom_stairs
    stair_dy = (stair_y0 - stair_y1) / n_vom_stairs
    for vs_i in range(n_vom_stairs):
        sy = stair_y1 + (vs_i + 0.5) * stair_dy
        sz_top = 4.05 + (vs_i + 1) * stair_dz
        add_box(f"Pav_Up_VomStair_{vs_i:02d}", (pav_cx, sy, sz_top - stair_dz * 0.5), (3.44, stair_dy + 0.04, stair_dz + 0.06), mats["concrete"], parent=stadium_root, collection=col)
    # Piso contínuo e 100% nivelado (z = 4.05) em todo o saguão do 2º pavimento, inclusive dos dois lados da escada do vomitório até -48.55!
    add_box("Pav_Concourse_Floor", (pav_cx, (-59.68 + stair_y1) * 0.5, 3.99), (pav_len - 0.48, abs(-59.68 - stair_y1) + 0.2, 0.12), mats["concrete_weathered"], parent=stadium_root, collection=col)
    wing_y0, wing_y1 = stair_y1 - 0.05, low_y_end - 1.07  # -52.60 .. -48.55
    add_box("Pav_Concourse_Floor_WingL", ((24.94 + (pav_cx - 1.84)) * 0.5, (wing_y0 + wing_y1) * 0.5, 3.85), ((pav_cx - 1.84) - 24.94, abs(wing_y1 - wing_y0), 0.40), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Pav_Concourse_Floor_WingR", (((pav_cx + 1.84) + 51.46) * 0.5, (wing_y0 + wing_y1) * 0.5, 3.85), (51.46 - (pav_cx + 1.84), abs(wing_y1 - wing_y0), 0.40), mats["concrete_weathered"], parent=stadium_root, collection=col)
    # Teto plano completo do andar (z = 7.12..7.36) recortado para a escada fechada encostada à parede oeste e para o vão livre do vomitório!
    ceil_y0, ceil_y1 = -59.30, up_y_start - 2.67  # -59.30 .. -51.40
    ceil_x0, ceil_x1 = pav_cx - pav_len * 0.5 + 0.24, pav_cx + pav_len * 0.5 - 0.24  # 24.94 .. 51.46
    st_hole_x0, st_hole_x1, st_hole_y1 = 28.85, 31.69, -57.93
    vom_x0, vom_x1, vom_y1 = pav_cx - 2.04, pav_cx + 2.04, up_y_start - 4.0 * up_d - 0.65  # 36.16..40.24, até y=-52.38 sob Tier 04!
    add_box("Pav_Concourse_Ceiling_L", ((ceil_x0 + st_hole_x0) * 0.5, (ceil_y0 + ceil_y1) * 0.5, 7.24), (st_hole_x0 - ceil_x0, abs(ceil_y1 - ceil_y0), 0.24), mats["concrete"], parent=stadium_root, collection=col)
    add_box("Pav_Concourse_Ceiling_Front", ((st_hole_x0 + st_hole_x1) * 0.5, (st_hole_y1 + ceil_y1) * 0.5, 7.24), (st_hole_x1 - st_hole_x0, abs(ceil_y1 - st_hole_y1), 0.24), mats["concrete"], parent=stadium_root, collection=col)
    add_box("Pav_Concourse_Ceiling_RM", ((st_hole_x1 + vom_x0) * 0.5, (ceil_y0 + ceil_y1) * 0.5, 7.24), (vom_x0 - st_hole_x1, abs(ceil_y1 - ceil_y0), 0.24), mats["concrete"], parent=stadium_root, collection=col)
    add_box("Pav_Concourse_Ceiling_Vom", ((vom_x0 + vom_x1) * 0.5, (ceil_y0 + vom_y1) * 0.5, 7.24), (vom_x1 - vom_x0, abs(vom_y1 - ceil_y0), 0.24), mats["concrete"], parent=stadium_root, collection=col)
    add_box("Pav_Vom_CeilingHeader", (pav_cx, vom_y1 + 0.04, 7.49), (vom_x1 - vom_x0, 0.14, 0.28), mats["concrete"], parent=stadium_root, collection=col)
    add_box("Pav_Concourse_Ceiling_RR", ((vom_x1 + ceil_x1) * 0.5, (ceil_y0 + ceil_y1) * 0.5, 7.24), (ceil_x1 - vom_x1, abs(ceil_y1 - ceil_y0), 0.24), mats["concrete"], parent=stadium_root, collection=col)

    # Caixa de escada fechada encostada à parede oeste (y = -59.275..-58.02) + paredes vermelhas até o teto
    # e parede de entrada em x = 27.80 com vão para a porta branca interativa!
    st_wall_y0, st_wall_y1 = -58.02, -57.84  # parede de 18cm de espessura do chão ao teto
    st_w = st_wall_y0 - (-59.275)            # 1.255m livres dentro da escada
    st_cy = -59.275 + st_w * 0.5            # -58.6475
    st_entry_x = 27.80
    st_end_x = 31.82
    st_x_bot, st_x_top = 27.88, 31.68
    add_box("Pav_UpperStair_Wall", ((st_entry_x + st_end_x) * 0.5, (st_wall_y0 + st_wall_y1) * 0.5, 5.585), (st_end_x - st_entry_x, st_wall_y1 - st_wall_y0, 3.07), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_UpperStair_BackWall", (st_end_x - 0.06, (-59.275 + st_wall_y1) * 0.5, 5.585), (0.12, st_wall_y1 - (-59.275), 3.07), mats["red_brasil"], parent=stadium_root, collection=col)
    # Parede frontal da entrada da escada (x = 27.80) com vão de porta branca (y = -59.16 .. -58.14, z = 4.05 .. 6.23)
    sd_y0_u, sd_y1_u, sd_z1_u = -59.16, -58.14, 6.23
    add_box("Pav_UpperStair_EntryWall_L", (st_entry_x, (-59.275 + sd_y0_u) * 0.5, (4.05 + sd_z1_u) * 0.5), (0.16, sd_y0_u - (-59.275), sd_z1_u - 4.05), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_UpperStair_EntryWall_R", (st_entry_x, (sd_y1_u + st_wall_y1) * 0.5, (4.05 + sd_z1_u) * 0.5), (0.16, st_wall_y1 - sd_y1_u, sd_z1_u - 4.05), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_UpperStair_EntryWall_Head", (st_entry_x, (-59.275 + st_wall_y1) * 0.5, (sd_z1_u + 7.12) * 0.5), (0.16, st_wall_y1 - (-59.275), 7.12 - sd_z1_u), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_UpperStairDoor_FrameL", (st_entry_x, sd_y0_u + 0.02, (4.05 + sd_z1_u) * 0.5), (0.18, 0.04, sd_z1_u - 4.05), mats["white"], parent=stadium_root, collection=col)
    add_box("Pav_UpperStairDoor_FrameR", (st_entry_x, sd_y1_u - 0.02, (4.05 + sd_z1_u) * 0.5), (0.18, 0.04, sd_z1_u - 4.05), mats["white"], parent=stadium_root, collection=col)
    add_box("Pav_UpperStairDoor_FrameT", (st_entry_x, (sd_y0_u + sd_y1_u) * 0.5, sd_z1_u - 0.02), (0.18, sd_y1_u - sd_y0_u, 0.04), mats["white"], parent=stadium_root, collection=col)
    add_box("NoCollide_Pav_StairEntryLamp", (28.35, st_cy, 7.09), (0.70, 0.24, 0.05), mats["lamp"], parent=stadium_root, collection=col)

    n_up_st = 15
    st_dz = (7.36 - 4.05) / n_up_st
    st_dx = (st_x_top - st_x_bot) / n_up_st  # 0.26m por degrau
    for ui in range(n_up_st):
        sx_u = st_x_bot + (ui + 0.5) * st_dx
        sz_top_u = 4.05 + (ui + 1) * st_dz
        add_box(f"Pav_UpperStair_Step_{ui:02d}", (sx_u, st_cy, (4.05 + sz_top_u) * 0.5), (st_dx + 0.03, st_w, sz_top_u - 4.05), mats["concrete_weathered"], parent=stadium_root, collection=col)
    # Guarda-corpo no andar superior ao redor da abertura da escada (saída aberta em x >= 31.80!)
    add_sloped_railing("Pav_UpperFloor_ShaftRailSide", (st_hole_x0, st_hole_y1, 7.36), (st_hole_x1, st_hole_y1, 7.36), mats["steel_dark"], height=0.96, post_spacing=1.2, parent=stadium_root, collection=col)
    add_sloped_railing("Pav_UpperFloor_ShaftRailEnd", (st_hole_x0, -59.27, 7.36), (st_hole_x0, st_hole_y1, 7.36), mats["steel_dark"], height=0.96, post_spacing=1.0, parent=stadium_root, collection=col)
    add_box("NoCollide_Pav_UpperFloorLamp_1", (34.00, -57.20, 10.60), (1.40, 0.28, 0.06), mats["lamp"], parent=stadium_root, collection=col)
    add_box("NoCollide_Pav_UpperFloorLamp_2", (44.00, -57.20, 10.60), (1.40, 0.28, 0.06), mats["lamp"], parent=stadium_root, collection=col)
    # Paredes laterais da escada do vomitório estendidas até o teto e degraus 0..3 (sem bloqueio de cabeça!)
    for side_tag, sx_w in (("L", pav_cx - 1.84), ("R", pav_cx + 1.84)):
        add_box(f"Pav_Concourse_SideWall{side_tag}", (sx_w, (stair_y1 + -51.73) * 0.5, 5.81), (0.24, abs(-51.73 - stair_y1) + 0.16, 3.62), mats["concrete_dark"], parent=stadium_root, collection=col)
        add_box(f"Pav_Concourse_SideWall{side_tag}_S3", (sx_w, (-51.73 + -50.98) * 0.5, 5.64), (0.24, 0.80, 3.28), mats["concrete_dark"], parent=stadium_root, collection=col)
        add_box(f"Pav_Concourse_SideWall{side_tag}_S2", (sx_w, (-50.98 + -50.23) * 0.5, 5.425), (0.24, 0.80, 2.85), mats["concrete_dark"], parent=stadium_root, collection=col)
        add_box(f"Pav_Concourse_SideWall{side_tag}_S1", (sx_w, (-50.23 + stair_y0) * 0.5, 5.21), (0.24, abs(stair_y0 - -50.23) + 0.16, 2.42), mats["concrete_dark"], parent=stadium_root, collection=col)
    for lx_c in (26.40, 32.00, 38.20, 44.50, 49.00):
        add_box(f"NoCollide_Pav_ConcourseLamp_{lx_c:.1f}", (lx_c, -56.20, 7.09), (1.40, 0.28, 0.06), mats["lamp"], parent=stadium_root, collection=col)

    # Divisória em vidro fumê fechando o Salão de Honra (x = 40.04, entre a parede da escada y=-52.55 e a parede oeste y=-59.275):
    # parte esquerda fixa junto à escada (-57.15..-52.55) + vão à direita (-59.15..-57.15) para porta dupla de vidro fumê!
    sh_x = pav_cx + 1.84  # 40.04 (alinhado com Pav_Concourse_SideWallR)
    add_box("SalaoHonra_FrameBot", (sh_x, -54.85, 4.08), (0.08, 4.60, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("SalaoHonra_FrameTop", (sh_x, -54.85, 7.09), (0.08, 4.60, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("SalaoHonra_FrameLeft", (sh_x, -52.58, 5.585), (0.08, 0.06, 3.07), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("SalaoHonra_MullionMid", (sh_x, -57.12, 5.585), (0.09, 0.06, 3.07), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("SalaoHonra_FixedGlass", (sh_x, -54.85, 5.585), (0.022, 4.48, 2.95), mats["smoked_glass"], parent=stadium_root, collection=col)
    add_box("SalaoHonra_FrameRight", (sh_x, -59.2125, 5.585), (0.09, 0.125, 3.07), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("SalaoHonra_DoorLintel", (sh_x, -58.15, 6.325), (0.08, 2.00, 0.05), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("SalaoHonra_DoorTop", (sh_x, -58.15, 7.09), (0.08, 2.00, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("SalaoHonra_DoorTransomGlass", (sh_x, -58.15, 6.705), (0.022, 1.94, 0.71), mats["smoked_glass"], parent=stadium_root, collection=col)
    # Padrão oficial de vomitório em concreto contínuo em U (interno vermelho + externo preto + barra superior em ferro preto)
    pv_y0 = up_y_start                         # -48.73 (frente voltada ao campo)
    pv_ym = up_y_start - 0.82                  # -49.55 (início do mergulho da escada)
    pv_y1 = up_y_start - 4.0 * up_d            # -51.73 (fundo junto ao Tier 04)
    pv_top_front = up_base_z + 2.0 * up_h + 0.95  # 7.96m
    pv_top_back = up_base_z + 5.0 * up_h + 0.95   # 9.25m
    pv_top_mid = pv_top_front + ((pv_y0 - pv_ym) / (pv_y0 - pv_y1)) * (pv_top_back - pv_top_front)
    for side_s, side_tag in ((-1.0, "L"), (1.0, "R")):
        ix0 = (pav_cx - 1.92) if side_s < 0 else (pav_cx + 1.70)
        ix1 = (pav_cx - 1.70) if side_s < 0 else (pav_cx + 1.92)
        ox0 = (pav_cx - 2.04) if side_s < 0 else (pav_cx + 1.92)
        ox1 = (pav_cx - 1.92) if side_s < 0 else (pav_cx + 2.04)
        add_sloped_wall_prism(f"Pav_Up_VomWallInF_{side_tag}", ix0, ix1, pv_y0, pv_ym, 6.00, 6.00, pv_top_front, pv_top_mid, mats["red_brasil"], parent=stadium_root, collection=col)
        add_sloped_wall_prism(f"Pav_Up_VomWallInB_{side_tag}", ix0, ix1, pv_ym, pv_y1, 4.05, 4.05, pv_top_mid, pv_top_back, mats["red_brasil"], parent=stadium_root, collection=col)
        add_sloped_wall_prism(f"Pav_Up_VomWallOut_{side_tag}", ox0, ox1, pv_y0, pv_y1, 6.35, 7.60, pv_top_front, pv_top_back, mats["black"], parent=stadium_root, collection=col)
    add_box("Pav_Up_VomBackWallIn", (pav_cx, pv_y1 + 0.06, 0.5 * (7.24 + pv_top_back)), (3.84, 0.14, pv_top_back - 7.24), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_Up_VomBackWallOut", (pav_cx, pv_y1 - 0.07, 0.5 * (7.60 + pv_top_back)), (4.08, 0.14, pv_top_back - 7.60), mats["black"], parent=stadium_root, collection=col)
    vr_xl, vr_xr = pav_cx - 1.91, pav_cx + 1.91
    vr_y0, vr_y1 = pv_y0 - 0.04, pv_y1 - 0.04
    add_sloped_railing("Pav_Up_VomTopBarL", (vr_xl, vr_y0, pv_top_front), (vr_xl, vr_y1, pv_top_back), mats["black"], height=0.26, post_spacing=1.0, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)
    add_sloped_railing("Pav_Up_VomTopBarR", (vr_xr, vr_y0, pv_top_front), (vr_xr, vr_y1, pv_top_back), mats["black"], height=0.26, post_spacing=1.0, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)
    add_sloped_railing("Pav_Up_VomTopBarBack", (vr_xl, vr_y1, pv_top_back), (vr_xr, vr_y1, pv_top_back), mats["black"], height=0.26, post_spacing=1.1, parent=stadium_root, collection=col, include_mid=False, bar_thick=0.06, post_thick=0.055)
    for sx in (pav_cx - 5.8, pav_cx + 5.8):
        for i in range(up_steps):
            add_box(f"Pav_Up_Stair_{sx}_{i:02d}", (sx, up_y_start - (i + 0.5) * up_d, up_base_z + (i + 1) * up_h + 0.03), (1.05, up_d * 0.96, 0.06), mats["yellow_stair"], parent=stadium_root, collection=col)
    up_y_top_mid = up_y_start - (up_steps - 0.5) * up_d  # centro do último degrau (-58.81)
    up_y_back = up_y_start - up_steps * up_d             # fundo do último degrau (-59.32), encostado na fachada traseira
    for side in (-1.0, 1.0):
        sx = pav_cx + side * (pav_len / 2.0 - 0.08)
        if side < 0.0:
            add_sloped_railing("Pav_Low_EndRail_-1.0", (sx, west_tiers_y0, low_base_z), (sx, low_y_end, low_top_z), mats["steel_dark"], height=1.05, parent=stadium_root, collection=col)
        else:
            add_sloped_railing(f"Pav_Low_EndRail_{side}", (sx, west_tiers_y0, low_base_z), (sx, low_y_end, low_top_z), mats["steel_dark"], height=1.05, parent=stadium_root, collection=col)
        # Guarda-corpo metálico na lateral da passarela intermediária ligando a grade frontal à arquibancada superior
        add_sloped_railing(f"Pav_Mid_EndRail_{side}", (sx, low_y_end + 0.05, mid_z_top + 0.05), (sx, up_y_start, up_base_z + 0.10), mats["steel_dark"], height=1.10, post_spacing=1.5, parent=stadium_root, collection=col)
        # Guarda-corpo metálico contínuo acompanhando os degraus superiores até a parede traseira (sem parede tapando!)
        add_sloped_railing(f"Pav_Up_EndRail_{side}", (sx, up_y_start, up_base_z + 0.10), (sx, up_y_top_mid, up_top_z), mats["steel_dark"], height=1.10, post_spacing=1.7, parent=stadium_root, collection=col)
        add_sloped_railing(f"Pav_Up_EndRailTop_{side}", (sx, up_y_top_mid, up_top_z), (sx, up_y_back, up_top_z), mats["steel_dark"], height=1.10, post_spacing=1.0, parent=stadium_root, collection=col)

    # 5D. WALKABLE GROUND-LEVEL COLONNADE (GALERIA SOB AS SOCIAIS: y = -59.6 .. -55.4, z = 0.14 .. 3.70m!)
    # Recessed inner red wall at y_stad = -55.4 com vão aberto para a porta da Central de Sócios (acesso ao saguão interno!)
    col_bay_w = pav_len / 8.0  # 3.375m entre pilares da colunata
    pav_col_x0 = pav_cx - pav_len * 0.5
    pav_col_x1 = pav_cx + pav_len * 0.5
    door_cx = pav_col_x0 + 3.5 * col_bay_w  # 36.5125 (vão 3 após a 4ª janela)
    door_open_w, door_open_z1 = 1.84, 2.61
    door_x0, door_x1 = door_cx - door_open_w * 0.5, door_cx + door_open_w * 0.5
    add_box("Pavilhao_InnerGroundWall_L", ((pav_col_x0 + door_x0) * 0.5, pav_y_inner + 0.25, colonnade_h * 0.5), (door_x0 - pav_col_x0, 0.55, colonnade_h), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_InnerGroundWall_Header", (door_cx, pav_y_inner + 0.25, (door_open_z1 + colonnade_h) * 0.5), (door_open_w, 0.55, colonnade_h - door_open_z1), mats["red_brasil"], parent=stadium_root, collection=col)
    # Degrau / soleira elevada estritamente sob a porta e batente (sem avançar na calçada!)
    add_box("Pav_ClubDoor_Step", (door_cx, pav_y_inner + 0.25, 0.215), (door_open_w, 0.59, 0.15), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Pav_ClubDoor_FrameL", (door_x0 + 0.035, pav_y_inner + 0.25, 1.45), (0.07, 0.59, 2.32), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_ClubDoor_FrameR", (door_x1 - 0.035, pav_y_inner + 0.25, 1.45), (0.07, 0.59, 2.32), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_ClubDoor_FrameT", (door_cx, pav_y_inner + 0.25, 2.575), (door_open_w, 0.59, 0.07), mats["steel_dark"], parent=stadium_root, collection=col)

    # 4 janelas menores da direita para a esquerda obedecendo exatamente os quadrantes das colunas (vãos 7, 6, 5, 4) — visíveis nos DOIS lados!
    col_win_w = 2.65
    col_win_y_out = pav_y_inner - 0.005  # -55.405 (face externa -55.425)
    col_win_y_in = pav_y_inner + 0.505   # -54.895 (face interna -54.875)
    col_win_cxs = [pav_col_x0 + (7 - wi + 0.5) * col_bay_w for wi in range(4)]  # vãos 7, 6, 5, 4 ([50.01, 46.64, 43.26, 39.89])
    for wi, wx in enumerate(col_win_cxs):
        add_pavilhao_window(
            f"Pav_TransomWin_{wi + 1}",
            (wx, col_win_y_out, 2.58),
            col_win_w,
            0.96,
            4,
            mats,
            frame_mat=mats["steel_dark"],
            glass_mat=mats["frosted_glass"],
            parent=stadium_root,
            collection=col,
        )
        add_pavilhao_window(
            f"Pav_TransomWin_In_{wi + 1}",
            (wx, col_win_y_in, 2.58),
            col_win_w,
            0.96,
            4,
            mats,
            rot_z=math.pi,
            frame_mat=mats["steel_dark"],
            glass_mat=mats["frosted_glass"],
            parent=stadium_root,
            collection=col,
        )

    # Pequenas bilheterias passantes (5 sob 1ª janela no vão 7 e 4 sob 2ª janela no vão 6), visíveis e vazadas nos dois lados!
    booth_groups = (
        ("W1", col_win_cxs[0], 5, 0.56),
        ("W2", col_win_cxs[1], 4, 0.62),
    )
    booth_list = []
    for gtag, gcx, count, pitch in booth_groups:
        start_x = gcx - 0.5 * (count - 1) * pitch
        for bi in range(count):
            booth_list.append((gtag, bi + 1, start_x + bi * pitch))
    booth_list.sort(key=lambda item: item[2])

    booth_hole_w, booth_z0, booth_z1 = 0.36, 1.19, 1.57
    booth_zc = (booth_z0 + booth_z1) * 0.5
    wall_r_len = pav_col_x1 - door_x1
    wall_r_cx = (door_x1 + pav_col_x1) * 0.5
    add_box("Pavilhao_InnerGroundWall_R_Bot", (wall_r_cx, pav_y_inner + 0.25, booth_z0 * 0.5), (wall_r_len, 0.55, booth_z0), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_InnerGroundWall_R_Top", (wall_r_cx, pav_y_inner + 0.25, (booth_z1 + colonnade_h) * 0.5), (wall_r_len, 0.55, colonnade_h - booth_z1), mats["red_brasil"], parent=stadium_root, collection=col)
    x_cursor = door_x1
    for p_idx, (gtag, bnum, bx) in enumerate(booth_list):
        seg_x1 = bx - booth_hole_w * 0.5
        if seg_x1 - x_cursor > 0.02:
            add_box(f"Pavilhao_InnerGroundWall_R_Pier_{p_idx}", ((x_cursor + seg_x1) * 0.5, pav_y_inner + 0.25, booth_zc), (seg_x1 - x_cursor, 0.55, booth_z1 - booth_z0), mats["red_brasil"], parent=stadium_root, collection=col)
        x_cursor = bx + booth_hole_w * 0.5
        # Túnel metálico escuro atravessando toda a espessura da parede + balcão e placa nos dois lados
        add_box(f"Pav_TicketJambL_{gtag}_{bnum}", (bx - 0.16, pav_y_inner + 0.25, booth_zc), (0.045, 0.63, 0.44), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"Pav_TicketJambR_{gtag}_{bnum}", (bx + 0.16, pav_y_inner + 0.25, booth_zc), (0.045, 0.63, 0.44), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"Pav_TicketHead_{gtag}_{bnum}", (bx, pav_y_inner + 0.25, booth_z1 + 0.015), (0.41, 0.63, 0.045), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"Pav_TicketLedge_{gtag}_{bnum}", (bx, pav_y_inner + 0.25, booth_z0 - 0.015), (0.42, 0.68, 0.045), mats["steel_dark"], parent=stadium_root, collection=col)
        for sign_y, tag_off in ((-0.04, -0.035), (0.54, 0.035)):
            add_box(f"Pav_TicketPlaque_{gtag}_{bnum}_{'out' if sign_y < 0 else 'in'}", (bx, pav_y_inner + sign_y, 1.72), (0.40, 0.06, 0.15), mats["white"], parent=stadium_root, collection=col)
            add_box(f"Pav_TicketPlaqueTag_{gtag}_{bnum}_{'out' if sign_y < 0 else 'in'}", (bx, pav_y_inner + sign_y + tag_off, 1.765), (0.30, 0.04, 0.036), mats["red_brasil"], parent=stadium_root, collection=col)
    if pav_col_x1 - x_cursor > 0.02:
        add_box("Pavilhao_InnerGroundWall_R_PierEnd", ((x_cursor + pav_col_x1) * 0.5, pav_y_inner + 0.25, booth_zc), (pav_col_x1 - x_cursor, 0.55, booth_z1 - booth_z0), mats["red_brasil"], parent=stadium_root, collection=col)

    # Red-painted flat ceiling soffit overhanging the entire walkable colonnade (y = -59.8 .. -55.4)!
    col_depth = abs(pav_y_outer - pav_y_inner)
    col_cy = (pav_y_outer + pav_y_inner) * 0.5
    add_box("Pavilhao_ColonnadeCeiling", (pav_cx, col_cy, colonnade_h + 0.14), (pav_len + 0.2, col_depth + 0.4, 0.28), mats["red_brasil"], parent=stadium_root, collection=col)
    # Dark-grey longitudinal fascia beam along outer colonnade edge
    add_box("Pavilhao_OuterBeamLong", (pav_cx, pav_y_outer + 0.35, colonnade_h - 0.05), (pav_len + 0.3, 0.65, 0.62), mats["apt_dark"], parent=stadium_root, collection=col, bevel=0.03)

    # 5E. ADVANCING UPPER STORIES AT y_stad = -59.8 OVERHANGING THE COLONNADE
    # Padrão autêntico (fotos reais): 3 cintas horizontais de concreto, janelas de correr de 4 folhas em alumínio
    # com persianas sob as vigas, condensadores de AC, 6 mísulas/contrafortes com calhas escuras e cobertura metálica com terças/mãos-francesas!
    num_bays = 8  # 8 vãos na fachada -> 6 janelas no 1º piso + 8 janelas no 2º piso + 8 minijanelas no último andar
    upper_wall_top_z = 12.22  # 5cm acima da 14ª fileira (12.17m), deixando vão amplo de parede vermelha entre 2º piso e minijanelas!
    rg_x, rg_w, rg_h = 26.40, 2.05, 2.32
    rg_x0, rg_x1 = rg_x - rg_w * 0.5, rg_x + rg_w * 0.5  # 25.375 .. 27.425 (abertura do portão da rampa!)
    rg_z0, rg_z1 = 4.05, 4.05 + rg_h                        # 4.05 .. 6.37m
    pav_x0, pav_x1 = pav_cx - pav_len / 2.0, pav_cx + pav_len / 2.0  # 24.70 .. 51.70
    add_box("Pavilhao_UpperFacade_L", ((pav_x0 + rg_x0) * 0.5, pav_y_outer + 0.25, colonnade_h + (upper_wall_top_z - colonnade_h) * 0.5), (rg_x0 - pav_x0, 0.55, upper_wall_top_z - colonnade_h), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_UpperFacade_R", ((rg_x1 + pav_x1) * 0.5, pav_y_outer + 0.25, colonnade_h + (upper_wall_top_z - colonnade_h) * 0.5), (pav_x1 - rg_x1, 0.55, upper_wall_top_z - colonnade_h), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_UpperFacade_Sill", (rg_x, pav_y_outer + 0.25, (colonnade_h + rg_z0) * 0.5), (rg_w, 0.55, rg_z0 - colonnade_h), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_UpperFacade_Header", (rg_x, pav_y_outer + 0.25, (rg_z1 + upper_wall_top_z) * 0.5), (rg_w, 0.55, upper_wall_top_z - rg_z1), mats["red_brasil"], parent=stadium_root, collection=col)
    # Quadro comemorativo em vidro centralizado na nova parede inteiriça da escada (y = -57.825, face voltada para +Y dentro do saguão)
    mem_x, mem_y, mem_z = 29.80, -57.825, 5.55
    mem_w, mem_h = 2.00, 1.214
    add_box("Pav_Concourse_MemorialBack", (mem_x, mem_y, mem_z), (mem_w + 0.02, 0.030, mem_h + 0.02), mats["black"], parent=stadium_root, collection=col)
    mem_plaque = add_plaque_box("Pav_Concourse_MemorialPlaque", (mem_x, mem_y + 0.024, mem_z), mem_w, 0.022, mem_h, mats["pav_memorial"], parent=stadium_root, collection=col)
    mem_plaque.rotation_euler = Euler((0.0, 0.0, math.pi), "XYZ")
    for ptag, px_off, pz_off in (
        ("TL", -mem_w * 0.45, mem_h * 0.515),
        ("TC", 0.0, mem_h * 0.515),
        ("TR", mem_w * 0.45, mem_h * 0.515),
        ("ML", -mem_w * 0.512, 0.0),
        ("MR", mem_w * 0.512, 0.0),
        ("BL", -mem_w * 0.45, -mem_h * 0.515),
        ("BC", 0.0, -mem_h * 0.515),
        ("BR", mem_w * 0.45, -mem_h * 0.515),
    ):
        add_cylinder(f"NoCollide_Pav_MemorialPin_{ptag}", (mem_x + px_off, mem_y + 0.028, mem_z + pz_off), 0.018, 0.036, mats["aluminum"], segments=8, rot=(math.pi * 0.5, 0.0, 0.0), parent=stadium_root, collection=col)
    # Massive upper concrete fascia (z=12.74..14.32, logo acima das minijanelas) + red parapet trim + coping
    add_box("Pavilhao_RoofBackBeam", (pav_cx, pav_y_outer - 0.08, 13.53), (pav_len + 0.30, 0.56, 1.58), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Pavilhao_RoofTopRedBand", (pav_cx, pav_y_outer - 0.08, 14.50), (pav_len + 0.30, 0.56, 0.38), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_RoofTopCoping", (pav_cx, pav_y_outer - 0.08, 14.77), (pav_len + 0.34, 0.60, 0.16), mats["concrete_weathered"], parent=stadium_root, collection=col)

    def add_yz_end_wall(wname, x_center, thick, pts_yz, mat):
        bm_w = bmesh.new()
        hx = thick * 0.5
        v_l = [bm_w.verts.new((x_center - hx, py, pz)) for (py, pz) in pts_yz]
        v_r = [bm_w.verts.new((x_center + hx, py, pz)) for (py, pz) in pts_yz]
        bm_w.faces.new(list(reversed(v_l)))
        bm_w.faces.new(v_r)
        nw = len(pts_yz)
        for k in range(nw):
            kn = (k + 1) % nw
            bm_w.faces.new((v_l[k], v_l[kn], v_r[kn], v_r[k]))
        bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
        me_w = bpy.data.meshes.new(wname)
        bm_w.to_mesh(me_w)
        bm_w.free()
        obj_w = bpy.data.objects.new(wname, me_w)
        col.objects.link(obj_w)
        obj_w.data.materials.append(mat)
        obj_w.parent = stadium_root
        return obj_w

    # Paredes laterais inclinadas inclinadas suaves (~29.8°, sem degraus recortados!): ambas abertas abaixo de z = 3.70m
    # para as passagens térreas (SouthEnd -> Pátio Sul, NorthEnd -> Corredor entre Pavilhão e Cabines de Rádio)
    north_end_slope_pts = [
        (pav_y_outer + 0.45, colonnade_h),
        (low_y_end - 1.10, colonnade_h),
        (low_y_end - 1.10, mid_z_top),
        (up_y_start, up_base_z),
        (up_y_back, up_top_z),
        (pav_y_outer + 0.45, upper_wall_top_z),
    ]
    # SouthEnd opens ground-level concourse archway (y in [-55.4, -48.6], z in [0, 3.70]) connecting entrance gates to Pavilhão Social!
    south_end_slope_pts = [
        (pav_y_outer + 0.45, colonnade_h),
        (low_y_end - 1.10, colonnade_h),
        (low_y_end - 1.10, 0.0),
        (low_y_end, 0.0),
        (low_y_end, mid_z_bot),
        (low_y_end - 1.10, mid_z_bot),
        (low_y_end - 1.10, mid_z_top),
        (up_y_start, up_base_z),
        (up_y_back, up_top_z),
        (pav_y_outer + 0.45, upper_wall_top_z),
    ]
    slope_dy = up_y_start - up_y_back
    slope_dz = up_top_z - up_base_z
    slope_len = math.hypot(slope_dy, slope_dz)
    slope_ang = math.atan2(slope_dz, slope_dy)  # inclinação natural ~29.8°
    for end_tag, end_x, pts_wall in (("SouthEnd", pav_cx + pav_len / 2.0 - 0.24, south_end_slope_pts), ("NorthEnd", pav_cx - pav_len / 2.0 + 0.24, north_end_slope_pts)):
        add_yz_end_wall(f"Pavilhao_{end_tag}_SlopeWall", end_x, 0.46, pts_wall, mats["red_brasil"])
        # Cintas horizontais cinza de concreto atravessando a parede lateral (conforme foto real 2)
        add_box(f"Pavilhao_{end_tag}_ColTopBelt", (end_x, col_cy, 3.92), (0.52, col_depth + 0.25, 0.26), mats["concrete_weathered"], parent=stadium_root, collection=col)
        add_box(f"Pavilhao_{end_tag}_MidBelt", (end_x, -55.45, 7.30), (0.54, 8.95, 0.40), mats["concrete_weathered"], parent=stadium_root, collection=col)
        # Borda inclinada cinza de acabamento sob o guarda-corpo (-slope_ang desce no sentido +Y do campo)
        add_box(f"Pavilhao_{end_tag}_SlopeCoping", (end_x, (up_y_start + up_y_back) * 0.5, (up_base_z + up_top_z) * 0.5 - 0.08), (0.54, slope_len + 0.1, 0.30), mats["concrete_weathered"], rot_x=-slope_ang, parent=stadium_root, collection=col)
        add_box(f"Pavilhao_{end_tag}_ColBeam", (end_x, col_cy, colonnade_h - 0.05), (0.55, col_depth + 0.2, 0.58), mats["apt_dark"], parent=stadium_root, collection=col)

    # Saguão térreo da Central de Sócios (sem escada, com piso nivelado até -47.45 eliminando desnível e teto totalmente fechado!)
    add_box("Pav_GroundHall_Floor", (pav_cx, -51.425, 0.065), (pav_len, 7.95, 0.16), mats["concrete"], parent=stadium_root, collection=col)
    # Teto encaixado dentro das paredes laterais (sem sobra branca aparente no pátio externo!)
    add_box("Pav_GroundHall_Ceiling", (pav_cx, -51.425, 3.57), (pav_len - 0.50, 7.95, 0.16), mats["concrete"], parent=stadium_root, collection=col)
    for lx_g in (28.50, 35.00, 41.50, 48.00):
        add_box(f"NoCollide_Pav_GroundHallLamp_{lx_g:.1f}", (lx_g, -51.80, 3.46), (1.40, 0.30, 0.06), mats["lamp"], parent=stadium_root, collection=col)
    add_box("NoCollide_Pav_BilheteriaHallLamp", (48.20, -54.18, 3.46), (1.60, 0.26, 0.06), mats["lamp"], parent=stadium_root, collection=col)

    # Parede divisória transversal em x = 44.95 com porta encostada à parede esquerda das bilheterias (y = -54.68..-53.48)
    div_x = pav_cx - pav_len * 0.5 + 6.0 * (pav_len / 8.0)  # 44.95 (exato entre vão 5 e vão 6)
    div_y0, div_y1 = -54.90, -47.45
    div_d_y0, div_d_y1, div_d_z1 = -54.68, -53.48, 2.34
    div_d_yc = (div_d_y0 + div_d_y1) * 0.5  # -54.08
    add_box("Pavilhao_Bilheteria_DivWall_L", (div_x, (div_y0 + div_d_y0) * 0.5, 1.82), (0.28, div_d_y0 - div_y0, 3.40), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_Bilheteria_DivWall_R", (div_x, (div_d_y1 + div_y1) * 0.5, 1.82), (0.28, div_y1 - div_d_y1, 3.40), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_Bilheteria_DivWall_Header", (div_x, div_d_yc, (div_d_z1 + 3.52) * 0.5), (0.28, div_d_y1 - div_d_y0, 3.52 - div_d_z1), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_BilheteriaDoor_FrameL", (div_x, div_d_y0 + 0.03, 1.24), (0.32, 0.06, 2.20), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_BilheteriaDoor_FrameR", (div_x, div_d_y1 - 0.03, 1.24), (0.32, 0.06, 2.20), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_BilheteriaDoor_FrameT", (div_x, div_d_yc, 2.31), (0.32, div_d_y1 - div_d_y0, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)

    # Fecha a parede sul (x = 51.46) voltada para o pátio interno do estádio com porta interativa (y = -52.05..-50.75)
    sx_wall = pav_cx + pav_len / 2.0 - 0.24  # 51.46
    # Parede longitudinal isolando a sala das bilheterias (-54.90..-53.48) do almoxarifado (-53.20..-47.45)
    add_box("Pavilhao_Bilheteria_Almox_Wall", ((div_x + sx_wall) * 0.5, -53.34, 1.82), (sx_wall - div_x, 0.28, 3.40), mats["red_brasil"], parent=stadium_root, collection=col)
    sy0, sy1 = pav_y_inner, low_y_end - 1.10  # -55.40 .. -48.58
    sd_y0, sd_y1, sd_z1 = -52.05, -50.75, 2.34
    sd_yc = (sd_y0 + sd_y1) * 0.5  # -51.40
    add_box("Pavilhao_SouthEnd_Ground_L", (sx_wall, (sy0 + sd_y0) * 0.5, colonnade_h * 0.5), (0.46, sd_y0 - sy0, colonnade_h), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_SouthEnd_Ground_R", (sx_wall, (sd_y1 + sy1) * 0.5, colonnade_h * 0.5), (0.46, sy1 - sd_y1, colonnade_h), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_SouthEnd_Ground_Header", (sx_wall, sd_yc, (sd_z1 + colonnade_h) * 0.5), (0.46, sd_y1 - sd_y0, colonnade_h - sd_z1), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_SouthPatioDoor_FrameL", (sx_wall, sd_y0 + 0.03, 1.24), (0.50, 0.06, 2.20), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_SouthPatioDoor_FrameR", (sx_wall, sd_y1 - 0.03, 1.24), (0.50, 0.06, 2.20), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_SouthPatioDoor_FrameT", (sx_wall, sd_yc, 2.31), (0.50, sd_y1 - sd_y0, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)

    # Fecha a parede norte da Central de Sócios (x = 24.94) com porta para o corredor entre Pavilhão Social e Cabines de Rádio (y = -49.25..-47.95)
    nx_wall = pav_cx - pav_len / 2.0 + 0.24  # 24.94
    ny0, ny1 = pav_y_inner, low_y_end  # -55.40 .. -47.48
    nd_y0, nd_y1, nd_z1 = -49.25, -47.95, 2.34
    nd_yc = (nd_y0 + nd_y1) * 0.5  # -48.60
    add_box("Pavilhao_NorthEnd_Ground_L", (nx_wall, (ny0 + nd_y0) * 0.5, colonnade_h * 0.5), (0.46, nd_y0 - ny0, colonnade_h), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_NorthEnd_Ground_R", (nx_wall, (nd_y1 + ny1) * 0.5, mid_z_bot * 0.5), (0.46, ny1 - nd_y1, mid_z_bot), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_NorthEnd_Ground_Header", (nx_wall, nd_yc, (nd_z1 + colonnade_h) * 0.5), (0.46, nd_y1 - nd_y0, colonnade_h - nd_z1), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pav_NorthCorridorDoor_FrameL", (nx_wall, nd_y0 + 0.03, 1.24), (0.50, 0.06, 2.20), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_NorthCorridorDoor_FrameR", (nx_wall, nd_y1 - 0.03, 1.24), (0.50, 0.06, 2.20), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pav_NorthCorridorDoor_FrameT", (nx_wall, nd_yc, 2.31), (0.50, nd_y1 - nd_y0, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)

    roof_y_back, roof_y_front = -60.20, -46.80
    roof_depth = roof_y_front - roof_y_back  # 13.40m
    roof_cy = (roof_y_back + roof_y_front) * 0.5  # -53.50
    roof_cz = 14.92
    roof_tilt_rad = math.radians(6.0)  # Inclinação real para cima em direção ao gramado (+Y)
    for i in range(num_bays + 1):
        px = pav_cx - pav_len / 2.0 + i * (pav_len / num_bays)
        # Ground-level dark-grey square colonnade column at y_stad = -59.5 (open between columns!)
        add_box(f"Pavilhao_ColPillar_{i}", (px, pav_y_outer + 0.35, colonnade_h * 0.5), (0.48, 0.54, colonnade_h), mats["apt_dark"], parent=stadium_root, collection=col, bevel=0.03)
        # Transverse dark-grey ceiling beam spanning from outer column to inner recessed wall
        add_box(f"Pavilhao_TransBeam_{i}", (px, col_cy, colonnade_h - 0.05), (0.42, col_depth, 0.52), mats["apt_dark"], parent=stadium_root, collection=col, bevel=0.02)
        # Vertical weathered concrete pilaster running smoothly up to the roof haunch (NO mid-upper horizontal belt!)
        add_box(f"Pavilhao_Pilaster_{i}", (px, -59.635, 7.86), (0.42, 0.77, 8.32), mats["concrete_weathered"], parent=stadium_root, collection=col, bevel=0.02)
        # Dark vertical downspout pipe hugging the corner between red wall (-59.825) and concrete pilaster (-60.02)
        add_cylinder(
            f"Pavilhao_DrainPipe_{i}",
            (px - 0.25, -59.88, 6.20),
            0.048,
            12.10,
            mats["apt_dark"],
            segments=10,
            parent=stadium_root,
            collection=col,
        )
        # Sculpted cantilevered concrete upper fin (mísula 45° começando em z=12.02 + topo alto + caimento sobre a cobertura!)
        fin_pts = [
            (-60.02, 12.00),
            (-61.08, 13.08),
            (-61.08, 16.20),
            (-54.20, 15.80),
            (-47.20, 15.52),
            (-47.20, 15.32),
            (-54.20, 14.48),
            (-59.35, 14.12),
            (-59.35, 12.00),
        ]
        add_yz_end_wall(f"Pavilhao_UpperFin_{i}", px, 0.40, fin_pts, mats["concrete_weathered"])
        # Cantilevered under-roof steel struts (mãos-francesas metálicas escuras sob a cobertura metálica na imagem 2!)
        for sy0, sz0, sy1, sz1, stag in (
            (-52.80, 14.35, -49.50, 15.26, "A"),
            (-50.80, 14.70, -47.25, 15.48, "B"),
        ):
            s_dy, s_dz = sy1 - sy0, sz1 - sz0
            s_len = math.hypot(s_dy, s_dz)
            s_ang = math.atan2(s_dz, s_dy)
            add_box(f"Pavilhao_RoofStrut{stag}_{i}", (px, (sy0 + sy1) * 0.5, (sz0 + sz1) * 0.5), (0.06, s_len, 0.075), mats["steel_dark"], rot_x=s_ang, parent=stadium_root, collection=col)

    # APENAS cinta do térreo (3.92) e cinta do 1º piso (7.30); SEM cinta cinza acima do 2º piso (conforme foto real 2!)
    add_box("Pavilhao_FloorBand_4.0", (pav_cx, pav_y_outer - 0.04, 3.92), (pav_len + 0.2, 0.22, 0.24), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Pavilhao_FloorBand_7.3", (pav_cx, pav_y_outer - 0.05, 7.30), (pav_len + 0.2, 0.24, 0.40), mats["concrete_weathered"], parent=stadium_root, collection=col)

    win_wall_y = pav_y_outer      # -59.80 -> face externa (-Y)
    win_wall_in_y = pav_y_outer + 0.50  # -59.30 -> face interna (+Y dentro do saguão!)
    for bay in range(num_bays):
        bx = pav_cx - pav_len / 2.0 + (bay + 0.5) * (pav_len / num_bays)
        # 1º piso acima da galeria (logo abaixo da cinta 7.30 -> z = 5.82 .. 7.10): 6 janelas nos vãos 2..7 (externo + interno!)
        if bay >= 2:
            add_pavilhao_window(f"Pavilhao_Win_F1_{bay}", (bx, win_wall_y, 6.46), 2.55, 1.28, 4, mats, parent=stadium_root, collection=col)
            add_pavilhao_window(f"Pavilhao_Win_F1_In_{bay}", (bx, win_wall_in_y, 6.46), 2.55, 1.28, 4, mats, rot_z=math.pi, parent=stadium_root, collection=col)
            ac_x = bx + (-0.65 if bay % 2 == 0 else 0.65)
            add_pavilhao_ac(f"Pavilhao_AC_F1_{bay}", (ac_x, win_wall_y, 5.08), mats, is_window_ac=(bay % 2 == 1), parent=stadium_root, collection=col)
        # 2º piso (z = 8.42 .. 9.66, abaixo da arquibancada superior z = 11.47): 8 janelas (externo + interno!)
        add_pavilhao_window(f"Pavilhao_Win_F2_{bay}", (bx, win_wall_y, 9.04), 2.55, 1.24, 4, mats, parent=stadium_root, collection=col)
        add_pavilhao_window(f"Pavilhao_Win_F2_In_{bay}", (bx, win_wall_in_y, 9.04), 2.55, 1.24, 4, mats, rot_z=math.pi, parent=stadium_root, collection=col)
        if bay >= 2:
            ac2_x = bx + (0.70 if bay % 2 == 0 else -0.70)
            add_pavilhao_ac(f"Pavilhao_AC_F2_{bay}", (ac2_x, win_wall_y, 7.98), mats, is_window_ac=False, parent=stadium_root, collection=col)
        # 3º piso / último andar: minijanelas bem baixinhas (0.52m) encostadas sob a testeira de concreto (z = 12.22 .. 12.74)!
        add_pavilhao_window(f"Pavilhao_Win_F3_{bay}", (bx, pav_y_outer + 0.02, 12.48), 2.75, 0.52, 4, mats, parent=stadium_root, collection=col)

    # Corrugated metal canopy deck tilted +6° + longitudinal dark steel purlins under overhang (imagem 2!)
    add_box("Pavilhao_RoofSlab", (pav_cx, roof_cy, roof_cz), (pav_len + 1.0, roof_depth, 0.16), mats["metal_roof"], rot_x=roof_tilt_rad, parent=stadium_root, collection=col)
    for pi, py_purlin in enumerate(np.linspace(-54.2, -47.2, 5)):
        pz_purlin = roof_cz + (py_purlin - roof_cy) * math.tan(roof_tilt_rad) - 0.11
        add_box(f"Pavilhao_RoofPurlin_{pi}", (pav_cx, float(py_purlin), pz_purlin), (pav_len + 0.8, 0.09, 0.10), mats["steel_dark"], rot_x=roof_tilt_rad, parent=stadium_root, collection=col)

    # Suporte metálico vazado elevado com fileira de 14 refletores na cobertura do Pavilhão Social (imagens 1 e 3!)
    roof_front_y = roof_y_front - 0.45
    rack_x0 = pav_cx - pav_len / 2.0 + 1.4
    rack_x1 = pav_cx + pav_len / 2.0 - 3.6
    rack_cx = (rack_x0 + rack_x1) * 0.5
    rack_len = rack_x1 - rack_x0
    rack_z_bot = roof_cz + (roof_front_y - roof_cy) * math.tan(roof_tilt_rad) + 0.08
    rack_h = 1.55
    rack_z_top = rack_z_bot + rack_h
    add_box("Pavilhao_LightRack_TopBar", (rack_cx, roof_front_y, rack_z_top), (rack_len, 0.08, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Pavilhao_LightRack_BotBar", (rack_cx, roof_front_y, rack_z_bot + 0.15), (rack_len, 0.08, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
    for pi, px in enumerate(np.linspace(rack_x0, rack_x1, 10)):
        add_box(f"Pavilhao_LightRack_Post_{pi:02d}", (float(px), roof_front_y, rack_z_bot + rack_h * 0.5), (0.06, 0.06, rack_h), mats["steel_dark"], parent=stadium_root, collection=col)
    for i, lx in enumerate(np.linspace(rack_x0 + 0.5, rack_x1 - 0.5, 14)):
        add_box(f"Pavilhao_RoofLightHousing_{i}", (float(lx), roof_front_y, rack_z_top + 0.32), (0.68, 0.24, 0.56), mats["steel_dark"], rot_x=math.radians(-16), parent=stadium_root, collection=col)
        add_box(f"Pavilhao_RoofLightGlow_{i}", (float(lx), roof_front_y + 0.14, rack_z_top + 0.30), (0.56, 0.06, 0.44), mats["lamp"], rot_x=math.radians(-16), parent=stadium_root, collection=col)

    # 5F. EXTERNAL ACCESS RAMP ALONG OUTERMOST CURB EDGE (y_stad = -59.95 .. -63.35, largura duplicada: 3.40m)
    # Termina EXATAMENTE no limite norte do Pavilhão Social (x = +24.70, SEM avançar para o vão seguinte!),
    # com patamar superior de x=+24.70..+28.00 e portão metálico de acesso direto para dentro do Pavilhão!
    ramp_land_x0 = pav_cx - pav_len / 2.0  # +24.70 (limite exato do Pavilhão Social!)
    ramp_x0, ramp_x1, ramp_z0, ramp_z1 = 50.40, 28.00, 0.14, 4.05
    ramp_y_in, ramp_y_out = -59.95, -63.35
    ramp_cy, ramp_w = (ramp_y_in + ramp_y_out) * 0.5, abs(ramp_y_in - ramp_y_out)
    ramp_dx, ramp_dz = ramp_x0 - ramp_x1, ramp_z1 - ramp_z0
    add_box("Pavilhao_Ramp_Deck", ((ramp_x0 + ramp_x1) * 0.5, ramp_cy, (ramp_z0 + ramp_z1) * 0.5 - 0.16), (math.hypot(ramp_dx, ramp_dz), ramp_w, 0.34), mats["concrete_weathered"], rot_y=math.atan2(ramp_dz, ramp_dx), parent=stadium_root, collection=col, bevel=0.03)

    # Patamar superior contido estritamente dentro do limite norte do Pavilhão (x = +24.70 .. +28.00)
    land_cx = (ramp_land_x0 + ramp_x1) * 0.5  # 26.35
    land_len = ramp_x1 - ramp_land_x0          # 3.30
    land_y_back = pav_y_outer                  # -59.80 (encontra exatamente a fachada do Pavilhão)
    land_cy = (ramp_y_out + land_y_back) * 0.5
    land_d = abs(ramp_y_out - land_y_back) + 0.25
    add_box("Pavilhao_Ramp_TopLanding", (land_cx, land_cy, ramp_z1 - 0.18), (land_len, land_d, 0.36), mats["concrete_weathered"], parent=stadium_root, collection=col, bevel=0.03)
    add_box("Pavilhao_Ramp_LandingSoffitRed", (land_cx, land_cy, ramp_z1 - 0.38), (land_len - 0.1, land_d - 0.15, 0.08), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_Ramp_NorthCornerPillar", (ramp_land_x0 + 0.26, ramp_y_out + 0.30, (ramp_z1 - 0.25) * 0.5), (0.48, 0.48, ramp_z1 - 0.25), mats["apt_dark"], parent=stadium_root, collection=col, bevel=0.03)
    for rx in (44.0, 39.5, 35.0, 30.2):
        rz = ramp_z0 + ((ramp_x0 - rx) / ramp_dx) * ramp_dz - 0.25
        add_box(f"Pavilhao_Ramp_UnderPillar_{rx}", (rx, ramp_y_out + 0.30, rz * 0.5), (0.40, 0.40, rz), mats["apt_dark"], parent=stadium_root, collection=col, bevel=0.025)

    add_sloped_railing("Pavilhao_Ramp_RailOut", (ramp_x0, ramp_y_out + 0.08, ramp_z0), (ramp_x1, ramp_y_out + 0.08, ramp_z1), mats["black"], height=1.08, post_spacing=2.0, parent=stadium_root, collection=col)
    add_sloped_railing("Pavilhao_Ramp_RailIn", (ramp_x0, ramp_y_in - 0.08, ramp_z0), (ramp_x1, ramp_y_in - 0.08, ramp_z1), mats["black"], height=1.08, post_spacing=2.0, parent=stadium_root, collection=col)
    add_sloped_railing("Pavilhao_Ramp_TopRail", (ramp_x1, ramp_y_out + 0.08, ramp_z1), (ramp_land_x0 + 0.06, ramp_y_out + 0.08, ramp_z1), mats["black"], height=1.08, post_spacing=1.6, parent=stadium_root, collection=col)
    add_sloped_railing("Pavilhao_Ramp_NorthEndRail", (ramp_land_x0 + 0.06, ramp_y_out + 0.08, ramp_z1), (ramp_land_x0 + 0.06, land_y_back, ramp_z1), mats["black"], height=1.08, post_spacing=1.0, parent=stadium_root, collection=col)
    add_box("Pavilhao_Ramp_RedMidBar", ((ramp_x0 + ramp_x1) * 0.5, ramp_y_out + 0.04, (ramp_z0 + ramp_z1) * 0.5 + 0.56), (math.hypot(ramp_dx, ramp_dz), 0.07, 0.07), mats["red_brasil"], rot_y=math.atan2(ramp_dz, ramp_dx), parent=stadium_root, collection=col)

    # PORTAL DE ACESSO PARA DENTRO DO PAVILHÃO SOCIAL no patamar no limite norte (x = +26.40, z = 4.05..6.37m!)
    # (Folha móvel do portão é criada em src/main.js como porta articulada interativa!)
    rg_y = pav_y_outer + 0.25
    add_box("Pavilhao_Ramp_GateJambL", (rg_x0 - 0.08, rg_y, ramp_z1 + rg_h * 0.5), (0.16, 0.62, rg_h), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Pavilhao_Ramp_GateJambR", (rg_x1 + 0.08, rg_y, ramp_z1 + rg_h * 0.5), (0.16, 0.62, rg_h), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Pavilhao_Ramp_GateLintel", (rg_x, rg_y, ramp_z1 + rg_h + 0.08), (rg_w + 0.32, 0.64, 0.16), mats["concrete_weathered"], parent=stadium_root, collection=col)

    # 6. ALA OESTE-NORTE (CABINES DE RÁDIO & IMPRENSA — DESLOCADA +3.2m JUNTO COM O PAVILHÃO!):
    # - Os dois módulos NÃO são ligados: vão aberto de 1.1m (+23.6 .. +24.7) do chão até o céu!
    # - Tanto a arquibancada inferior quanto o camarote/cabines terminam alinhados em x = +23.6,
    #   deixando visível no vão APENAS o muro vermelho da frente do estádio (Rua Dr. João Pessoa)!
    # - Arquibancada vermelha (15 degraus, y = -43.00 .. -52.375, até z = 6.05m) com cabines ocupando o espaço de mais 1 degrau!
    # - Cabines de rádio (y = -52.375 .. -55.40) coladas ao muro da Rua João Pessoa!
    wn_len, wn_cx = 34.4, 6.4  # x_stad in [-10.8, +23.6] -> vão livre de 1.1m até Pavilhão Social (+24.7)!
    wn_steps, wn_d, wn_h, wn_base_z = 15, 0.625, 0.40, 0.05
    wn_top_z = wn_base_z + wn_steps * wn_h  # 6.05m (15 degraus; cabines avançam ocupando o 16º degrau!)
    cab_floor_z = wn_base_z + 16 * wn_h     # 6.45m (piso/cota original das cabines mantida)
    wn_y_end = west_tiers_y0 - wn_steps * wn_d  # -52.375

    # Piso de circulação no vão livre entre o Pavilhão Social (+24.7) e o módulo das Cabines (+23.6) até o muro frontal
    add_box("West_ModuleGap_Floor", (24.15, -48.4, 0.015), (1.16, 14.0, 0.04), mats["sidewalk"], parent=stadium_root, collection=col)

    # Muro frontal escuro elevado contínuo (2.45m) alinhado em y = -41.42 (sem vão/buraco sobre a passagem subterrânea)
    add_box("WN_FrontWall", (wn_cx, west_align_y + 0.15, 1.225), (wn_len, 0.35, 2.45), mats["wall_black"], parent=stadium_root, collection=col)
    add_box("WN_FrontWall_Cap", (wn_cx, west_align_y + 0.15, 2.48), (wn_len + 0.04, 0.41, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("WN_Front_Circulation", (wn_cx, -42.23, 0.015), (wn_len, 1.62, 0.04), mats["sidewalk"], parent=stadium_root, collection=col)
    for i in range(wn_steps):
        y_pos, z_top = west_tiers_y0 - (i + 0.5) * wn_d, wn_base_z + (i + 1) * wn_h
        # Todos os degraus formam uma laje inclinada contínua (sem parede ou forro dividindo embaixo!)
        tier_z0 = wn_base_z if i == 0 else max(wn_base_z, z_top - (wn_h + 0.45))
        add_box(f"WN_Low_Tier_{i:02d}", (wn_cx, y_pos, (tier_z0 + z_top) * 0.5), (wn_len, wn_d + 0.03, z_top - tier_z0), mats["red_brasil"], parent=stadium_root, collection=col)
    for sx in (wn_cx - 7.8, wn_cx + 7.8):
        for i in range(wn_steps):
            add_box(f"WN_Low_Stair_{sx}_{i:02d}", (sx, west_tiers_y0 - (i + 0.5) * wn_d, wn_base_z + (i + 1) * wn_h + 0.025), (1.45, wn_d * 0.95, 0.05), mats["yellow_stair"], parent=stadium_root, collection=col)
    for side in (-1.0, 1.0):
        ex = wn_cx + side * (wn_len / 2.0 - 0.06)
        if side > 0.0:
            # Interrompe o guarda-corpo em y = -47.48..-48.58 (alinhado ao patamar do Pavilhão Social) para encaixe da ponte pedonal!
            br_y0, br_y1 = -47.48, -48.58
            z_br0 = wn_base_z + (west_tiers_y0 - br_y0) / (west_tiers_y0 - wn_y_end) * (wn_top_z - wn_base_z)
            z_br1 = wn_base_z + (west_tiers_y0 - br_y1) / (west_tiers_y0 - wn_y_end) * (wn_top_z - wn_base_z)
            add_sloped_railing("WN_Low_EndRail_+1_Bot", (ex, west_tiers_y0, wn_base_z), (ex, br_y0, z_br0), mats["steel_dark"], height=1.08, parent=stadium_root, collection=col)
            add_sloped_railing("WN_Low_EndRail_+1_Top", (ex, br_y1, z_br1), (ex, wn_y_end, wn_top_z), mats["steel_dark"], height=1.08, parent=stadium_root, collection=col)
        else:
            add_sloped_railing(f"WN_Low_EndRail_{side:+.0f}", (ex, west_tiers_y0, wn_base_z), (ex, wn_y_end, wn_top_z), mats["steel_dark"], height=1.08, parent=stadium_root, collection=col)

    # Pequena ponte para passagem de 1 pessoa com guarda-corpo de ferro ligando Cabines de Rádio (x=23.60) e Pavilhão Social (x=24.70)
    br_x0, br_x1 = 23.54, 24.78
    br_y0, br_y1 = -47.48, -48.58
    br_xc, br_yc = 0.5 * (br_x0 + br_x1), 0.5 * (br_y0 + br_y1)
    br_z = 3.57
    add_box("West_PavRadio_Bridge_Deck", (br_xc, br_yc, br_z - 0.055), (br_x1 - br_x0, abs(br_y0 - br_y1), 0.11), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("West_PavRadio_Bridge_BeamN", (br_xc, br_y0 - 0.035, br_z - 0.075), (br_x1 - br_x0 + 0.04, 0.07, 0.15), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("West_PavRadio_Bridge_BeamS", (br_xc, br_y1 + 0.035, br_z - 0.075), (br_x1 - br_x0 + 0.04, 0.07, 0.15), mats["steel_dark"], parent=stadium_root, collection=col)
    add_sloped_railing("West_PavRadio_Bridge_RailN", (br_x0, br_y0 - 0.04, br_z), (br_x1, br_y0 - 0.04, br_z), mats["steel_dark"], height=1.05, post_spacing=0.62, parent=stadium_root, collection=col)
    add_sloped_railing("West_PavRadio_Bridge_RailS", (br_x0, br_y1 + 0.04, br_z), (br_x1, br_y1 + 0.04, br_z), mats["steel_dark"], height=1.05, post_spacing=0.62, parent=stadium_root, collection=col)

    # CABINES DE RÁDIO & IMPRENSA: COLADAS AO MURO EM y = -55.40, MAS SEPARADAS DO PAVILHÃO (terminam em x = +23.6)!
    nwall_y = -55.4
    cab_y_back = nwall_y
    cab_y_front = wn_y_end  # -53.01
    cab_cy = (cab_y_back + cab_y_front) * 0.5  # -54.205
    cab_depth = abs(cab_y_front - cab_y_back)  # 2.39m
    cab_len, cab_cx = wn_len, wn_cx  # x_stad in [-10.8, +23.6] -> 100% SEPARADO do Pavilhão Social (+24.7)!

    # Área única contínua embaixo das arquibancadas e cabines de rádio (sem paredes, pilares ou divisões internas!):
    # laje superior sob as cabines (z = 5.95..6.45m) e fechamentos nas pontas sul/norte (parede da rua feita nos 14 vãos abaixo)
    add_box("WN_Cabins_SlabCeil", (cab_cx, cab_cy + 0.04, 6.20), (cab_len, cab_depth - 0.08, 0.50), mats["red_brasil"], parent=stadium_root, collection=col)
    uc_x0, uc_x1 = wn_cx - wn_len * 0.5, wn_cx + wn_len * 0.5  # -10.80 .. +23.60
    uc_y0, uc_y1 = -54.95, west_tiers_y0  # -54.95 (muro da rua) até -43.00 (base inclinada da arquibancada)
    uc_cy = (uc_y0 + uc_y1) * 0.5
    # Piso térreo dividido ao redor do poço de descida do túnel subterrâneo (x = 6.53..8.88, y = -48.30..-43.00)
    tun_x0, tun_x1 = 6.53, 8.88
    tun_cx, tun_w = 0.5 * (tun_x0 + tun_x1), tun_x1 - tun_x0
    tun_y_enter = -47.90
    uc_x_min, uc_x_max = cab_cx - (cab_len - 0.08) * 0.5, cab_cx + (cab_len - 0.08) * 0.5
    add_box("WN_UnderCabins_Floor_N", (0.5 * (uc_x_min + tun_x0), uc_cy, 0.065), (tun_x0 - uc_x_min, uc_y1 - uc_y0, 0.16), mats["concrete"], parent=stadium_root, collection=col)
    add_box("WN_UnderCabins_Floor_S", (0.5 * (tun_x1 + uc_x_max), uc_cy, 0.065), (uc_x_max - tun_x1, uc_y1 - uc_y0, 0.16), mats["concrete"], parent=stadium_root, collection=col)
    add_box("WN_UnderCabins_Floor_Corridor", (tun_cx, 0.5 * (uc_y0 + tun_y_enter), 0.065), (tun_w, tun_y_enter - uc_y0, 0.16), mats["red_brasil"], parent=stadium_root, collection=col)
    add_yz_end_wall(
        "WN_UnderCabins_NorthWall",
        uc_x0 + 0.14,
        0.28,
        [(uc_y0, 0.0), (uc_y1, 0.0), (uc_y1, 0.45), (wn_y_end, wn_top_z), (wn_y_end, cab_floor_z), (uc_y0, cab_floor_z)],
        mats["red_brasil"],
    )
    uc_sx = uc_x1 - 0.16  # 23.44 (face externa alinhada em x = 23.60 no corredor entre módulos)
    ud_y0, ud_y1, ud_z1 = -49.25, -47.95, 2.34  # alinhada exatamente frente a frente com Pav_NorthCorridorDoor!
    ud_yc = (ud_y0 + ud_y1) * 0.5  # -48.60
    ud_z_top0 = 0.45 + ((uc_y1 - ud_y0) / (uc_y1 - wn_y_end)) * (wn_top_z - 0.45)
    ud_z_top1 = 0.45 + ((uc_y1 - ud_y1) / (uc_y1 - wn_y_end)) * (wn_top_z - 0.45)
    add_yz_end_wall(
        "WN_UnderCabins_SouthWall_L",
        uc_sx,
        0.32,
        [(uc_y0, 0.0), (ud_y0, 0.0), (ud_y0, ud_z_top0), (wn_y_end, wn_top_z), (wn_y_end, cab_floor_z), (uc_y0, cab_floor_z)],
        mats["red_brasil"],
    )
    add_yz_end_wall(
        "WN_UnderCabins_SouthWall_Header",
        uc_sx,
        0.32,
        [(ud_y0, ud_z1), (ud_y1, ud_z1), (ud_y1, ud_z_top1), (ud_y0, ud_z_top0)],
        mats["red_brasil"],
    )
    add_yz_end_wall(
        "WN_UnderCabins_SouthWall_Front",
        uc_sx,
        0.32,
        [(ud_y1, 0.0), (uc_y1, 0.0), (uc_y1, 0.45), (ud_y1, ud_z_top1)],
        mats["red_brasil"],
    )
    add_box("WN_UnderCabinsDoor_FrameL", (uc_sx, ud_y0 + 0.03, 1.24), (0.36, 0.06, 2.20), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("WN_UnderCabinsDoor_FrameR", (uc_sx, ud_y1 - 0.03, 1.24), (0.36, 0.06, 2.20), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("WN_UnderCabinsDoor_FrameT", (uc_sx, ud_yc, 2.31), (0.36, ud_y1 - ud_y0, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)
    for uc_lx in (-9.5, -6.5, -0.5, 5.5):
        add_box(f"NoCollide_WN_UnderCabinsLamp_{uc_lx:.1f}", (uc_lx, -54.15, 5.92), (1.50, 0.30, 0.06), mats["lamp"], parent=stadium_root, collection=col)

    # Divisória em L sob as cabines: parede transversal ao lado da porta vermelha (x = 6.40, Bay 8)
    # encontrando parede longitudinal sob os degraus (y = -47.26) fechada até a parede sul (uc_sx = 23.44)
    uc_room_x0 = 6.40
    uc_room_x1 = uc_sx
    uc_room_y = -47.26
    uc_room_wt = 0.24
    add_yz_end_wall(
        "WN_UnderCabins_DoorRoom_WallW",
        uc_room_x0,
        0.26,
        [
            (uc_y0, 0.0),
            (uc_room_y + uc_room_wt * 0.5, 0.0),
            (uc_room_y + uc_room_wt * 0.5, 2.46),
            (-48.00, 2.85),
            (wn_y_end, 5.65),
            (wn_y_end, 6.00),
            (uc_y0, 6.00),
        ],
        mats["red_brasil"],
    )
    add_box(
        "WN_UnderCabins_DoorRoom_WallE",
        (0.5 * (8.88 + uc_room_x1), uc_room_y, 1.23),
        (uc_room_x1 - 8.88, uc_room_wt, 2.46),
        mats["red_brasil"],
        parent=stadium_root,
        collection=col,
    )

    # Parede divisória intermediária entre os vãos 5 e 6 (x = 12.85), fechada à esquerda sem porta
    # e com vão aberto bem à direita (y = -49.40..-47.38) até a parede longitudinal
    md_x = 12.85
    md_end_y = -49.40
    md_z_end = 2.85 + ((md_end_y - (-48.00)) / (wn_y_end - (-48.00))) * (5.65 - 2.85)
    add_yz_end_wall(
        "WN_UnderCabins_MidDiv_Wall",
        md_x,
        0.24,
        [(uc_y0, 0.0), (md_end_y, 0.0), (md_end_y, md_z_end), (wn_y_end, 5.65), (wn_y_end, 6.00), (uc_y0, 6.00)],
        mats["red_brasil"],
    )

    # Parede formando corredor junto à porta vermelha (x = 9.00) com porta de acesso no corredor interno para o túnel do gramado (y = -49.14..-47.94)
    td_y0, td_y1, td_z1 = -49.14, -47.94, 2.22
    td_yc = 0.5 * (td_y0 + td_y1)
    td_z_top0 = 2.85 + ((-48.00 - td_y0) / (-48.00 - wn_y_end)) * (5.65 - 2.85)
    td_z_top1 = 2.46 + ((uc_room_y + uc_room_wt * 0.5 - td_y1) / (uc_room_y + uc_room_wt * 0.5 - (-48.00))) * (2.85 - 2.46)
    add_yz_end_wall(
        "WN_UnderCabins_CorridorWall_Back",
        9.00,
        0.24,
        [
            (uc_y0, 0.0),
            (td_y0, 0.0),
            (td_y0, td_z_top0),
            (wn_y_end, 5.65),
            (wn_y_end, 6.00),
            (uc_y0, 6.00),
        ],
        mats["red_brasil"],
    )
    add_yz_end_wall(
        "WN_UnderCabins_CorridorWall_Header",
        9.00,
        0.24,
        [
            (td_y0, td_z1),
            (td_y1, td_z1),
            (td_y1, td_z_top1),
            (-48.00, 2.85),
            (td_y0, td_z_top0),
        ],
        mats["red_brasil"],
    )
    add_yz_end_wall(
        "WN_UnderCabins_CorridorWall_Front",
        9.00,
        0.24,
        [
            (td_y1, 0.0),
            (uc_room_y + uc_room_wt * 0.5, 0.0),
            (uc_room_y + uc_room_wt * 0.5, 2.46),
            (td_y1, td_z_top1),
        ],
        mats["red_brasil"],
    )
    add_box("WN_TunnelAccessDoor_FrameL", (9.00, td_y0 + 0.02, 1.18), (0.28, 0.04, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("WN_TunnelAccessDoor_FrameR", (9.00, td_y1 - 0.02, 1.18), (0.28, 0.04, 2.08), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("WN_TunnelAccessDoor_FrameT", (9.00, td_yc, td_z1 - 0.02), (0.28, td_y1 - td_y0, 0.04), mats["steel_dark"], parent=stadium_root, collection=col)

    # Parede separando os chuveiros do corredor interno (y = -49.40, x = 9.12..12.73) com porta vazada (x = 10.95..12.15)
    bd_x0, bd_x1, bd_z1 = 10.95, 12.15, 2.22
    bd_z_ceil = 3.27
    add_box("WN_UnderCabins_BathDiv_Shower", (0.5 * (9.12 + bd_x0), md_end_y, 0.5 * (0.145 + bd_z_ceil)), (bd_x0 - 9.12, 0.22, bd_z_ceil - 0.145), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("WN_UnderCabins_BathDiv_Side", (0.5 * (bd_x1 + 12.73), md_end_y, 0.5 * (0.145 + bd_z_ceil)), (12.73 - bd_x1, 0.22, bd_z_ceil - 0.145), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("WN_UnderCabins_BathDiv_Header", (0.5 * (bd_x0 + bd_x1), md_end_y, 0.5 * (bd_z1 + bd_z_ceil)), (bd_x1 - bd_x0 + 0.02, 0.22, bd_z_ceil - bd_z1), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("WN_UnderCabins_BathDoor_FrameL", (bd_x0 + 0.02, md_end_y, 0.5 * (0.145 + bd_z1)), (0.04, 0.26, bd_z1 - 0.145), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("WN_UnderCabins_BathDoor_FrameR", (bd_x1 - 0.02, md_end_y, 0.5 * (0.145 + bd_z1)), (0.04, 0.26, bd_z1 - 0.145), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("WN_UnderCabins_BathDoor_FrameT", (0.5 * (bd_x0 + bd_x1), md_end_y, bd_z1 - 0.02), (bd_x1 - bd_x0, 0.26, 0.04), mats["steel_dark"], parent=stadium_root, collection=col)

    # Acabamento branco + piso epóxi verde no corredor interno de acesso ao túnel (x = 9.12..12.73, y = -49.29..-47.38)
    add_box("NoCollide_WN_Corr_Floor", (0.5 * (9.12 + 12.73), 0.5 * (-49.29 + -47.38), 0.149), (12.73 - 9.12, -47.38 - (-49.29), 0.008), mats["vest_epoxy_green"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Corr_DivWhiteL", (0.5 * (9.12 + bd_x0), md_end_y + 0.125, 0.5 * (0.145 + bd_z_ceil)), (bd_x0 - 9.12, 0.03, bd_z_ceil - 0.145), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Corr_DivWhiteR", (0.5 * (bd_x1 + 12.73), md_end_y + 0.125, 0.5 * (0.145 + bd_z_ceil)), (12.73 - bd_x1, 0.03, bd_z_ceil - 0.145), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Corr_DivWhiteH", (0.5 * (bd_x0 + bd_x1), md_end_y + 0.125, 0.5 * (bd_z1 + bd_z_ceil)), (bd_x1 - bd_x0, 0.03, bd_z_ceil - bd_z1), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Corr_WallFront", (0.5 * (9.12 + 12.73), -47.395, 0.5 * (0.145 + 2.37)), (12.73 - 9.12, 0.03, 2.37 - 0.145), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_yz_end_wall("NoCollide_WN_Corr_WallW_S", 9.135, 0.03, [(-49.29, 0.145), (td_y0, 0.145), (td_y0, 3.100), (-49.29, 3.196)], mats["vest_upper_white"])
    add_yz_end_wall("NoCollide_WN_Corr_WallW_Hdr", 9.135, 0.03, [(td_y0, td_z1), (td_y1, td_z1), (td_y1, 2.37), (-48.00, 2.37), (td_y0, 3.100)], mats["vest_upper_white"])
    add_yz_end_wall("NoCollide_WN_Corr_WallW_N", 9.135, 0.03, [(td_y1, 0.145), (-47.38, 0.145), (-47.38, 2.37), (td_y1, 2.37)], mats["vest_upper_white"])

    # Banheiro de chuveiros e pia do vestiário abaixo das cabines de rádio (x = 9.12..12.73, y = -54.90..-49.51):
    # azulejo branco quadrado até z=2.22m, reboco branco acima até o teto, box rebaixado com 5 chuveiros à direita,
    # pia com espelho/saboneteira/quadro elétrico/papel toalha/lixeira ao fundo e tubulações aparentes.
    ub_x0, ub_x1 = 9.12, 12.73
    ub_y0, ub_y1 = -54.90, -49.51
    ub_z0, ub_tile_z1 = 0.145, 2.22
    ub_step_x = 10.65
    ub_sh_y1 = -49.51
    ub_uv = 0.56

    # Piso elevado em azulejo branco na área da pia/passagem + piso escuro molhado do box dos chuveiros
    add_box("NoCollide_WN_Bath_WalkFloorA", (0.5 * (ub_step_x + ub_x1), 0.5 * (ub_y0 + ub_sh_y1), 0.165), (ub_x1 - ub_step_x, ub_sh_y1 - ub_y0, 0.040), mats["vest_tile_grid"], parent=stadium_root, collection=col, uv_scale=ub_uv)
    add_box("NoCollide_WN_Bath_ShowerFloor", (0.5 * (ub_x0 + ub_step_x), 0.5 * (ub_y0 + ub_sh_y1), 0.149), (ub_step_x - ub_x0, ub_sh_y1 - ub_y0, 0.008), mats["vest_shower_floor"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_ShowerDrain", (9.42, 0.5 * (ub_y0 + ub_sh_y1), 0.154), (0.14, 4.60, 0.004), mats["aluminum"], parent=stadium_root, collection=col)

    # Revestimento interno da parede de fundo (y = -54.885) respeitando o recorte da janela do Bay 6 (x = 11.035..12.235, z = 2.34..3.06)
    ub_w0, ub_w1, ub_wz0, ub_wz1 = 11.035, 12.235, 2.34, 3.06
    add_box("NoCollide_WN_Bath_BackTile", (0.5 * (ub_x0 + ub_x1), ub_y0 + 0.015, 0.5 * (ub_z0 + ub_tile_z1)), (ub_x1 - ub_x0, 0.03, ub_tile_z1 - ub_z0), mats["vest_tile_grid"], parent=stadium_root, collection=col, uv_scale=ub_uv)
    add_box("NoCollide_WN_Bath_BackUp_Bot", (0.5 * (ub_x0 + ub_x1), ub_y0 + 0.015, 0.5 * (ub_tile_z1 + ub_wz0)), (ub_x1 - ub_x0, 0.03, ub_wz0 - ub_tile_z1), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_BackUp_Top", (0.5 * (ub_x0 + ub_x1), ub_y0 + 0.015, 0.5 * (ub_wz1 + 3.82)), (ub_x1 - ub_x0, 0.03, 3.82 - ub_wz1), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_BackUp_R", (0.5 * (ub_x0 + ub_w0), ub_y0 + 0.015, 0.5 * (ub_wz0 + ub_wz1)), (ub_w0 - ub_x0, 0.03, ub_wz1 - ub_wz0), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_BackUp_L", (0.5 * (ub_w1 + ub_x1), ub_y0 + 0.015, 0.5 * (ub_wz0 + ub_wz1)), (ub_x1 - ub_w1, 0.03, ub_wz1 - ub_wz0), mats["vest_upper_white"], parent=stadium_root, collection=col)
    # Painel basculante escuro inclinado na janela alta do banheiro
    add_box("NoCollide_WN_Bath_WinVent", (0.5 * (ub_w0 + ub_w1), ub_y0 + 0.02, 0.5 * (ub_wz0 + ub_wz1)), (0.94, 0.03, 0.64), mats["apt_dark"], rot_x=math.radians(16.0), parent=stadium_root, collection=col)

    # Revestimento interno das paredes direita (chuveiros, x=9.135), esquerda (x=12.715) e divisória oposta (y=-49.525) ao redor da porta vazada
    add_box("NoCollide_WN_Bath_RightTile", (ub_x0 + 0.015, 0.5 * (ub_y0 + ub_y1), 0.5 * (ub_z0 + ub_tile_z1)), (0.03, ub_y1 - ub_y0, ub_tile_z1 - ub_z0), mats["vest_tile_grid"], parent=stadium_root, collection=col, uv_scale=ub_uv)
    add_box("NoCollide_WN_Bath_LeftTile", (ub_x1 - 0.015, 0.5 * (ub_y0 + ub_y1), 0.5 * (ub_z0 + ub_tile_z1)), (0.03, ub_y1 - ub_y0, ub_tile_z1 - ub_z0), mats["vest_tile_grid"], parent=stadium_root, collection=col, uv_scale=ub_uv)
    add_box("NoCollide_WN_Bath_FrontTileL", (0.5 * (ub_x0 + bd_x0), ub_y1 - 0.015, 0.5 * (ub_z0 + ub_tile_z1)), (bd_x0 - ub_x0, 0.03, ub_tile_z1 - ub_z0), mats["vest_tile_grid"], parent=stadium_root, collection=col, uv_scale=ub_uv)
    add_box("NoCollide_WN_Bath_FrontTileR", (0.5 * (bd_x1 + ub_x1), ub_y1 - 0.015, 0.5 * (ub_z0 + ub_tile_z1)), (ub_x1 - bd_x1, 0.03, ub_tile_z1 - ub_z0), mats["vest_tile_grid"], parent=stadium_root, collection=col, uv_scale=ub_uv)
    add_box("NoCollide_WN_Bath_FrontUpL", (0.5 * (ub_x0 + bd_x0), ub_y1 - 0.015, 0.5 * (ub_tile_z1 + bd_z_ceil)), (bd_x0 - ub_x0, 0.03, bd_z_ceil - ub_tile_z1), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_FrontUpR", (0.5 * (bd_x1 + ub_x1), ub_y1 - 0.015, 0.5 * (ub_tile_z1 + bd_z_ceil)), (ub_x1 - bd_x1, 0.03, bd_z_ceil - ub_tile_z1), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_FrontUpH", (0.5 * (bd_x0 + bd_x1), ub_y1 - 0.015, 0.5 * (bd_z1 + bd_z_ceil)), (bd_x1 - bd_x0, 0.03, bd_z_ceil - bd_z1), mats["vest_upper_white"], parent=stadium_root, collection=col)

    # Fechamento branco lateral contínuo até o forro rebaixado (z=3.81m até y=-50.25 e caimento até z=2.37m em y=-48.00)
    add_yz_end_wall("NoCollide_WN_Bath_RightUp_All", ub_x0 + 0.015, 0.03, [(ub_y0, ub_tile_z1), (ub_y1, ub_tile_z1), (ub_y1, 3.336), (-50.25, 3.81), (ub_y0, 3.81)], mats["vest_upper_white"])
    add_yz_end_wall("NoCollide_WN_Bath_LeftUp_All", ub_x1 - 0.015, 0.03, [(ub_y0, ub_tile_z1), (ub_y1, ub_tile_z1), (ub_y1, 3.336), (-50.25, 3.81), (ub_y0, 3.81)], mats["vest_upper_white"])
    add_box("NoCollide_WN_MidDiv_Jamb", (md_x, md_end_y + 0.015, 0.5 * (0.145 + 3.27)), (0.26, 0.03, 3.27 - 0.145), mats["vest_upper_white"], parent=stadium_root, collection=col)

    # Pia de parede à esquerda-centro do fundo, espelho, saboneteira, quadro de luz, papel toalha, lixeira e canos
    ub_sink_x = 11.72
    add_box("WN_Bath_SinkTop", (ub_sink_x, ub_y0 + 0.25, 0.90), (0.68, 0.44, 0.045), mats["white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_SinkBowl", (ub_sink_x, ub_y0 + 0.24, 0.80), (0.38, 0.30, 0.16), mats["vest_wall_grey"], parent=stadium_root, collection=col)
    for bx_s in (ub_sink_x - 0.22, ub_sink_x + 0.22):
        add_box(f"NoCollide_WN_Bath_SinkBracket_{bx_s:.2f}", (bx_s, ub_y0 + 0.16, 0.78), (0.03, 0.24, 0.20), mats["steel_dark"], parent=stadium_root, collection=col)
    add_cylinder("NoCollide_WN_Bath_SinkFaucet", (ub_sink_x, ub_y0 + 0.09, 0.99), 0.015, 0.14, mats["aluminum"], 8, parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_SinkSpout", (ub_sink_x, ub_y0 + 0.15, 1.05), (0.024, 0.12, 0.024), mats["aluminum"], parent=stadium_root, collection=col)
    add_cylinder("NoCollide_WN_Bath_SinkSiphon", (ub_sink_x, ub_y0 + 0.22, 0.46), 0.022, 0.56, mats["white"], 8, parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_SinkCloth", (ub_sink_x + 0.20, ub_y0 + 0.26, 0.935), (0.18, 0.14, 0.028), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_MirrorFrame", (ub_sink_x, ub_y0 + 0.038, 1.72), (0.46, 0.018, 0.62), mats["black"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_Mirror", (ub_sink_x, ub_y0 + 0.048, 1.72), (0.42, 0.012, 0.58), mats["vest_mirror"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_SoapDisp", (11.24, ub_y0 + 0.06, 1.50), (0.11, 0.09, 0.22), mats["white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_BreakerBox", (12.38, ub_y0 + 0.065, 1.44), (0.38, 0.08, 0.42), mats["white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_BreakerRim", (12.38, ub_y0 + 0.105, 1.44), (0.32, 0.01, 0.36), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_TowelDisp", (ub_x1 - 0.08, ub_y0 + 0.42, 1.50), (0.13, 0.26, 0.32), mats["white"], parent=stadium_root, collection=col)
    add_cylinder("NoCollide_WN_Bath_TrashBin", (12.46, ub_y0 + 0.22, 0.35), 0.14, 0.34, mats["pitch_apron_green"], 10, parent=stadium_root, collection=col)

    # Tubulação aparente de PVC branco no fundo e alimentando a barra superior dos chuveiros
    add_box("NoCollide_WN_Bath_PipeBackLow", (0.5 * (ub_x0 + 12.22), ub_y0 + 0.055, 2.25), (12.22 - ub_x0, 0.045, 0.045), mats["white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_PipeBackTop", (0.5 * (ub_x0 + ub_x1), ub_y0 + 0.055, 3.16), (ub_x1 - ub_x0, 0.04, 0.04), mats["white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_PipeBackVert", (12.22, ub_y0 + 0.055, 2.66), (0.04, 0.04, 0.85), mats["white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Bath_ShowerMainPipe", (ub_x0 + 0.06, 0.5 * (ub_y0 + -49.60), 2.40), (0.045, -49.60 - ub_y0, 0.045), mats["white"], parent=stadium_root, collection=col)

    # 5 chuveiros brancos estilo ducha elétrica acima da linha de azulejos + registros cromados abaixo na parede direita
    for shi, shy in enumerate((-54.20, -53.15, -52.10, -51.05, -50.00)):
        add_cylinder(f"NoCollide_WN_Bath_Valve_{shi}", (ub_x0 + 0.065, shy, 1.12), 0.025, 0.08, mats["aluminum"], 8, rot=(0.0, math.pi * 0.5, 0.0), parent=stadium_root, collection=col)
        add_box(f"NoCollide_WN_Bath_ValveKnob_{shi}", (ub_x0 + 0.105, shy, 1.12), (0.02, 0.07, 0.022), mats["aluminum"], parent=stadium_root, collection=col)
        add_box(f"NoCollide_WN_Bath_ShowerArm_{shi}", (ub_x0 + 0.17, shy, 2.38), (0.28, 0.05, 0.04), mats["white"], parent=stadium_root, collection=col)
        add_cylinder(f"NoCollide_WN_Bath_ShowerHead_{shi}", (ub_x0 + 0.34, shy, 2.32), 0.115, 0.065, mats["white"], 12, rot=(0.0, -0.32, 0.0), parent=stadium_root, collection=col)
        add_cylinder(f"NoCollide_WN_Bath_ShowerRing_{shi}", (ub_x0 + 0.32, shy, 2.36), 0.085, 0.015, mats["red_brasil"], 12, rot=(0.0, -0.32, 0.0), parent=stadium_root, collection=col)
        add_box(f"NoCollide_WN_Bath_ShowerCord_{shi}", (ub_x0 + 0.28, shy - 0.03, 2.08), (0.008, 0.008, 0.36), mats["white"], parent=stadium_root, collection=col)

    # Vestiário principal abaixo das cabines de rádio (x = 12.97..23.28, y = -54.90..-47.38):
    # piso epóxi verde, tapete verde, paredes/teto branco, 2 alas de armários G.E. BRASIL (#10..24),
    # 2 aparelhos de ar-condicionado, 2 TVs, quadro tático, 2 mesas brancas, poltronas sob o forro e balança.
    ul_x0, ul_x1 = 12.97, 23.28
    ul_y0, ul_y1 = -54.90, -47.38
    ul_z0 = 0.145

    # Piso epóxi verde + tapete verde escuro central
    add_box("NoCollide_WN_Lock_Floor", (0.5 * (ul_x0 + ul_x1), 0.5 * (ul_y0 + ul_y1), ul_z0 + 0.004), (ul_x1 - ul_x0, ul_y1 - ul_y0, 0.008), mats["vest_epoxy_green"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Lock_FloorDoor", (0.5 * (12.73 + ul_x0), 0.5 * (md_end_y + ul_y1), ul_z0 + 0.004), (ul_x0 - 12.73, ul_y1 - md_end_y, 0.008), mats["vest_epoxy_green"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Lock_Carpet", (18.10, -50.00, ul_z0 + 0.011), (5.00, 2.70, 0.006), mats["pitch_apron_green"], parent=stadium_root, collection=col)

    # Paredes brancas internas recortadas ao redor das 4 janelas da Rua Dr. João Pessoa (Vãos 2..5) até o forro rebaixado em z=3.81m
    add_box("NoCollide_WN_Lock_BackBot", (0.5 * (ul_x0 + ul_x1), ul_y0 + 0.015, 0.5 * (ul_z0 + 2.34)), (ul_x1 - ul_x0, 0.03, 2.34 - ul_z0), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Lock_BackTop", (0.5 * (ul_x0 + ul_x1), ul_y0 + 0.015, 0.5 * (3.16 + 3.82)), (ul_x1 - ul_x0, 0.03, 3.82 - 3.16), mats["vest_upper_white"], parent=stadium_root, collection=col)
    for ul_px0, ul_px1 in ((ul_x0, 13.145), (14.705, 15.295), (16.855, 17.445), (19.005, 19.595), (21.155, ul_x1)):
        add_box(f"NoCollide_WN_Lock_BackPier_{ul_px0:.1f}", (0.5 * (ul_px0 + ul_px1), ul_y0 + 0.015, 0.5 * (2.34 + 3.16)), (ul_px1 - ul_px0, 0.03, 3.16 - 2.34), mats["vest_upper_white"], parent=stadium_root, collection=col)

    # Parede oposta sob a arquibancada (y = -47.395), fechamento branco lateral completo até o forro rebaixado (z=3.81m e caimento para z=2.37m)
    add_box("NoCollide_WN_Lock_FrontW", (0.5 * (ul_x0 + ul_x1), ul_y1 - 0.015, 0.5 * (ul_z0 + 2.37)), (ul_x1 - ul_x0, 0.03, 2.37 - ul_z0), mats["vest_upper_white"], parent=stadium_root, collection=col)
    add_yz_end_wall("NoCollide_WN_Lock_NorthWhite", ul_x0 + 0.015, 0.03, [(ul_y0, ul_z0), (md_end_y, ul_z0), (md_end_y, 3.266), (-50.25, 3.81), (ul_y0, 3.81)], mats["vest_upper_white"])
    add_yz_end_wall("NoCollide_WN_Lock_SouthWhiteL", ul_x1 - 0.015, 0.03, [(ul_y0, ul_z0), (ud_y0, ul_z0), (ud_y0, 3.17), (-50.25, 3.81), (ul_y0, 3.81)], mats["vest_upper_white"])
    add_yz_end_wall("NoCollide_WN_Lock_SouthWhiteHdr", ul_x1 - 0.015, 0.03, [(ud_y0, ud_z1), (ud_y1, ud_z1), (ud_y1, 2.37), (-48.00, 2.37), (ud_y0, 3.17)], mats["vest_upper_white"])
    add_yz_end_wall("NoCollide_WN_Lock_SouthWhiteR", ul_x1 - 0.015, 0.03, [(ud_y1, ul_z0), (ul_y1, ul_z0), (ul_y1, 2.37), (ud_y1, 2.37)], mats["vest_upper_white"])

    # Teto branco serrilhado estanque (sem brechas vermelhas!) na altura rebaixada z = 3.81m até y = -50.25 e acompanhando os degraus até z = 2.37m
    def add_serrated_pvc_ceiling(cname, x0, x1, y0, z0, y1, z1, mat_ceil, rib_pitch=0.18, rib_depth=0.026):
        bm_c = bmesh.new()
        uv_layer_c = bm_c.loops.layers.uv.new("UVMap")
        dy, dz = y1 - y0, z1 - z0
        seg_len = math.hypot(dy, dz)
        n_ribs = max(1, int(round(seg_len / rib_pitch)))
        ny_u, nz_u = -dz / seg_len, dy / seg_len
        pts_yz = []
        for ri in range(n_ribs):
            t0 = ri / float(n_ribs)
            t1 = (ri + 1) / float(n_ribs)
            ay, az = y0 + dy * t0 - ny_u * rib_depth, z0 + dz * t0 - nz_u * rib_depth
            by, bz = y0 + dy * t1, z0 + dz * t1
            pts_yz.append((ay, az))
            pts_yz.append((by, bz))
        pts_yz.append((y1 + ny_u * 0.025, z1 + nz_u * 0.025))
        pts_yz.append((y0 + ny_u * 0.025, z0 + nz_u * 0.025))
        vl = [bm_c.verts.new((x0, py, pz)) for (py, pz) in pts_yz]
        vr = [bm_c.verts.new((x1, py, pz)) for (py, pz) in pts_yz]
        f_l = bm_c.faces.new(list(reversed(vl)))
        f_r = bm_c.faces.new(vr)
        for f_end in (f_l, f_r):
            for lp in f_end.loops:
                lp[uv_layer_c].uv = (lp.vert.co.y * 0.6, lp.vert.co.z * 0.6)
        np_c = len(pts_yz)
        for k in range(np_c):
            kn = (k + 1) % np_c
            f_q = bm_c.faces.new((vl[k], vl[kn], vr[kn], vr[k]))
            for lp in f_q.loops:
                co = lp.vert.co
                lp[uv_layer_c].uv = (co.x * 0.6, (co.y + co.z) * 0.6)
        bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
        me_c = bpy.data.meshes.new(cname)
        bm_c.to_mesh(me_c)
        bm_c.free()
        obj_c = bpy.data.objects.new(cname, me_c)
        col.objects.link(obj_c)
        obj_c.data.materials.append(mat_ceil)
        obj_c.parent = stadium_root
        return obj_c

    add_serrated_pvc_ceiling("NoCollide_WN_All_CeilFlat", ub_x0, ul_x1, ul_y0, 3.81, -50.23, 3.81, mats["vest_pvc_ceil"])
    add_serrated_pvc_ceiling("NoCollide_WN_All_CeilSlope", ub_x0, ul_x1, -50.25, 3.81, -48.00, 2.37, mats["vest_pvc_ceil"])
    add_serrated_pvc_ceiling("NoCollide_WN_All_CeilFront", ub_x0, ul_x1, -48.02, 2.37, ul_y1, 2.37, mats["vest_pvc_ceil"])

    # Lâmpadas lineares suspensas por tirantes metálicos (não coladas no teto!)
    def add_suspended_lamp(ltag, lx, ly, z_lamp, z_ceil_anc, len_x=1.35):
        rod_h = max(0.08, z_ceil_anc - (z_lamp + 0.02))
        rod_z = z_lamp + 0.02 + rod_h * 0.5
        for r_off in (-len_x * 0.36, len_x * 0.36):
            add_cylinder(f"NoCollide_{ltag}_Rod_{r_off:+.2f}", (lx + r_off, ly, rod_z), 0.009, rod_h, mats["steel_dark"], 6, parent=stadium_root, collection=col)
            add_cylinder(f"NoCollide_{ltag}_Cap_{r_off:+.2f}", (lx + r_off, ly, z_ceil_anc - 0.01), 0.028, 0.02, mats["white"], 8, parent=stadium_root, collection=col)
        add_box(f"NoCollide_{ltag}_Body", (lx, ly, z_lamp), (len_x, 0.18, 0.045), mats["white"], parent=stadium_root, collection=col)
        add_box(f"NoCollide_{ltag}_LED", (lx, ly, z_lamp - 0.025), (len_x - 0.06, 0.13, 0.015), mats["vest_led"], parent=stadium_root, collection=col)

    for li_s, (slx, sly, slz, slc, sllen) in enumerate((
        (16.00, -52.10, 3.40, 3.81, 1.38),
        (20.20, -52.10, 3.40, 3.81, 1.38),
        (18.10, -49.20, 2.86, 3.138, 1.28),
        (10.92, -52.05, 3.40, 3.81, 1.28),
        (10.92, -48.65, 2.54, 2.786, 1.15),
    )):
        add_suspended_lamp(f"WN_SuspLamp_{li_s:02d}", slx, sly, slz, slc, len_x=sllen)

    # Helper para fileiras de armários G.E. BRASIL no vestiário abaixo das cabines de rádio
    def add_wn_locker_row(prefix, ox, oy, dir_x, dir_y, face_x, face_y, count, bay_w=0.94, start_num=10):
        bay_d = 0.62
        top_h = 2.18
        header_mat = mats.get("vest_locker_header", mats["red_brasil"])
        plaque_yaw = math.atan2(face_x, -face_y)
        tot_w = count * bay_w
        cx_row = ox + dir_x * (tot_w * 0.5)
        cy_row = oy + dir_y * (tot_w * 0.5)
        sx_tot = abs(dir_x) * tot_w + abs(face_x) * 0.04
        sy_tot = abs(dir_y) * tot_w + abs(face_y) * 0.04
        add_box(f"{prefix}_Back", (cx_row + face_x * 0.02, cy_row + face_y * 0.02, ul_z0 + top_h * 0.5), (max(0.04, sx_tot), max(0.04, sy_tot), top_h), mats["white"], parent=stadium_root, collection=col)
        for bi in range(count + 1):
            px_d = ox + dir_x * (bi * bay_w) + face_x * (bay_d * 0.5)
            py_d = oy + dir_y * (bi * bay_w) + face_y * (bay_d * 0.5)
            sx_div = abs(dir_x) * 0.04 + abs(face_x) * bay_d
            sy_div = abs(dir_y) * 0.04 + abs(face_y) * bay_d
            add_box(f"{prefix}_Div_{bi:02d}", (px_d, py_d, ul_z0 + top_h * 0.5), (sx_div, sy_div, top_h), mats["white"], parent=stadium_root, collection=col)
        for bi in range(count):
            bx = ox + dir_x * ((bi + 0.5) * bay_w)
            by = oy + dir_y * ((bi + 0.5) * bay_w)
            inner_w = bay_w - 0.04
            sx_bay = abs(dir_x) * inner_w + abs(face_x) * (bay_d - 0.04)
            sy_bay = abs(dir_y) * inner_w + abs(face_y) * (bay_d - 0.04)
            add_box(f"{prefix}_Bench_{bi:02d}", (bx + face_x * (bay_d * 0.5), by + face_y * (bay_d * 0.5), ul_z0 + 0.20), (sx_bay, sy_bay, 0.40), mats["white"], parent=stadium_root, collection=col)
            cush_mat = mats["black"] if (bi % 2 == 0) else mats["red_brasil"]
            add_box(f"{prefix}_Cush_{bi:02d}", (bx + face_x * (bay_d * 0.5), by + face_y * (bay_d * 0.5), ul_z0 + 0.43), (sx_bay - 0.02, sy_bay - 0.02, 0.06), cush_mat, parent=stadium_root, collection=col)
            add_box(f"{prefix}_TopBox_{bi:02d}", (bx + face_x * (bay_d * 0.5), by + face_y * (bay_d * 0.5), ul_z0 + 1.98), (sx_bay, sy_bay, 0.40), mats["white"], parent=stadium_root, collection=col)
            tile_idx = (start_num - 1 + bi) % 24
            col_t, row_t = tile_idx % 4, tile_idx // 4
            u0 = col_t / 4.0 + 0.0012
            u1 = (col_t + 1) / 4.0 - 0.0012
            v1 = 1.0 - row_t / 6.0 - 0.0018
            v0 = 1.0 - (row_t + 1) / 6.0 + 0.0018
            pl = add_plaque_box(
                f"NoCollide_{prefix}_Header_{bi:02d}",
                (bx + face_x * (bay_d + 0.012), by + face_y * (bay_d + 0.012), ul_z0 + 1.98),
                bay_w - 0.008,
                0.024,
                0.40,
                header_mat,
                parent=stadium_root,
                collection=col,
                uv_rect=(u0, u1, v0, v1),
            )
            pl.rotation_euler = Euler((0.0, 0.0, plaque_yaw), "XYZ")
            sx_rod = abs(dir_x) * inner_w + abs(face_x) * 0.03
            sy_rod = abs(dir_y) * inner_w + abs(face_y) * 0.03
            add_box(f"NoCollide_{prefix}_Rod_{bi:02d}", (bx + face_x * 0.30, by + face_y * 0.30, ul_z0 + 1.66), (sx_rod, sy_rod, 0.024), mats["aluminum"], parent=stadium_root, collection=col)

    # Ala oeste (9 armários #10..18 sob as janelas), ala sul (6 armários #19..24) e ala norte (5 armários #01..05 na divisória)
    add_wn_locker_row("WN_Lock_LockersW", 13.40, ul_y0 + 0.03, 1.0, 0.0, 0.0, 1.0, count=9, bay_w=0.96, start_num=10)
    add_wn_locker_row("WN_Lock_LockersS", ul_x1 - 0.03, ul_y0 + 0.05, 0.0, 1.0, -1.0, 0.0, count=6, bay_w=0.90, start_num=19)
    add_wn_locker_row("WN_Lock_LockersN", ul_x0 + 0.03, -54.20, 0.0, 1.0, 1.0, 0.0, count=5, bay_w=0.90, start_num=1)

    # 2 aparelhos de ar-condicionado split no alto (parede sul sobre os armários #19..21 e parede divisória norte)
    add_box("NoCollide_WN_Lock_AC_South", (ul_x1 - 0.14, -53.50, 3.22), (0.24, 1.24, 0.34), mats["white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Lock_AC_SouthVent", (ul_x1 - 0.25, -53.50, 3.12), (0.04, 1.12, 0.05), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Lock_AC_North", (ul_x0 + 0.14, -52.80, 3.22), (0.24, 1.24, 0.34), mats["white"], parent=stadium_root, collection=col)
    add_box("NoCollide_WN_Lock_AC_NorthVent", (ul_x0 + 0.25, -52.80, 3.12), (0.04, 1.12, 0.05), mats["steel_dark"], parent=stadium_root, collection=col)

    # Prateleira vermelha lateral na parede do campo (TV YouTube ampliada montada em src/main.js em x=19.20)
    add_box("NoCollide_WN_Lock_RedShelf", (21.15, ul_y1 - 0.14, 1.86), (0.54, 0.24, 0.06), mats["red_brasil"], parent=stadium_root, collection=col)

    # 2 mesas brancas quadradas de plástico no centro do vestiário
    for ti_m, (mx_t, my_t) in enumerate(((16.60, -51.70), (19.40, -51.70))):
        add_box(f"WN_Lock_Table_{ti_m}_Top", (mx_t, my_t, ul_z0 + 0.72), (0.84, 0.84, 0.045), mats["white"], parent=stadium_root, collection=col)
        for lx_s in (-0.36, 0.36):
            for ly_s in (-0.36, 0.36):
                add_box(f"WN_Lock_Table_{ti_m}_Leg_{lx_s:+.2f}_{ly_s:+.2f}", (mx_t + lx_s, my_t + ly_s, ul_z0 + 0.35), (0.055, 0.055, 0.70), mats["white"], parent=stadium_root, collection=col)

    # Balança digital junto à parede ao lado da TV (sem poltronas nem quadro cinza na parede)
    add_box("WN_Lock_Scale_Base", (17.65, ul_y1 - 0.24, ul_z0 + 0.03), (0.36, 0.36, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("WN_Lock_Scale_Post", (17.65, ul_y1 - 0.09, ul_z0 + 0.58), (0.04, 0.04, 1.06), mats["aluminum"], parent=stadium_root, collection=col)
    add_box("WN_Lock_Scale_Head", (17.65, ul_y1 - 0.14, ul_z0 + 1.12), (0.18, 0.14, 0.10), mats["white"], parent=stadium_root, collection=col)

    # Túnel subterrâneo na reta do corredor (x = 6.53..8.88) descendo sob a arquibancada/muro preto e subindo dentro da linha verde-clara (y = -40.80..-38.84)
    tun_z_bot = -2.55
    tun_y_bot0, tun_y_bot1 = -43.95, -40.80
    tun_y_exit = -38.84
    tun_wall_y1 = west_align_y + 0.325  # -41.095 (face do muro preto voltada ao campo)

    # 12 degraus descendo (y = -47.90 .. -43.95, z = +0.145 -> -2.55)
    n_tdn = 12
    tdn_dy = (tun_y_bot0 - tun_y_enter) / float(n_tdn)
    for si in range(n_tdn):
        sy0 = tun_y_enter + si * tdn_dy
        sy1 = tun_y_enter + (si + 1) * tdn_dy
        sz_t = 0.145 - ((si + 1) / float(n_tdn)) * (0.145 - tun_z_bot)
        add_box(f"WN_Tunnel_StepDown_{si:02d}", (tun_cx, 0.5 * (sy0 + sy1), sz_t - 0.18), (tun_w + 0.04, tdn_dy + 0.04, 0.36), mats["red_brasil"], parent=stadium_root, collection=col)

    # Patamar inferior plano subterrâneo passando sob a calçada e sob o muro preto (y = -43.95 .. -40.80, z = -2.55)
    add_box("WN_Tunnel_Floor", (tun_cx, 0.5 * (tun_y_bot0 + tun_y_bot1), tun_z_bot - 0.08), (tun_w + 0.54, tun_y_bot1 - tun_y_bot0 + 0.08, 0.16), mats["red_brasil"], parent=stadium_root, collection=col)

    # 11 degraus subindo imediatamente após o muro preto até o nível da linha verde-clara (y = -40.80 .. -38.84, z = -2.55 -> +0.035)
    n_tup = 11
    tup_dy = (tun_y_exit - tun_y_bot1) / float(n_tup)
    for si in range(n_tup):
        sy0 = tun_y_bot1 + si * tup_dy
        sy1 = tun_y_bot1 + (si + 1) * tup_dy
        sz_t = tun_z_bot + ((si + 1) / float(n_tup)) * (0.035 - tun_z_bot)
        add_box(f"WN_Tunnel_StepUp_{si:02d}", (tun_cx, 0.5 * (sy0 + sy1), 0.5 * (tun_z_bot - 0.16 + sz_t)), (tun_w + 0.04, tup_dy + 0.04, sz_t - (tun_z_bot - 0.16)), mats["red_brasil"], parent=stadium_root, collection=col)

    # Teto inferior fechando o trecho subterrâneo sob o degrau frontal e sob o muro preto fechado (y = -43.10 .. -41.095)
    add_box("WN_Tunnel_Ceiling", (tun_cx, 0.5 * (-43.10 + tun_wall_y1), -0.035), (tun_w + 0.52, tun_wall_y1 - (-43.10), 0.06), mats["red_brasil"], parent=stadium_root, collection=col)

    # Paredes laterais contínuas do túnel subterrâneo e muretas laterais na saída para o campo + guarda-corpos de segurança
    for tw_tag, tw_x, tw_thick in (("L", uc_room_x0, 0.26), ("R", 9.00, 0.24)):
        add_yz_end_wall(
            f"WN_Tunnel_SideWall_{tw_tag}",
            tw_x,
            tw_thick,
            [
                (tun_y_enter, tun_z_bot - 0.16),
                (tun_y_exit, tun_z_bot - 0.16),
                (tun_y_exit, 0.035),
                (tun_wall_y1, 0.00),
                (-43.00, 0.02),
                (-47.14, 2.10),
                (tun_y_enter, 2.40),
            ],
            mats["red_brasil"],
        )
        add_box(f"WN_Tunnel_ExitCurb_{tw_tag}", (tw_x, 0.5 * (tun_wall_y1 + tun_y_exit), 0.14), (tw_thick, tun_y_exit - tun_wall_y1, 0.28), mats["black"], parent=stadium_root, collection=col)
        add_sloped_railing(
            f"WN_Tunnel_ExitRail_{tw_tag}",
            (tw_x, tun_wall_y1 + 0.04, 0.28),
            (tw_x, tun_y_exit - 0.04, 0.28),
            mats["steel_dark"],
            height=0.95,
            post_spacing=1.05,
            parent=stadium_root,
            collection=col,
        )

    # Toldo de proteção em balanço sobre o túnel (sem colunas de sustentação, engastado no muro preto até a borda da linha verde-clara!)
    tcan_cx = 7.70
    tcan_y0 = tun_wall_y1 - 0.10   # -41.195 (ancorado no topo do muro preto)
    tcan_y1 = tun_y_exit + 0.04    # -38.80 (cobrindo toda a saída do túnel dentro da faixa verde-clara)
    tcan_cy = 0.5 * (tcan_y0 + tcan_y1)
    tcan_len_y = tcan_y1 - tcan_y0
    tcan_rx, tcan_rz, tcan_z0 = 1.56, 0.44, 2.02
    n_tcan = 6
    tcan_a_max = math.radians(68.0)
    for ai in range(n_tcan):
        a0 = -tcan_a_max + (2.0 * tcan_a_max * ai) / n_tcan
        a1 = -tcan_a_max + (2.0 * tcan_a_max * (ai + 1)) / n_tcan
        am = (a0 + a1) * 0.5
        seg_w = math.hypot(tcan_rx * (math.sin(a1) - math.sin(a0)), tcan_rz * (math.cos(a1) - math.cos(a0))) + 0.03
        ax = tcan_cx + tcan_rx * math.sin(am)
        az = tcan_z0 + tcan_rz * math.cos(am)
        tilt_y = math.atan2(tcan_rz * math.sin(am), tcan_rx * math.cos(am))
        add_box(f"WN_Tunnel_Canopy_Panel_{ai}", (ax, tcan_cy, az), (seg_w, tcan_len_y, 0.055), mats["apt_dark"], rot_y=tilt_y, parent=stadium_root, collection=col)
    for rtag, ry in (("Back", tun_wall_y1 + 0.03), ("Mid", tcan_cy), ("Front", tcan_y1 - 0.03)):
        for ai in range(n_tcan):
            a0 = -tcan_a_max + (2.0 * tcan_a_max * ai) / n_tcan
            a1 = -tcan_a_max + (2.0 * tcan_a_max * (ai + 1)) / n_tcan
            am = (a0 + a1) * 0.5
            seg_w = math.hypot(tcan_rx * (math.sin(a1) - math.sin(a0)), tcan_rz * (math.cos(a1) - math.cos(a0))) + 0.02
            ax = tcan_cx + tcan_rx * math.sin(am)
            az = tcan_z0 + tcan_rz * math.cos(am) - 0.045
            tilt_y = math.atan2(tcan_rz * math.sin(am), tcan_rx * math.cos(am))
            add_box(f"WN_Tunnel_Canopy_Rib_{rtag}_{ai}", (ax, ry, az), (seg_w, 0.05, 0.06), mats["steel_dark"], rot_y=tilt_y, parent=stadium_root, collection=col)
    for stag, sx_eave in (("L", tcan_cx - tcan_rx * math.sin(tcan_a_max)), ("R", tcan_cx + tcan_rx * math.sin(tcan_a_max))):
        add_box(f"WN_Tunnel_Canopy_CantBeam_{stag}", (sx_eave, tcan_cy - 0.04, tcan_z0 + tcan_rz * math.cos(tcan_a_max) - 0.04), (0.06, tcan_len_y + 0.08, 0.07), mats["steel_dark"], parent=stadium_root, collection=col)

    # Camarote / Cabine VIP + Cabines de Imprensa/Rádio em estrutura QUADRADA sem caimento (telhado plano) e interior oco caminhável!
    cab_in_z0 = cab_floor_z               # 6.45m (piso interno)
    cab_ceil_z = cab_floor_z + 2.40       # 8.85m (pé-direito interno livre 2.40m)
    cab_roof_z1 = cab_ceil_z + 0.14       # 8.99m (topo da cobertura plana)
    cab_sill_z = cab_floor_z + 0.72       # 7.17m (peitoril das janelas voltadas ao campo)
    cab_win_top_z = cab_ceil_z - 0.40     # 8.45m (altura livre de entrada 2.00m > avatar 1.78m!)
    cab_front_top_z = cab_roof_z1
    vip_x0, vip_x1 = 17.2, 23.6
    vip_cx, vip_len = (vip_x0 + vip_x1) * 0.5, vip_x1 - vip_x0
    rad_x0, rad_x1 = -10.8, 17.2
    rad_cx, rad_len = (rad_x0 + rad_x1) * 0.5, rad_x1 - rad_x0

    # Piso interno, parede traseira contínua (lado Rua Dr. João Pessoa) e paredes quadradas nas duas pontas Norte/Sul
    add_box("NoCollide_WN_Cabins_IntFloor", (cab_cx, -53.88, cab_in_z0 + 0.005), (cab_len - 0.56, 2.52, 0.012), mats["concrete"], parent=stadium_root, collection=col)
    add_box("WN_Cabins_BackWall_Out", (cab_cx, -55.33, 0.5 * (cab_in_z0 + cab_ceil_z)), (cab_len, 0.14, cab_ceil_z - cab_in_z0), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("WN_Cabins_BackWall_In", (cab_cx, -55.20, 0.5 * (cab_in_z0 + cab_ceil_z)), (cab_len - 0.56, 0.12, cab_ceil_z - cab_in_z0), mats["white"], parent=stadium_root, collection=col)
    add_box("WN_Cabins_NorthEndWall", (-10.66, cab_cy, 0.5 * (cab_in_z0 + cab_ceil_z)), (0.28, cab_depth, cab_ceil_z - cab_in_z0), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("WN_VIP_SouthEndWall", (vip_x1 - 0.14, cab_cy, 0.5 * (cab_in_z0 + cab_ceil_z)), (0.28, cab_depth, cab_ceil_z - cab_in_z0), mats["concrete"], parent=stadium_root, collection=col)

    # Parte branca / Camarote VIP (x in [17.2, 23.6]):
    # - Lado esquerdo visto do campo (x = 18.60..23.32): janela ampliada translúcida (x = 18.90..23.02) + mureta de concreto
    # - Entrada reduzida à direita (x = 17.20..18.60, 1.40m): único acesso de entrada/saída com porta à esquerda (parte branca) e porta à direita (corredor das cabines)!
    vip_win_x0, vip_win_x1 = 18.90, 23.02
    vip_div_x0, vip_div_x1 = 18.60, 18.90
    vip_in_x1 = vip_x1 - 0.28  # 23.32
    add_box("WN_VIP_LowerBand", (0.5 * (vip_div_x0 + vip_in_x1), cab_y_front - 0.12, 0.5 * (cab_in_z0 + cab_sill_z)), (vip_in_x1 - vip_div_x0, 0.24, cab_sill_z - cab_in_z0), mats["concrete"], parent=stadium_root, collection=col)
    add_box("WN_VIP_GlassWide", (0.5 * (vip_win_x0 + vip_win_x1), cab_y_front - 0.08, 0.5 * (cab_sill_z + cab_win_top_z)), (vip_win_x1 - vip_win_x0, 0.04, cab_win_top_z - cab_sill_z), mats["pitch_win_glass"], parent=stadium_root, collection=col)
    add_box("WN_VIP_Pillar_L", (23.17, cab_y_front - 0.12, 0.5 * (cab_sill_z + cab_win_top_z)), (0.30, 0.24, cab_win_top_z - cab_sill_z), mats["concrete"], parent=stadium_root, collection=col)
    add_box("WN_VIP_Pillar_Div", (0.5 * (vip_div_x0 + vip_div_x1), cab_y_front - 0.12, 0.5 * (cab_in_z0 + cab_win_top_z)), (0.30, 0.24, cab_win_top_z - cab_in_z0), mats["concrete"], parent=stadium_root, collection=col)
    add_box("WN_VIP_TopFascia", (vip_cx, cab_y_front - 0.18, 0.5 * (cab_win_top_z + cab_ceil_z)), (vip_len, 0.56, cab_ceil_z - cab_win_top_z), mats["red_brasil"], parent=stadium_root, collection=col)

    # Vestíbulo de entrada reduzido (x = 17.20..18.60) alinhado ao corredor traseiro (y = -55.14..-54.00)
    add_box("NoCollide_WN_Vestibule_Floor", (0.5 * (vip_x0 + vip_div_x0), -53.76, cab_in_z0 + 0.005), (vip_div_x0 - vip_x0, 2.76, 0.012), mats["concrete"], parent=stadium_root, collection=col)
    vd_y0, vd_y1 = -55.06, -54.00
    for vtag, vx_w in (("L", 18.68), ("R", 17.12)):
        add_box(f"WN_Vest_Wall{vtag}_Back", (vx_w, 0.5 * (-55.14 + vd_y0), 0.5 * (cab_in_z0 + cab_ceil_z)), (0.16, abs(vd_y0 - (-55.14)), cab_ceil_z - cab_in_z0), mats["white"], parent=stadium_root, collection=col)
        add_box(f"WN_Vest_Wall{vtag}_Front", (vx_w, 0.5 * (vd_y1 + -52.62), 0.5 * (cab_in_z0 + cab_ceil_z)), (0.16, abs(-52.62 - vd_y1), cab_ceil_z - cab_in_z0), mats["white"], parent=stadium_root, collection=col)
        add_box(f"WN_Vest_Wall{vtag}_Header", (vx_w, 0.5 * (vd_y0 + vd_y1), 0.5 * (cab_win_top_z + cab_ceil_z)), (0.16, vd_y1 - vd_y0 + 0.04, cab_ceil_z - cab_win_top_z), mats["white"], parent=stadium_root, collection=col)
        add_box(f"WN_Vest_DoorFrame{vtag}_L", (vx_w, vd_y0 + 0.03, 0.5 * (cab_in_z0 + cab_win_top_z)), (0.20, 0.06, cab_win_top_z - cab_in_z0), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"WN_Vest_DoorFrame{vtag}_R", (vx_w, vd_y1 - 0.03, 0.5 * (cab_in_z0 + cab_win_top_z)), (0.20, 0.06, cab_win_top_z - cab_in_z0), mats["steel_dark"], parent=stadium_root, collection=col)
        add_box(f"WN_Vest_DoorFrame{vtag}_T", (vx_w, 0.5 * (vd_y0 + vd_y1), cab_win_top_z - 0.03), (0.20, vd_y1 - vd_y0, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)

    # Ala das 10 Cabines (x = -10.52..+17.04): 4 Rádio Norte + 2 centrais de Câmeras de TV (SEM vidros) + 4 Rádio Sul,
    # separadas do corredor traseiro (y = -55.14..-54.00) por uma parede contínua com entrada individual para cada cabine!
    cab_in_x0, rad_in_x1 = -10.52, 17.04
    num_cabins = 10
    cab_bay_w = (rad_in_x1 - cab_in_x0) / num_cabins  # 2.756m por cabine
    corr_wall_y = -53.94  # espessura 0.12 -> -54.00..-53.88 (corredor -55.14..-54.00 com 1.14m livre)

    add_box("WN_Cabins_BlackLower", (0.5 * (cab_in_x0 + rad_in_x1), cab_y_front - 0.12, 0.5 * (cab_in_z0 + cab_sill_z)), (rad_in_x1 - cab_in_x0, 0.24, cab_sill_z - cab_in_z0), mats["black"], parent=stadium_root, collection=col)
    add_box("WN_Cabin_EntryPierR", (17.08, cab_y_front - 0.12, 0.5 * (cab_in_z0 + cab_win_top_z)), (0.24, 0.24, cab_win_top_z - cab_in_z0), mats["red_brasil"], parent=stadium_root, collection=col)

    for ci_c in range(num_cabins):
        bx0_c = cab_in_x0 + ci_c * cab_bay_w
        bx1_c = bx0_c + cab_bay_w
        bcx_c = 0.5 * (bx0_c + bx1_c)
        is_tv_cam = ci_c in (4, 5)  # 2 cabines centrais de câmeras de TV (x = 0.50..6.02): abertas, SEM janela/vidro!

        # Parede do corredor com porta aberta de 1.04m centrada na cabine
        cd0_c, cd1_c = bcx_c - 0.52, bcx_c + 0.52
        add_box(f"WN_Cabin_CorrWallL_{ci_c:02d}", (0.5 * (bx0_c + cd0_c), corr_wall_y, 0.5 * (cab_in_z0 + cab_ceil_z)), (cd0_c - bx0_c, 0.12, cab_ceil_z - cab_in_z0), mats["white"], parent=stadium_root, collection=col)
        add_box(f"WN_Cabin_CorrWallR_{ci_c:02d}", (0.5 * (cd1_c + bx1_c), corr_wall_y, 0.5 * (cab_in_z0 + cab_ceil_z)), (bx1_c - cd1_c, 0.12, cab_ceil_z - cab_in_z0), mats["white"], parent=stadium_root, collection=col)
        add_box(f"WN_Cabin_CorrWallH_{ci_c:02d}", (bcx_c, corr_wall_y, 0.5 * (cab_win_top_z + cab_ceil_z)), (cd1_c - cd0_c + 0.04, 0.12, cab_ceil_z - cab_win_top_z), mats["white"], parent=stadium_root, collection=col)

        if ci_c > 0:
            add_box(f"WN_Cabin_IntDiv_{ci_c:02d}", (bx0_c, 0.5 * (-53.88 + cab_y_front - 0.24), 0.5 * (cab_in_z0 + cab_ceil_z)), (0.10, abs((cab_y_front - 0.24) - (-53.88)), cab_ceil_z - cab_in_z0), mats["white"], parent=stadium_root, collection=col)
            add_box(f"WN_Cabin_Mullion_{ci_c:02d}", (bx0_c, cab_y_front - 0.12, 0.5 * (cab_sill_z + cab_win_top_z)), (0.22, 0.26, cab_win_top_z - cab_sill_z), mats["red_brasil"], parent=stadium_root, collection=col)

        if not is_tv_cam:
            # 1 janela translúcida organizada por cabine de rádio + bancada de transmissão
            add_box(f"WN_Cabins_Win_{ci_c:02d}", (bcx_c, cab_y_front - 0.08, 0.5 * (cab_sill_z + cab_win_top_z)), (cab_bay_w - 0.22, 0.04, cab_win_top_z - cab_sill_z), mats["pitch_win_glass"], parent=stadium_root, collection=col)
            add_box(f"WN_Cabins_Desk_{ci_c:02d}", (bcx_c, cab_y_front - 0.41, cab_sill_z - 0.03), (cab_bay_w - 0.14, 0.34, 0.06), mats["wood_timber"], parent=stadium_root, collection=col)
        add_box(f"NoCollide_WN_Cabins_InLED_{ci_c:02d}", (bcx_c, -53.24, cab_ceil_z - 0.02), (0.95, 0.30, 0.03), mats["vest_led"], parent=stadium_root, collection=col)

    for lx_cb in (-8.0, -2.5, 3.0, 8.5, 14.0):
        add_box(f"NoCollide_WN_Cabins_CorrLED_{lx_cb:.1f}", (lx_cb, -54.57, cab_ceil_z - 0.02), (1.30, 0.32, 0.03), mats["vest_led"], parent=stadium_root, collection=col)
    for lx_v in (17.9, 21.0):
        add_box(f"NoCollide_WN_Cabins_LED_{lx_v:.1f}", (lx_v, -53.95, cab_ceil_z - 0.02), (1.20, 0.32, 0.03), mats["vest_led"], parent=stadium_root, collection=col)
    add_box("WN_Cabins_RedRoofFascia", (rad_cx, cab_y_front - 0.18, 0.5 * (cab_win_top_z + cab_ceil_z)), (rad_len + 0.08, 0.56, cab_ceil_z - cab_win_top_z), mats["red_brasil"], parent=stadium_root, collection=col)

    # Cobertura plana horizontal (SEM caimento!) fechando o volume quadrado das cabines até a Rua Dr. João Pessoa
    add_box(
        "WN_Cabins_FlatRoof",
        (cab_cx, 0.5 * (nwall_y - 0.16 + cab_y_front + 0.22), 0.5 * (cab_ceil_z + cab_roof_z1)),
        (cab_len + 0.24, cab_depth + 0.38, cab_roof_z1 - cab_ceil_z),
        mats["metal_roof"],
        parent=stadium_root,
        collection=col,
    )
    # Torre/Cabine cinza de TV elevada sobre o telhado (visível atrás dos vãos 6-9 na foto real do Street View!)
    add_box("WN_Cabins_RoofTVBox", (5.7, cab_cy + 0.20, cab_front_top_z + 0.85), (4.2, 1.95, 1.70), mats["concrete_dark"], parent=stadium_root, collection=col)
    add_box("WN_Cabins_RoofTVGlass", (5.7, cab_cy + 1.18, cab_front_top_z + 0.90), (3.4, 0.10, 0.92), mats["glass_dark"], parent=stadium_root, collection=col)
    add_box("WN_Cabins_RoofTVCap", (5.7, cab_cy + 0.20, cab_front_top_z + 1.76), (4.45, 2.15, 0.16), mats["black"], parent=stadium_root, collection=col)
    for ant_x in (4.1, 7.3):
        add_cylinder(f"WN_Cabins_TVAntenna_{ant_x:.1f}", (ant_x, cab_cy + 0.15, cab_front_top_z + 2.65), 0.025, 1.80, mats["steel_dark"], segments=6, parent=stadium_root, collection=col)

    # Posto da Brigada Militar recuado atrás do trecho médio (-15.20 .. -10.90, y = -54.95 .. -46.25, z = 0..4.45m)
    # Interior oco caminhável com letreiro "BRIGADA MILITAR" no topo frontal (Ponto 1), porta abrível (Ponto 2) e janela lateral!
    bm_x0, bm_x1 = -15.20, -10.90
    bm_y0, bm_y1 = -54.95, -46.25
    bm_cx, bm_cy = 0.5 * (bm_x0 + bm_x1), 0.5 * (bm_y0 + bm_y1)
    bm_wt = 0.24
    bm_h = 4.45
    bm_door_x0, bm_door_x1 = -13.67, -12.43  # vão 1.24m (1.16m livre entre batentes)
    bm_door_z1 = 2.22
    bm_win_y0, bm_win_y1 = -51.20, -49.60    # janela lateral (-X, voltada ao pátio NW)
    bm_win_z0, bm_win_z1 = 1.45, 2.45

    # Piso contínuo interno + soleira da porta + laje de forro/cobertura cobrindo toda a área
    add_box("Brigada_Floor", (bm_cx, bm_cy, -0.01), (bm_x1 - bm_x0, bm_y1 - bm_y0, 0.06), mats["concrete"], parent=stadium_root, collection=col)
    add_box("Brigada_DoorThresh", (bm_cx, bm_y1 + 0.06, -0.01), (1.36, 0.24, 0.06), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Brigada_CeilSlab", (bm_cx, bm_cy, 4.37), (bm_x1 - bm_x0 - 0.04, bm_y1 - bm_y0 - 0.04, 0.14), mats["white"], parent=stadium_root, collection=col)
    add_box("WN_NorthSmallAnnex_Top", (bm_cx, -50.575, 4.52), (4.42, 8.85, 0.16), mats["metal_roof"], parent=stadium_root, collection=col)
    for bml_y in (-48.8, -52.4):
        add_box(f"NoCollide_Brigada_IntLamp_{bml_y:.1f}", (bm_cx, bml_y, 4.28), (0.34, 1.28, 0.03), mats["vest_led"], parent=stadium_root, collection=col)

    # Parede sul (-11.14..-10.90) e parede frontal (+Y) recortada ao redor da porta do Ponto 2
    add_box("Brigada_WallS", (bm_x1 - bm_wt * 0.5, bm_cy, bm_h * 0.5), (bm_wt, bm_y1 - bm_y0, bm_h), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("Brigada_WallFront_R", (0.5 * (bm_x0 + bm_door_x0), bm_y1 - bm_wt * 0.5, bm_h * 0.5), (bm_door_x0 - bm_x0, bm_wt, bm_h), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("Brigada_WallFront_L", (0.5 * (bm_door_x1 + bm_x1), bm_y1 - bm_wt * 0.5, bm_h * 0.5), (bm_x1 - bm_door_x1, bm_wt, bm_h), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("Brigada_WallFront_Top", (bm_cx, bm_y1 - bm_wt * 0.5, 0.5 * (bm_door_z1 + bm_h)), (bm_door_x1 - bm_door_x0 + 0.02, bm_wt, bm_h - bm_door_z1), mats["pink_wall"], parent=stadium_root, collection=col)
    # Batente metálico da porta frontal (folha interativa montada em src/main.js!)
    bm_fy = bm_y1 - bm_wt * 0.5
    add_box("Brigada_DoorFrameL", (bm_door_x0 + 0.02, bm_fy, 0.02 + 1.09), (0.04, bm_wt + 0.04, 2.18), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Brigada_DoorFrameR", (bm_door_x1 - 0.02, bm_fy, 0.02 + 1.09), (0.04, bm_wt + 0.04, 2.18), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Brigada_DoorFrameT", (bm_cx, bm_fy, 2.20), (bm_door_x1 - bm_door_x0, bm_wt + 0.04, 0.04), mats["steel_dark"], parent=stadium_root, collection=col)

    # Parede lateral norte (-15.20..-14.96) recortada ao redor da janela lateral vazada com grades e vidro translúcido
    bm_nx = bm_x0 + bm_wt * 0.5
    add_box("Brigada_WallN_Back", (bm_nx, 0.5 * (bm_y0 + bm_win_y0), bm_h * 0.5), (bm_wt, bm_win_y0 - bm_y0, bm_h), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("Brigada_WallN_Front", (bm_nx, 0.5 * (bm_win_y1 + bm_y1), bm_h * 0.5), (bm_wt, bm_y1 - bm_win_y1, bm_h), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("Brigada_WallN_Bot", (bm_nx, 0.5 * (bm_win_y0 + bm_win_y1), bm_win_z0 * 0.5), (bm_wt, bm_win_y1 - bm_win_y0 + 0.02, bm_win_z0), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("Brigada_WallN_Top", (bm_nx, 0.5 * (bm_win_y0 + bm_win_y1), 0.5 * (bm_win_z1 + bm_h)), (bm_wt, bm_win_y1 - bm_win_y0 + 0.02, bm_h - bm_win_z1), mats["pink_wall"], parent=stadium_root, collection=col)
    bm_wyc, bm_wzc = 0.5 * (bm_win_y0 + bm_win_y1), 0.5 * (bm_win_z0 + bm_win_z1)
    bm_ww, bm_wh = bm_win_y1 - bm_win_y0, bm_win_z1 - bm_win_z0
    add_box("Brigada_LatWin_Sill", (bm_nx, bm_wyc, bm_win_z0 + 0.025), (bm_wt + 0.06, bm_ww + 0.04, 0.05), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Brigada_LatWin_Head", (bm_nx, bm_wyc, bm_win_z1 - 0.025), (bm_wt + 0.06, bm_ww + 0.04, 0.05), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Brigada_LatWin_JambL", (bm_nx, bm_win_y0 + 0.025, bm_wzc), (bm_wt + 0.06, 0.05, bm_wh), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Brigada_LatWin_JambR", (bm_nx, bm_win_y1 - 0.025, bm_wzc), (bm_wt + 0.06, 0.05, bm_wh), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Brigada_LatWin_Glass", (bm_nx, bm_wyc, bm_wzc), (0.03, bm_ww - 0.08, bm_wh - 0.08), mats["pitch_win_glass"], parent=stadium_root, collection=col)
    for b_vi in range(1, 4):
        b_vy = bm_win_y0 + (b_vi / 4.0) * bm_ww
        add_box(f"Brigada_LatWin_VBar_{b_vi}", (bm_x0 + 0.02, b_vy, bm_wzc), (0.025, 0.025, bm_wh - 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("Brigada_LatWin_HBar", (bm_x0 + 0.02, bm_wyc, bm_wzc), (0.025, bm_ww - 0.08, 0.025), mats["steel_dark"], parent=stadium_root, collection=col)

    # Letreiro 3D "BRIGADA MILITAR" no Ponto 1 (topo da fachada frontal +Y voltada ao pátio/campo)
    add_3d_text(
        "Text_Brigada_Militar",
        "BRIGADA MILITAR",
        (bm_cx, bm_y1 + 0.03, 3.85),
        (math.pi / 2.0, 0.0, math.pi),
        0.55,
        mats["white"],
        extrude=0.035,
        space_character=1.06,
        space_word=1.18,
        target_width=3.85,
        target_height=0.58,
        font_path=r"C:\Windows\Fonts\NotoSans-CondensedBold.ttf",
        outline_mat=mats["black"],
        outline_offset=0.026,
        parent=stadium_root,
        collection=col,
    )

    # CONTINUAÇÃO DO MURO PRETO DE DIVISA DO CAMPO (x = -10.8 até conectar na Curva NW da Arquibancada Norte!)
    # Com vão aberto de 1.60m em x in [-23.0, -21.4] para a PORTA DE TELA AMARELA interativa (acesso campo <-> torcida)!
    nw_wall_x0 = wn_cx - wn_len * 0.5   # -10.8 (emenda exata no fim da WN_FrontWall!)
    nw_wall_x1 = -50.20                 # ponto de transição suave para a borda livre da NW_Curve_LowerWall
    nw_gate_x0 = -23.00                 # borda norte do vão da porta de tela amarela
    nw_gate_x1 = -21.40                 # borda sul do vão da porta de tela amarela (largura livre = 1.60m!)
    nw_wall_y = west_align_y + 0.15     # -41.27 (mesmo alinhamento exato da WN_FrontWall)
    nw_wall_h = 2.45
    for seg_tag, sx0, sx1 in (("South", nw_gate_x1, nw_wall_x0), ("North", nw_wall_x1, nw_gate_x0)):
        slen = sx1 - sx0
        scx = (sx0 + sx1) * 0.5
        add_box(f"West_NW_PitchWall_{seg_tag}", (scx, nw_wall_y, nw_wall_h * 0.5), (slen, 0.35, nw_wall_h), mats["wall_black"], parent=stadium_root, collection=col)
        add_box(f"West_NW_PitchWall_Cap_{seg_tag}", (scx, nw_wall_y, nw_wall_h + 0.03), (slen + 0.04, 0.41, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)
    for wx_p in np.arange(nw_wall_x0 - 5.5, -50.0, -6.0):
        if nw_gate_x0 - 0.6 <= float(wx_p) <= nw_gate_x1 + 0.6:
            continue
        add_box(f"West_NW_PitchWall_Pil_{wx_p:.1f}", (float(wx_p), nw_wall_y, nw_wall_h * 0.5), (0.28, 0.44, nw_wall_h + 0.02), mats["black"], parent=stadium_root, collection=col)
    # Batentes metálicos escuros nas bordas do vão da porta de tela amarela + soleira plana no chão
    add_box("West_NW_GatePostN", (nw_gate_x0 - 0.04, nw_wall_y, nw_wall_h * 0.5), (0.08, 0.38, nw_wall_h + 0.04), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("West_NW_GatePostS", (nw_gate_x1 + 0.04, nw_wall_y, nw_wall_h * 0.5), (0.08, 0.38, nw_wall_h + 0.04), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("West_NW_GateFloor", ((nw_gate_x0 + nw_gate_x1) * 0.5, nw_wall_y - 0.35, 0.015), (nw_gate_x1 - nw_gate_x0 + 0.20, 0.70, 0.04), mats["sidewalk"], parent=stadium_root, collection=col)
    # Trecho de junção contínua conectando a ponta do muro preto diretamente na NW_Curve_LowerWall (sem fresta!)
    nw_join_in = nw_arc_pt(1.0, -0.45)
    nw_join_out = nw_arc_pt(1.0, 0.10)
    add_quad_prism(
        "West_NW_PitchWall_Join",
        (nw_wall_x1 + 0.05, nw_wall_y + 0.175),
        nw_join_in,
        nw_join_out,
        (nw_wall_x1 + 0.05, nw_wall_y - 0.175),
        0.0,
        nw_wall_h,
        mats["wall_black"],
        parent=stadium_root,
        collection=col,
    )
    add_quad_prism(
        "West_NW_PitchWall_JoinCap",
        (nw_wall_x1 + 0.05, nw_wall_y + 0.205),
        nw_arc_pt(1.0, -0.48),
        nw_arc_pt(1.0, 0.13),
        (nw_wall_x1 + 0.05, nw_wall_y - 0.205),
        nw_wall_h,
        nw_wall_h + 0.06,
        mats["steel_dark"],
        parent=stadium_root,
        collection=col,
    )

    # FACHADA EXTERNA REAL NA RUA DR. JOÃO PESSOA (STREET VIEW FIEL DO PAVILHÃO SOCIAL ATÉ STUDIO XAVANTE!):
    # A) Parede conectora recuada entre Pavilhão Social (+24.70) e Vão 1 (+23.60), mantendo corredor interno livre em y >= -54.90!
    add_box("West_Pav_ConnectorWall", (24.15, -55.15, 2.75), (1.16, 0.36, 5.50), mats["pink_wall"], parent=stadium_root, collection=col)

    # B) Parede alta de 16 vãos das Cabines de Rádio (x = +23.60 -> -10.80, h = 6.32m + testeira/telhado 6.68m -> 2.15m por quadrante!),
    # com 17 pilastras pretas verticais, cano laranja contínuo (com descida vertical no vão 16), janelas gradeadas vazadas, portas e ACs!
    tall_wall_h = 6.32
    tall_bay_w = cab_len / 16.0  # 2.15m por quadrante (16 vãos exatos conforme fotos reais do Street View!)
    wy_wall_c = nwall_y + 0.25   # -55.15 (0.50m espessura: -55.40 .. -54.90)

    def add_street_barred_win(wtag, wcx, ww, wz0, wz1, with_bars=True):
        wzc = (wz0 + wz1) * 0.5
        wh = wz1 - wz0
        ft = 0.055
        frame_m = mats["rust_steel"]
        add_box(f"{wtag}_Sill", (wcx, wy_wall_c, wz0 + ft * 0.5), (ww + 0.04, 0.54, ft), frame_m, parent=stadium_root, collection=col)
        add_box(f"{wtag}_Head", (wcx, wy_wall_c, wz1 - ft * 0.5), (ww + 0.04, 0.54, ft), frame_m, parent=stadium_root, collection=col)
        add_box(f"{wtag}_JambL", (wcx - ww * 0.5 + ft * 0.5, wy_wall_c, wzc), (ft, 0.54, wh - ft * 1.6), frame_m, parent=stadium_root, collection=col)
        add_box(f"{wtag}_JambR", (wcx + ww * 0.5 - ft * 0.5, wy_wall_c, wzc), (ft, 0.54, wh - ft * 1.6), frame_m, parent=stadium_root, collection=col)
        add_box(f"{wtag}_Glass", (wcx, wy_wall_c, wzc), (max(0.1, ww - ft * 2.0), 0.03, max(0.1, wh - ft * 2.0)), mats["pitch_win_glass"], parent=stadium_root, collection=col)
        if with_bars:
            for r_frac in (0.33, 0.67):
                add_box(f"{wtag}_HBar_{r_frac:.2f}", (wcx, nwall_y + 0.02, wz0 + wh * r_frac), (ww - ft * 1.6, 0.025, 0.022), mats["steel_dark"], parent=stadium_root, collection=col)
            n_vbars = max(2, int(round(ww / 0.40)) - 1)
            for vi in range(1, n_vbars + 1):
                vx = wcx - ww * 0.5 + (vi / (n_vbars + 1)) * ww
                add_box(f"{wtag}_VBar_{vi}", (vx, nwall_y + 0.02, wzc), (0.022, 0.025, wh - ft * 1.6), mats["steel_dark"], parent=stadium_root, collection=col)

    def add_street_ac(ac_tag, ac_x, ac_z):
        add_box(f"{ac_tag}_Body", (ac_x, nwall_y - 0.16, ac_z), (0.64, 0.34, 0.44), mats["white"], parent=stadium_root, collection=col)
        add_box(f"{ac_tag}_Fan", (ac_x - 0.08, nwall_y - 0.34, ac_z), (0.32, 0.03, 0.32), mats["apt_dark"], parent=stadium_root, collection=col)

    # Especificação fiel dos 16 quadrantes reais (Bay 1 = próximo ao Pavilhão Social em x=+23.60 -> Bay 16 = x=-10.80)
    tall_bays_spec = {
        0: {"ac": (0.42, 3.68)},
        1: {"wins": [(0.0, 1.56, 2.34, 3.16, True)]},
        2: {"wins": [(0.0, 1.56, 2.34, 3.16, True)]},
        3: {"wins": [(0.0, 1.56, 2.34, 3.16, True)]},
        4: {"wins": [(0.0, 1.56, 2.34, 3.16, True)], "ac": (0.38, 3.70)},
        5: {"wins": [(-0.14, 1.20, 2.34, 3.06, True)]},
        6: {},
        7: {"red_door": (-0.315, 1.12, 2.12), "wins": [(0.44, 0.68, 2.34, 3.02, True)]},
        8: {"ac": (-0.36, 3.45)},
        9: {"vents": [(-0.44, 0.36, 5.45, 5.83, False)]},
        10: {"wins": [(0.0, 1.54, 2.34, 3.16, True)]},
        11: {"wins": [(0.0, 1.54, 2.34, 3.16, True)]},
        12: {"vents": [(-0.26, 0.34, 1.48, 1.84, False), (0.26, 0.34, 1.48, 1.84, False)], "ac": (0.38, 2.76)},
        13: {"wins": [(0.0, 1.44, 2.34, 3.12, True)], "ac": (0.40, 3.62)},
        14: {"wins": [(0.08, 1.16, 2.34, 3.02, True)]},
        15: {"wins": [(-0.04, 1.50, 2.34, 3.14, True)], "black_door": (-0.12, 1.12, 2.12)},
    }

    for k in range(16):
        bx_r = uc_x1 - k * tall_bay_w
        bx_l = uc_x1 - (k + 1) * tall_bay_w
        bcx = (bx_l + bx_r) * 0.5
        spec = tall_bays_spec[k]

        # Vão real recortado para porta de acesso à área interna abaixo das arquibancadas (Vão 8 e Vão 16)
        door_spec = spec.get("red_door") or spec.get("black_door")
        z_upper_start = 0.0
        if door_spec:
            d_off, d_w, d_h = door_spec
            d_cx = bcx + d_off
            dx0, dx1 = d_cx - d_w * 0.5, d_cx + d_w * 0.5
            z_upper_start = d_h
            if dx0 - bx_l > 0.02:
                add_box(f"West_TallBay_{k + 1:02d}_DoorPierL", ((bx_l + dx0) * 0.5, wy_wall_c, d_h * 0.5), (dx0 - bx_l, 0.50, d_h), mats["pink_wall"], parent=stadium_root, collection=col)
            if bx_r - dx1 > 0.02:
                add_box(f"West_TallBay_{k + 1:02d}_DoorPierR", ((dx1 + bx_r) * 0.5, wy_wall_c, d_h * 0.5), (bx_r - dx1, 0.50, d_h), mats["pink_wall"], parent=stadium_root, collection=col)
            # Soleira contínua ligando a calçada externa ao piso interno abaixo das arquibancadas
            add_box(f"West_TallBay_{k + 1:02d}_DoorThreshold", (d_cx, wy_wall_c, 0.068), (d_w + 0.10, 0.58, 0.16), mats["concrete_weathered"], parent=stadium_root, collection=col)

        cuts = list(spec.get("wins", [])) + list(spec.get("vents", []))
        if not cuts:
            add_box(f"West_TallBay_{k + 1:02d}", (bcx, wy_wall_c, (z_upper_start + tall_wall_h) * 0.5), (tall_bay_w, 0.50, tall_wall_h - z_upper_start), mats["pink_wall"], parent=stadium_root, collection=col)
        else:
            # Recorta vãos reais na altura das janelas/respiros (cada abertura atravessa toda a parede)
            z0_cut = min(c[2] for c in cuts)
            z1_cut = max(c[3] for c in cuts)
            if z0_cut > z_upper_start + 0.01:
                add_box(f"West_TallBay_{k + 1:02d}_Bot", (bcx, wy_wall_c, (z_upper_start + z0_cut) * 0.5), (tall_bay_w, 0.50, z0_cut - z_upper_start), mats["pink_wall"], parent=stadium_root, collection=col)
            add_box(f"West_TallBay_{k + 1:02d}_Top", (bcx, wy_wall_c, (z1_cut + tall_wall_h) * 0.5), (tall_bay_w, 0.50, tall_wall_h - z1_cut), mats["pink_wall"], parent=stadium_root, collection=col)
            cuts_sorted = sorted([(bcx + c[0] - c[1] * 0.5, bcx + c[0] + c[1] * 0.5, c[2], c[3], c[4]) for c in cuts], key=lambda item: item[0])
            x_cur = bx_l
            for ci, (cx0, cx1, cz0, cz1, has_bars) in enumerate(cuts_sorted):
                if cx0 - x_cur > 0.02:
                    add_box(f"West_TallBay_{k + 1:02d}_Pier_{ci}", ((x_cur + cx0) * 0.5, wy_wall_c, (z0_cut + z1_cut) * 0.5), (cx0 - x_cur, 0.50, z1_cut - z0_cut), mats["pink_wall"], parent=stadium_root, collection=col)
                if cz0 > z0_cut + 0.01:
                    add_box(f"West_TallBay_{k + 1:02d}_SubBot_{ci}", ((cx0 + cx1) * 0.5, wy_wall_c, (z0_cut + cz0) * 0.5), (cx1 - cx0, 0.50, cz0 - z0_cut), mats["pink_wall"], parent=stadium_root, collection=col)
                if cz1 < z1_cut - 0.01:
                    add_box(f"West_TallBay_{k + 1:02d}_SubTop_{ci}", ((cx0 + cx1) * 0.5, wy_wall_c, (cz1 + z1_cut) * 0.5), (cx1 - cx0, 0.50, z1_cut - cz1), mats["pink_wall"], parent=stadium_root, collection=col)
                add_street_barred_win(f"West_HighWin_{k + 1:02d}_{ci}", (cx0 + cx1) * 0.5, cx1 - cx0, cz0, cz1, with_bars=has_bars)
                x_cur = cx1
            if bx_r - x_cur > 0.02:
                add_box(f"West_TallBay_{k + 1:02d}_PierEnd", ((x_cur + bx_r) * 0.5, wy_wall_c, (z0_cut + z1_cut) * 0.5), (bx_r - x_cur, 0.50, z1_cut - z0_cut), mats["pink_wall"], parent=stadium_root, collection=col)

        if spec.get("red_door"):
            # Batente real vazado da porta vermelha (Vão 8) + marquise escura + degrau na calçada (folha animada criada em src/main.js!)
            rd_off, rd_w, rd_h = spec["red_door"]
            rd_cx = bcx + rd_off
            ft_d = 0.045
            add_box("West_Bay8_RedDoorStep", (rd_cx, nwall_y - 0.14, 0.078), (rd_w + 0.14, 0.28, 0.16), mats["concrete_weathered"], parent=stadium_root, collection=col)
            add_box("West_Bay8_RedDoorFrameL", (rd_cx - rd_w * 0.5 - ft_d * 0.5, wy_wall_c, 0.14 + (rd_h - 0.10) * 0.5), (ft_d, 0.54, rd_h - 0.10), mats["steel_dark"], parent=stadium_root, collection=col)
            add_box("West_Bay8_RedDoorFrameR", (rd_cx + rd_w * 0.5 + ft_d * 0.5, wy_wall_c, 0.14 + (rd_h - 0.10) * 0.5), (ft_d, 0.54, rd_h - 0.10), mats["steel_dark"], parent=stadium_root, collection=col)
            add_box("West_Bay8_RedDoorFrameT", (rd_cx, wy_wall_c, rd_h + 0.022), (rd_w + ft_d * 2.0, 0.54, ft_d), mats["steel_dark"], parent=stadium_root, collection=col)
            add_box("West_Bay8_RedDoorCanopy", (rd_cx, nwall_y - 0.18, 2.165), (rd_w + 0.14, 0.36, 0.05), mats["apt_dark"], parent=stadium_root, collection=col)
        if spec.get("black_door"):
            # Batente real vazado da porta preta (Vão 16) abaixo da janela gradeada e ao lado do cotovelo vertical do cano (folha animada criada em src/main.js!)
            bd_off, bd_w, bd_h = spec["black_door"]
            bd_cx = bcx + bd_off
            ft_d = 0.045
            add_box("West_Bay16_BlackDoorFrameL", (bd_cx - bd_w * 0.5 - ft_d * 0.5, wy_wall_c, 0.14 + (bd_h - 0.10) * 0.5), (ft_d, 0.54, bd_h - 0.10), mats["steel_dark"], parent=stadium_root, collection=col)
            add_box("West_Bay16_BlackDoorFrameR", (bd_cx + bd_w * 0.5 + ft_d * 0.5, wy_wall_c, 0.14 + (bd_h - 0.10) * 0.5), (ft_d, 0.54, bd_h - 0.10), mats["steel_dark"], parent=stadium_root, collection=col)
            add_box("West_Bay16_BlackDoorFrameT", (bd_cx, wy_wall_c, bd_h + 0.022), (bd_w + ft_d * 2.0, 0.54, ft_d), mats["steel_dark"], parent=stadium_root, collection=col)
        if "ac" in spec:
            add_street_ac(f"West_AC_{k + 1:02d}", bcx + spec["ac"][0], spec["ac"][1])

    # 17 pilastras pretas verticais em toda a altura da parede (z = 0..6.32m) + testeira escura superior
    for p_i in range(17):
        px_p = uc_x1 - p_i * tall_bay_w
        add_box(f"West_BlackPilaster_{p_i:02d}", (px_p, nwall_y - 0.04, tall_wall_h * 0.5), (0.30, 0.16, tall_wall_h), mats["apt_dark"], parent=stadium_root, collection=col)
    add_box("West_TallWall_TopFascia", (cab_cx, nwall_y + 0.01, tall_wall_h + 0.16), (cab_len + 0.24, 0.28, 0.32), mats["rust_steel"], parent=stadium_root, collection=col)

    # Cano horizontal laranja-ferrugem contínuo (da entrada do Pavilhão Social em x=+24.75 até cotovelo vertical no Vão 16)
    pipe_x0 = uc_x0 + 1.65  # -9.15 (lado direito da porta preta do Vão 16)
    pipe_x1 = 24.75
    add_box("West_RedWall_Pipe", ((pipe_x0 + pipe_x1) * 0.5, nwall_y - 0.07, 2.24), (pipe_x1 - pipe_x0, 0.08, 0.08), mats["rust_steel"], parent=stadium_root, collection=col)
    add_box("West_RedWall_PipeDrop", (pipe_x0, nwall_y - 0.07, 1.12), (0.08, 0.08, 2.28), mats["rust_steel"], parent=stadium_root, collection=col)

    # C) Trecho do anexo médio (LB1-LB2: -10.80 .. -15.20, h = 4.45m) + degrau de transição (LB3: -15.20 .. -17.10, h = 3.35m)
    add_box("West_AnnexWall_Med", (-13.00, wy_wall_c, 2.225), (4.40, 0.50, 4.45), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("West_AnnexWall_MedRoofCap", (-13.00, nwall_y + 0.22, 4.50), (4.50, 0.60, 0.10), mats["metal_roof"], parent=stadium_root, collection=col)
    add_box("West_AnnexWall_MedPil", (-13.00, nwall_y - 0.03, 1.45), (0.28, 0.14, 2.90), mats["apt_dark"], parent=stadium_root, collection=col)

    add_box("West_AnnexWall_Step", (-16.15, wy_wall_c, 1.675), (1.90, 0.50, 3.35), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("West_AnnexWall_StepCoping", (-16.15, nwall_y + 0.25, 3.39), (1.96, 0.56, 0.08), mats["rust_steel"], parent=stadium_root, collection=col)
    add_box("West_AnnexWall_StepPil", (-15.20, nwall_y - 0.03, 1.22), (0.28, 0.14, 2.44), mats["apt_dark"], parent=stadium_root, collection=col)

    # D) Muro baixo rosa-avermelhado (LB4..LB16: -17.10 .. -43.50, h = 3.00m) com pilastras pretas curtas, porta dupla metálica (LB9) e portão gradeado (LB13)!
    low_wall_h = 3.00
    # Trecho 1 (LB4..LB8: -17.10 .. -27.25)
    add_box("West_LowWall_Sec1", (-22.175, wy_wall_c, low_wall_h * 0.5), (10.15, 0.50, low_wall_h), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("West_LowWall_Sec1Coping", (-22.175, nwall_y + 0.25, low_wall_h + 0.035), (10.21, 0.56, 0.07), mats["rust_steel"], parent=stadium_root, collection=col)
    for lpx in (-17.10, -19.13, -21.16, -23.19, -25.22):
        add_box(f"West_LowWall_Pil_{lpx:.1f}", (lpx, nwall_y - 0.03, 1.18), (0.26, 0.14, 2.36), mats["apt_dark"], parent=stadium_root, collection=col)
    add_box("West_LowWall_CurbBox", (-20.45, nwall_y - 0.18, 0.26), (0.76, 0.34, 0.52), mats["pink_wall"], parent=stadium_root, collection=col)
    for vx_l in (-21.80, -22.22, -22.64):
        add_box(f"West_LowWall_Vent_{vx_l:.2f}", (vx_l, nwall_y - 0.02, 1.92), (0.28, 0.06, 0.28), mats["apt_dark"], parent=stadium_root, collection=col)

    # Porta metálica preta menor (LB9: -27.25 .. -29.35) flanqueada por pilastras pretas altas (folha articulada em src/main.js!)
    add_box("West_LowWall_SvcDoorPilL", (-27.25, nwall_y - 0.03, 1.46), (0.30, 0.16, 2.92), mats["apt_dark"], parent=stadium_root, collection=col)
    add_box("West_LowWall_SvcDoorPilR", (-29.35, nwall_y - 0.03, 1.46), (0.30, 0.16, 2.92), mats["apt_dark"], parent=stadium_root, collection=col)
    add_box("West_LowWall_SvcDoorHeader", (-28.30, wy_wall_c, 2.72), (2.10, 0.50, 0.56), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("West_LowWall_SvcDoorCoping", (-28.30, nwall_y + 0.25, low_wall_h + 0.035), (2.10, 0.56, 0.07), mats["rust_steel"], parent=stadium_root, collection=col)
    add_box("West_LowWall_SvcDoorFrameL", (-29.18, nwall_y + 0.10, 1.30), (0.045, 0.24, 2.32), mats["black"], parent=stadium_root, collection=col)
    add_box("West_LowWall_SvcDoorFrameR", (-27.42, nwall_y + 0.10, 1.30), (0.045, 0.24, 2.32), mats["black"], parent=stadium_root, collection=col)
    add_box("West_LowWall_SvcDoorFrameT", (-28.30, nwall_y + 0.10, 2.43), (1.80, 0.24, 0.045), mats["black"], parent=stadium_root, collection=col)
    add_box("West_LowWall_SvcDoorThreshold", (-28.30, wy_wall_c, 0.068), (1.84, 0.68, 0.16), mats["concrete_weathered"], parent=stadium_root, collection=col)

    # Trecho 2 (da porta menor em -29.35 até o portão vazado ampliado em -47.96)
    add_box("West_LowWall_Sec2", (-38.655, wy_wall_c, low_wall_h * 0.5), (18.61, 0.50, low_wall_h), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("West_LowWall_Sec2Coping", (-38.655, nwall_y + 0.25, low_wall_h + 0.035), (18.67, 0.56, 0.07), mats["rust_steel"], parent=stadium_root, collection=col)
    for lpx in (-31.418, -33.486, -35.553, -37.621, -39.689, -41.757, -43.824, -45.892):
        add_box(f"West_LowWall_Pil_{lpx:.1f}", (lpx, nwall_y - 0.03, 1.18), (0.26, 0.14, 2.36), mats["apt_dark"], parent=stadium_root, collection=col)

    # Vão ampliado do portão vazado de grades pretas (-52.36 .. -47.96, 4.40m entre pilares / 4.08m vão livre): folhas duplas criadas em src/main.js!
    bg_x0, bg_x1 = -52.36, -47.96
    bg_cx = (bg_x0 + bg_x1) * 0.5
    add_box("West_BarGate_PilR", (bg_x1, nwall_y - 0.03, 1.48), (0.30, 0.16, 2.96), mats["apt_dark"], parent=stadium_root, collection=col)
    add_box("West_BarGate_PilL", (bg_x0, nwall_y - 0.03, 1.48), (0.30, 0.16, 2.96), mats["apt_dark"], parent=stadium_root, collection=col)
    add_box("West_BarGate_Threshold", (bg_cx, nwall_y + 0.05, 0.068), (4.36, 0.72, 0.16), mats["concrete_weathered"], parent=stadium_root, collection=col)

    # Trecho 3 contínuo do portão vazado (-52.36) até o segundo portão preto em x = -58.90
    add_box("West_LowWall_Sec3", (-55.63, wy_wall_c, low_wall_h * 0.5), (6.54, 0.50, low_wall_h), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("West_LowWall_Sec3Coping", (-55.63, nwall_y + 0.25, low_wall_h + 0.035), (6.60, 0.56, 0.07), mats["rust_steel"], parent=stadium_root, collection=col)
    for lpx in (-54.54, -56.72):
        add_box(f"West_LowWall_Pil_{lpx:.1f}", (lpx, nwall_y - 0.03, 1.18), (0.26, 0.14, 2.36), mats["apt_dark"], parent=stadium_root, collection=col)

    # Vãos reais dos dois portões metálicos pretos colados ao prédio Studio Xavante (início da área em x = -71.80 .. -58.90) + pilar "7"!
    # (Folhas articuladas que abrem para fora são criadas em src/main.js!)
    add_box("NW_Gate_MidPillar", (-65.35, nwall_y + 0.10, 1.65), (0.85, 0.55, 3.30), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_3d_text("NW_Gate_House7", "7", (-65.35, nwall_y - 0.19, 2.55), (math.pi / 2.0, 0.0, 0.0), 0.42, mats["white"], extrude=0.03, parent=stadium_root, collection=col)
    for g_tag, gx0, gx1 in (("North", -71.80, -65.78), ("South", -64.92, -58.90)):
        gcx = (gx0 + gx1) * 0.5
        add_box(f"NW_Gate_{g_tag}_PostL", (gx0 + 0.03, nwall_y + 0.10, 1.54), (0.06, 0.20, 3.08), mats["black"], parent=stadium_root, collection=col)
        add_box(f"NW_Gate_{g_tag}_PostR", (gx1 - 0.03, nwall_y + 0.10, 1.54), (0.06, 0.20, 3.08), mats["black"], parent=stadium_root, collection=col)
        add_box(f"NW_Gate_{g_tag}_Threshold", (gcx, nwall_y + 0.05, 0.068), ((gx1 - gx0) + 0.06, 0.72, 0.16), mats["concrete_weathered"], parent=stadium_root, collection=col)

    # Pátio interno Noroeste (áreas 1 e 2) no mesmo chão dirt_lot da área da arquibancada da Av. Juscelino
    add_polygon_prism("NW_Courtyard_DirtLot_1", [(-71.80, -55.40), (-10.80, -55.40), (-10.80, -41.27), (-71.80, -41.27)], -0.18, -0.04, mats["dirt_lot"], parent=stadium_root, collection=col)
    add_polygon_prism("NW_Courtyard_DirtLot_2", [(-71.80, -41.27), (-52.50, -41.27), (-52.50, -39.00), (-71.80, -39.00)], -0.18, -0.04, mats["dirt_lot"], parent=stadium_root, collection=col)
    add_polygon_prism("NW_Courtyard_DirtLot_3", [(-71.80, -39.00), (-58.00, -39.00), (-55.19, -36.95), (-55.46, -36.38), (-56.50, -31.50), (-71.80, -31.50)], -0.18, -0.04, mats["dirt_lot"], parent=stadium_root, collection=col)

    # Bancos de reservas divididos à esquerda e à direita da saída do túnel subterrâneo (x = 6.27..9.12)!
    arch_cy = west_align_y + 1.14
    arch_r = 0.92
    n_arch = 5
    for dtag, dug_cx, dug_len in (("Dugout_North", 0.20, 11.40), ("Dugout_South", 14.00, 9.00)):
        add_box(f"{dtag}_Back", (dug_cx, west_align_y + 0.42, 1.00), (dug_len - 0.4, 0.16, 1.90), mats["black"], parent=stadium_root, collection=col)
        add_box(f"{dtag}_Bench", (dug_cx, west_align_y + 0.92, 0.55), (dug_len - 1.2, 0.55, 0.16), mats["red_brasil"], parent=stadium_root, collection=col)
        for ai in range(n_arch):
            a0 = math.radians(-68.0 + (136.0 * ai) / n_arch)
            a1 = math.radians(-68.0 + (136.0 * (ai + 1)) / n_arch)
            am = (a0 + a1) * 0.5
            seg_w = 2.0 * arch_r * math.sin((a1 - a0) * 0.5) + 0.04
            ay = arch_cy + arch_r * math.sin(am)
            az = 1.72 + arch_r * math.cos(am) * 0.62
            tilt_x = math.atan2(math.sin(am) * 0.62, math.cos(am))
            add_box(f"{dtag}_ArchRoof_{ai}", (dug_cx, ay, az), (dug_len, seg_w, 0.07), mats["apt_dark"], rot_x=-tilt_x, parent=stadium_root, collection=col)
        n_posts = 4 if dug_len < 10.5 else 5
        for px_d in np.linspace(dug_cx - dug_len * 0.47, dug_cx + dug_len * 0.47, n_posts):
            add_box(f"{dtag}_PostF_{px_d:.1f}", (float(px_d), arch_cy + arch_r * math.sin(math.radians(65.0)), 0.98), (0.06, 0.06, 1.96), mats["steel_dark"], parent=stadium_root, collection=col)

    # 7. 3 TORRES DE ILUMINAÇÃO (2 postes tubulares maciços c/ 16 refletores individuais na Av. JK + 1 torre treliçada NW)
    build_juscelino_floodlight_mast("Floodlight_NE", -24.0, 57.5, 30.0, 0.0, mats, parent_root=stadium_root, collection=col)
    build_juscelino_floodlight_mast("Floodlight_SE", 30.0, 57.5, 30.0, 0.0, mats, parent_root=stadium_root, collection=col)
    build_floodlight_mast("Floodlight_NW", -33.0, -53.0, 31.0, math.radians(180), mats["truss_steel"], mats, parent_root=stadium_root, collection=col)

    # 8. REAL STREET-VIEW TERRAIN, STREETS, CANAL, BUILDINGS, VEHICLES & PEOPLE
    build_terrain_and_canal(mats, col)
    build_bordering_streets(mats, col)
    build_surrounding_buildings_and_pois(mats, col)

    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_BLEND)
    print(f"[Save] Saved editable Blender project: {OUTPUT_BLEND}")

    # Exporta arquivo separado ultra-leve para Lazy Loading + 3 LODs das cadeiras do Pavilhão Social!
    public_dir = os.path.join(ROOT_DIR, "public")
    os.makedirs(public_dir, exist_ok=True)
    chairs_glb = os.path.join(public_dir, "Pav_Social_Chairs.glb")
    chair_objs = [o for o in list(col.objects) if o.name.startswith("NoCollide_Pav_Chair_")]
    if chair_objs:
        bpy.context.view_layer.update()
        for co in chair_objs:
            mw = co.matrix_world.copy()
            co.parent = None
            co.matrix_world = mw
        proto_lod1 = bpy.data.objects.new("Pav_Chair_Proto_LOD1", pav_chair_lod1_mesh)
        proto_lod2 = bpy.data.objects.new("Pav_Chair_Proto_LOD2", pav_chair_lod2_mesh)
        col.objects.link(proto_lod1)
        col.objects.link(proto_lod2)
        bpy.ops.object.select_all(action="DESELECT")
        for co in chair_objs:
            co.select_set(True)
        proto_lod1.select_set(True)
        proto_lod2.select_set(True)
        tmp_chairs = chairs_glb + ".tmp.glb"
        bpy.ops.export_scene.gltf(
            filepath=tmp_chairs,
            export_format="GLB",
            use_selection=True,
            export_apply=True,
            export_normals=True,
            export_materials="EXPORT",
            export_image_format="AUTO",
            export_draco_mesh_compression_enable=True,
            export_draco_mesh_compression_level=6,
        )
        import time as _t
        for attempt in range(5):
            try:
                os.replace(tmp_chairs, chairs_glb)
                break
            except PermissionError:
                if attempt == 4:
                    raise
                _t.sleep(0.5)
        chairs_kb = os.path.getsize(chairs_glb) / 1024.0
        print(f"[Export] Exported lazy-load chair LODs GLB: {chairs_glb} ({chairs_kb:.1f} KB, {len(chair_objs)} instances)")
        for rem in chair_objs + [proto_lod1, proto_lod2]:
            bpy.data.objects.remove(rem, do_unlink=True)

    merge_meshes_by_material(col)

    tmp_glb = OUTPUT_GLB + ".tmp.glb"
    bpy.ops.export_scene.gltf(
        filepath=tmp_glb,
        export_format="GLB",
        export_apply=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
        export_draco_mesh_compression_enable=True,
        export_draco_mesh_compression_level=6,
    )
    import time
    for attempt in range(5):
        try:
            os.replace(tmp_glb, OUTPUT_GLB)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.5)
    size_mb = os.path.getsize(OUTPUT_GLB) / (1024 * 1024)
    print(f"[Export] Exported Street-View-refined GLB: {OUTPUT_GLB} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
