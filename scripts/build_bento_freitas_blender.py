import math
import os
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler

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

# Exact OSM Canal do Pepino centerline in world meters (x=East, y=North)
CANAL_POLYLINE = [
    (89.5, 195.0),
    (93.2, 129.8),
    (95.6, 104.1),
    (107.7, -59.9),
    (114.9, -181.3),
    (118.5, -225.0),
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


def _make_packed_tex_material(name, img_name, arr_rgba, roughness=0.85, metallic=0.0):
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
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return mat


def make_pitch_texture(width=2048, height=1024):
    """Generates a crisp 2048x1024 football pitch texture with mowed stripes & FIFA markings."""
    plane_w, plane_h = 116.0, 78.0
    pitch_w, pitch_h = 105.0, 68.0
    xs = np.linspace(-plane_w / 2.0, plane_w / 2.0, width, dtype=np.float32)
    ys = np.linspace(-plane_h / 2.0, plane_h / 2.0, height, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    stripe = (np.floor((X + pitch_w / 2.0) / 5.833) % 2).astype(np.float32)
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.017, size=(height, width)).astype(np.float32)

    r = np.where(stripe > 0.5, 0.145, 0.115) + noise * 0.7
    g = np.where(stripe > 0.5, 0.345, 0.285) + noise
    b = np.where(stripe > 0.5, 0.095, 0.078) + noise * 0.5

    outside = (np.abs(X) > pitch_w / 2.0) | (np.abs(Y) > pitch_h / 2.0)
    r = np.where(outside, r * 0.85, r)
    g = np.where(outside, g * 0.88, g)
    b = np.where(outside, b * 0.85, b)

    lw, hw, hh = 0.16, pitch_w / 2.0, pitch_h / 2.0
    lines = np.zeros((height, width), dtype=bool)
    lines |= (np.abs(np.abs(X) - hw) < lw) & (np.abs(Y) <= hh + lw)
    lines |= (np.abs(np.abs(Y) - hh) < lw) & (np.abs(X) <= hw + lw)
    lines |= (np.abs(X) < lw) & (np.abs(Y) <= hh)
    dist_c = np.sqrt(X * X + Y * Y)
    lines |= np.abs(dist_c - 9.15) < lw
    lines |= dist_c < 0.35

    for side in (-1.0, 1.0):
        gx = side * hw
        px_edge = side * (hw - 16.5)
        gx_small = side * (hw - 5.5)
        pen_spot_x = side * (hw - 11.0)
        lines |= (np.abs(X - px_edge) < lw) & (np.abs(Y) <= 20.16 + lw)
        lines |= (np.abs(np.abs(Y) - 20.16) < lw) & ((X - gx) * (X - px_edge) <= 0.0)
        lines |= (np.abs(X - gx_small) < lw) & (np.abs(Y) <= 9.16 + lw)
        lines |= (np.abs(np.abs(Y) - 9.16) < lw) & ((X - gx) * (X - gx_small) <= 0.0)
        dist_p = np.sqrt((X - pen_spot_x) ** 2 + Y ** 2)
        lines |= dist_p < 0.32
        outside_box = (X < px_edge) if side > 0 else (X > px_edge)
        lines |= (np.abs(dist_p - 9.15) < lw) & outside_box
        for cy in (-hh, hh):
            dist_corner = np.sqrt((X - gx) ** 2 + (Y - cy) ** 2)
            inside_field = (np.abs(X) <= hw) & (np.abs(Y) <= hh)
            lines |= (np.abs(dist_corner - 1.0) < lw) & inside_field

    r = np.where(lines, 0.94, np.clip(r, 0.0, 1.0))
    g = np.where(lines, 0.95, np.clip(g, 0.0, 1.0))
    b = np.where(lines, 0.94, np.clip(b, 0.0, 1.0))
    rgba = np.stack([r, g, b, np.ones_like(r)], axis=-1).astype(np.float32)
    return _make_packed_tex_material("Mat_Pitch_Turf", "Pitch_FIFA_Texture", rgba, roughness=0.92)


def make_solar_panel_material():
    w, h = 256, 256
    arr = np.zeros((h, w, 4), dtype=np.float32)
    arr[:, :, :3] = (0.04, 0.08, 0.19)
    arr[:, :, 3] = 1.0
    arr[::16, :, :3] = (0.45, 0.52, 0.62)
    arr[:, ::32, :3] = (0.50, 0.56, 0.65)
    return _make_packed_tex_material("Mat_Solar_Panel", "Solar_Panel_Tex", arr, roughness=0.18, metallic=0.55)


def make_cobblestone_material():
    """Pelotas basalt paralelepípedo cobblestone texture (verified on R. Princesa Isabel!)."""
    w, h = 256, 256
    rng = np.random.default_rng(77)
    arr = np.ones((h, w, 4), dtype=np.float32)
    rows, cols = 16, 8
    rh, cw = h // rows, w // cols
    for ry in range(rows):
        offset = (cw // 2) if (ry % 2 == 1) else 0
        for cx in range(cols + 1):
            x0 = (cx * cw - offset) % w
            y0 = ry * rh
            shade = float(rng.uniform(0.24, 0.36))
            tint_r = shade * float(rng.uniform(0.95, 1.06))
            tint_b = shade * float(rng.uniform(0.96, 1.08))
            for dy in range(rh):
                for dx in range(cw):
                    px = (x0 + dx) % w
                    py = (y0 + dy) % h
                    is_seam = (dx < 2 or dy < 2)
                    if is_seam:
                        arr[py, px, :3] = (0.14, 0.14, 0.13)
                    else:
                        arr[py, px, :3] = (tint_r, shade, tint_b)
    return _make_packed_tex_material("Mat_Cobblestone", "Pelotas_Paralelepipedo_Tex", arr, roughness=0.92)


def make_ceramic_tile_material():
    """Beige square ceramic tile facade texture (4-story building across from Pavilhão Social!)."""
    w, h = 256, 256
    rng = np.random.default_rng(88)
    arr = np.ones((h, w, 4), dtype=np.float32)
    tile = 16
    for ry in range(h // tile):
        for cx in range(w // tile):
            v = float(rng.uniform(-0.025, 0.025))
            arr[ry * tile:(ry + 1) * tile, cx * tile:(cx + 1) * tile, 0] = 0.68 + v
            arr[ry * tile:(ry + 1) * tile, cx * tile:(cx + 1) * tile, 1] = 0.62 + v
            arr[ry * tile:(ry + 1) * tile, cx * tile:(cx + 1) * tile, 2] = 0.54 + v
    arr[::tile, :, :3] = (0.42, 0.38, 0.33)
    arr[:, ::tile, :3] = (0.42, 0.38, 0.33)
    return _make_packed_tex_material("Mat_Beige_Tile", "Pelotas_BeigeTile_Tex", arr, roughness=0.68)


def make_brick_material():
    """Exposed orange/terracotta Pelotas brick wall texture (seen on R. Dr. João Pessoa & R. Barão de Butuí)."""
    w, h = 256, 256
    rng = np.random.default_rng(99)
    arr = np.ones((h, w, 4), dtype=np.float32)
    rows, cols = 16, 8
    rh, cw = h // rows, w // cols
    for ry in range(rows):
        offset = (cw // 2) if (ry % 2 == 1) else 0
        for cx in range(cols + 1):
            x0 = (cx * cw - offset) % w
            y0 = ry * rh
            r_c = float(rng.uniform(0.56, 0.70))
            g_c = float(rng.uniform(0.24, 0.33))
            b_c = float(rng.uniform(0.14, 0.20))
            for dy in range(rh):
                for dx in range(cw):
                    px = (x0 + dx) % w
                    py = (y0 + dy) % h
                    if dx < 2 or dy < 2:
                        arr[py, px, :3] = (0.58, 0.55, 0.50)
                    else:
                        arr[py, px, :3] = (r_c, g_c, b_c)
    return _make_packed_tex_material("Mat_Exposed_Brick", "Pelotas_Brick_Tex", arr, roughness=0.90)


def make_precast_panel_material():
    """Weathered horizontal modular precast concrete slab wall (East stadium perimeter along ciclovia!)."""
    w, h = 256, 256
    rng = np.random.default_rng(101)
    arr = np.ones((h, w, 4), dtype=np.float32)
    noise = rng.normal(0.0, 0.025, size=(h, w)).astype(np.float32)
    # Subtle vertical rain weathering streaks
    streak = rng.normal(0.0, 0.022, size=(1, w)).astype(np.float32)
    base = np.clip(0.58 + noise + streak, 0.35, 0.75)
    arr[:, :, 0] = base
    arr[:, :, 1] = base * 0.99
    arr[:, :, 2] = base * 0.96
    # Horizontal panel seams every 42 px
    for sy in range(0, h, 42):
        arr[sy:min(h, sy + 3), :, :3] *= 0.52
    return _make_packed_tex_material("Mat_Precast_Wall", "Precast_Panel_Tex", arr, roughness=0.93)


def make_checker_paver_material():
    """Red-and-grey checkerboard concrete sidewalk pavers (verified at Bento Freitas SW plaza & under Pavilhão Social!)."""
    w, h = 256, 256
    arr = np.ones((h, w, 4), dtype=np.float32)
    sq = 32
    for ry in range(h // sq):
        for cx in range(w // sq):
            if (ry + cx) % 2 == 0:
                col = (0.48, 0.22, 0.21)  # Muted weathered brick-red paver
            else:
                col = (0.56, 0.55, 0.52)  # Light grey concrete paver
            arr[ry * sq:(ry + 1) * sq, cx * sq:(cx + 1) * sq, :3] = col
    arr[::sq, :, :3] *= 0.70
    arr[:, ::sq, :3] *= 0.70
    return _make_packed_tex_material("Mat_Checker_Paver", "BentoFreitas_CheckerPaver_Tex", arr, roughness=0.90)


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


def add_box(name, center, size, mat, rot_z=0.0, rot_x=0.0, rot_y=0.0, parent=None, collection=None, uv_scale=0.0):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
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


def add_cylinder(name, center, radius, depth, mat, segments=10, rot=(0.0, 0.0, 0.0), parent=None, collection=None):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm, cap_ends=True, cap_tris=False, segments=segments,
        radius1=radius, radius2=radius, depth=depth,
    )
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.rotation_euler = Euler(rot, "XYZ")
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_icosphere(name, center, radius, mat, subdivisions=1, scale=(1.0, 1.0, 1.0), parent=None, collection=None):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=subdivisions, radius=radius)
    if scale != (1.0, 1.0, 1.0):
        bmesh.ops.scale(bm, vec=Vector(scale), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.data.materials.append(mat)
    if parent is not None:
        obj.parent = parent
    return obj


def add_3d_text(name, body, location, rotation, size, mat, extrude=0.06, align_x="CENTER", parent=None, collection=None):
    curve = bpy.data.curves.new(name=f"{name}_curve", type="FONT")
    curve.body = body
    curve.size = size
    curve.extrude = extrude
    curve.resolution_u = 4
    curve.align_x = align_x
    curve.align_y = "CENTER"
    obj = bpy.data.objects.new(name, curve)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(rotation, "XYZ")
    obj.data.materials.append(mat)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    mesh_obj = bpy.context.active_object
    if parent is not None:
        mesh_obj.parent = parent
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


def add_sloped_railing(name, p_start, p_end, mat_rail, height=1.1, post_spacing=2.0, parent=None, collection=None):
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
    for tag, z_off, thick in (("Top", height, 0.07), ("Mid", height * 0.52, 0.05)):
        add_box(f"{name}_{tag}", (mid.x, mid.y, mid.z + z_off), (total_len, thick, thick), mat_rail, rot_y=pitch, rot_z=yaw, parent=parent, collection=collection)
    num_posts = max(2, int(math.ceil(total_len / post_spacing)) + 1)
    for k in range(num_posts):
        pt = v0.lerp(v1, k / (num_posts - 1))
        add_box(f"{name}_Post_{k}", (pt.x, pt.y, pt.z + height * 0.5), (0.06, 0.06, height), mat_rail, parent=parent, collection=collection)


# ---------------------------------------------------------------------------
# Stadium Architecture Builders
# ---------------------------------------------------------------------------

def build_stepped_stand(
    name, length, num_steps, step_depth, step_height, base_z,
    mat_concrete, mat_wall, mat_rail, mat_parapet, origin, rot_z=0.0,
    vomitory_positions=None, mat_yellow=None, mat_red=None, mat_dark=None,
    mat_back_ext=None, paint_red_tiers=False, open_back_frame=False,
    parapet_height=2.1, side_wall_left=True, side_wall_right=True,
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

    # 1. Lower black perimeter wall + railing
    link_child(add_box(f"{name}_LowerWall", (0.0, -0.25, base_z / 2.0), (length, 0.5, base_z), mat_wall, collection=collection))
    link_child(add_box(f"{name}_RailTop", (0.0, -0.08, base_z + 1.05), (length, 0.08, 0.08), mat_rail, collection=collection))
    link_child(add_box(f"{name}_RailMid", (0.0, -0.08, base_z + 0.55), (length, 0.06, 0.06), mat_rail, collection=collection))
    for px in np.arange(-length / 2.0 + 1.0, length / 2.0, 4.0):
        link_child(add_box(f"{name}_RailPost", (float(px), -0.08, base_z + 0.55), (0.08, 0.08, 1.1), mat_rail, collection=collection))

    # 2. Stepped tiers with open-top vomitory cutouts
    v_step_start = max(3, int(num_steps * 0.34))
    v_step_end = min(num_steps - 2, v_step_start + 3)
    vom_half_w = 1.65

    for i in range(num_steps):
        y_pos = (i + 0.5) * step_depth
        z_top = base_z + (i + 1) * step_height
        block_h = step_height + 0.55
        tier_mat = mat_red if (paint_red_tiers and mat_red is not None and i % 4 in (1, 2)) else mat_concrete

        if vomitory_positions and (v_step_start <= i < v_step_end):
            sorted_voms = sorted(vomitory_positions)
            cursor = -length / 2.0
            seg_idx = 0
            for vx in sorted_voms:
                gap_l = max(cursor, vx - vom_half_w)
                gap_r = min(length / 2.0, vx + vom_half_w)
                if gap_l - cursor > 0.1:
                    link_child(add_box(f"{name}_Tier_{i:02d}_s{seg_idx}", ((cursor + gap_l) * 0.5, y_pos, z_top - block_h / 2.0), (gap_l - cursor, step_depth + 0.04, block_h), tier_mat, collection=collection))
                    seg_idx += 1
                cursor = max(cursor, gap_r)
            if length / 2.0 - cursor > 0.1:
                link_child(add_box(f"{name}_Tier_{i:02d}_s{seg_idx}", ((cursor + length / 2.0) * 0.5, y_pos, z_top - block_h / 2.0), (length / 2.0 - cursor, step_depth + 0.04, block_h), tier_mat, collection=collection))
        else:
            link_child(add_box(f"{name}_Tier_{i:02d}", (0.0, y_pos, z_top - block_h / 2.0), (length, step_depth + 0.04, block_h), tier_mat, collection=collection))

    # 3. Structural concrete pillar-beam frame underneath (visible from Rua Xavier Ferreira!)
    pillar_spacing = 7.5
    ext_mat = mat_back_ext or mat_concrete
    for px in np.arange(-length / 2.0 + 2.0, length / 2.0, pillar_spacing):
        if vomitory_positions and any(abs(float(px) - vx) < 2.2 for vx in vomitory_positions):
            continue
        for frac in (0.45, 0.96):
            py = frac * total_depth
            pz = base_z + frac * (top_z - base_z)
            link_child(add_box(f"{name}_Pillar", (float(px), py, pz / 2.0), (0.65, 0.65, pz), ext_mat, collection=collection))
        if open_back_frame:
            # Exposed horizontal tie-beam along back structural frame (Street View verified on East stand!)
            link_child(add_box(f"{name}_BackColExt", (float(px), total_depth + 0.45, (top_z + parapet_height) * 0.5), (0.65, 0.72, top_z + parapet_height), ext_mat, collection=collection))

    # 4. Back parapet wall (Street View: East stand exposes open 2-tier pillar-beam frame beneath upper parapet!)
    if open_back_frame:
        # Upper black parapet inside + concrete backing only along top section, plus horizontal concrete tie-beams below!
        link_child(add_box(f"{name}_BackParapet_TopIn", (0.0, total_depth + 0.14, top_z + parapet_height * 0.5), (length + 0.2, 0.28, parapet_height + 1.2), mat_parapet, collection=collection))
        link_child(add_box(f"{name}_BackParapet_TopOut", (0.0, total_depth + 0.42, top_z + parapet_height * 0.5), (length + 0.2, 0.28, parapet_height + 1.2), ext_mat, collection=collection))
        for beam_z in (3.8, 7.4):
            link_child(add_box(f"{name}_TieBeam_{beam_z:.1f}", (0.0, total_depth + 0.40, beam_z), (length, 0.55, 0.65), ext_mat, collection=collection))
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

    # 5. Open-top recessed vomitories with yellow safety paths
    if vomitory_positions:
        v_y0, v_y1 = v_step_start * step_depth, v_step_end * step_depth
        v_depth = v_y1 - v_y0
        v_cy = (v_y0 + v_y1) * 0.5
        v_z_front = base_z + v_step_start * step_height
        v_z_back = base_z + v_step_end * step_height
        v_floor_z = max(0.2, v_z_front - 2.3)
        door_top_z = v_floor_z + 2.15
        for idx, vx in enumerate(vomitory_positions):
            link_child(add_box(f"{name}_VomFloor_{idx}", (vx, v_cy, v_floor_z), (vom_half_w * 2.0, v_depth + 0.4, 0.22), mat_dark or mat_rail, collection=collection))
            link_child(add_box(f"{name}_VomDoorHole_{idx}", (vx, v_y1 + 0.55, (v_floor_z + door_top_z) * 0.5), (vom_half_w * 1.75, 0.9, door_top_z - v_floor_z), mat_dark or mat_rail, collection=collection))
            wall_mat = mat_red or mat_concrete
            outer_mat = mat_dark or mat_rail
            for seg in range(3):
                sy0 = v_y0 + (seg / 3.0) * v_depth
                sy1 = v_y0 + ((seg + 1) / 3.0) * v_depth
                scy = (sy0 + sy1) * 0.5
                s_top = base_z + (v_step_start + seg + 1) * step_height + 0.45
                s_h = s_top - v_floor_z
                s_cz = v_floor_z + s_h * 0.5
                link_child(add_box(f"{name}_VomL_{idx}_{seg}", (vx - vom_half_w - 0.10, scy, s_cz), (0.20, (sy1 - sy0) + 0.04, s_h), wall_mat, collection=collection))
                link_child(add_box(f"{name}_VomR_{idx}_{seg}", (vx + vom_half_w + 0.10, scy, s_cz), (0.20, (sy1 - sy0) + 0.04, s_h), wall_mat, collection=collection))
                link_child(add_box(f"{name}_VomOutL_{idx}_{seg}", (vx - vom_half_w - 0.22, scy, s_cz + 0.15), (0.06, (sy1 - sy0) + 0.04, s_h * 0.58), outer_mat, collection=collection))
                link_child(add_box(f"{name}_VomOutR_{idx}_{seg}", (vx + vom_half_w + 0.22, scy, s_cz + 0.15), (0.06, (sy1 - sy0) + 0.04, s_h * 0.58), outer_mat, collection=collection))
            if mat_yellow:
                for i in range(v_step_start):
                    link_child(add_box(f"{name}_VomPathBot_{idx}_{i:02d}", (vx, (i + 0.5) * step_depth, base_z + (i + 1) * step_height + 0.025), (2.2, step_depth * 0.96, 0.05), mat_yellow, collection=collection))
                for i in range(v_step_start, v_step_end):
                    for side_s in (-1.0, 1.0):
                        link_child(add_box(f"{name}_VomPathSide_{idx}_{i:02d}_{side_s}", (vx + side_s * (vom_half_w + 0.88), (i + 0.5) * step_depth, base_z + (i + 1) * step_height + 0.025), (1.3, step_depth * 0.96, 0.05), mat_yellow, collection=collection))
                for i in range(v_step_end, num_steps):
                    link_child(add_box(f"{name}_VomPathTop_{idx}_{i:02d}", (vx, (i + 0.5) * step_depth, base_z + (i + 1) * step_height + 0.025), (2.2, step_depth * 0.96, 0.05), mat_yellow, collection=collection))
            back_top_z = v_z_back + 0.45
            lintel_h = max(0.35, back_top_z - door_top_z)
            link_child(add_box(f"{name}_VomBackLintel_{idx}", (vx, v_y1 + 0.12, door_top_z + lintel_h * 0.5), (vom_half_w * 2.0 + 0.44, 0.24, lintel_h), wall_mat, collection=collection))
            jamb_w, jamb_h = 0.28, door_top_z - v_floor_z
            link_child(add_box(f"{name}_VomJambL_{idx}", (vx - vom_half_w + jamb_w * 0.5, v_y1 + 0.12, v_floor_z + jamb_h * 0.5), (jamb_w, 0.24, jamb_h), wall_mat, collection=collection))
            link_child(add_box(f"{name}_VomJambR_{idx}", (vx + vom_half_w - jamb_w * 0.5, v_y1 + 0.12, v_floor_z + jamb_h * 0.5), (jamb_w, 0.24, jamb_h), wall_mat, collection=collection))
            add_sloped_railing(f"{name}_VomRailL_{idx}", (vx - vom_half_w - 0.10, v_y0, v_z_front + 0.45), (vx - vom_half_w - 0.10, v_y1 + 0.12, back_top_z), mat_rail, height=0.65, post_spacing=1.5, parent=parent, collection=collection)
            add_sloped_railing(f"{name}_VomRailR_{idx}", (vx + vom_half_w + 0.10, v_y0, v_z_front + 0.45), (vx + vom_half_w + 0.10, v_y1 + 0.12, back_top_z), mat_rail, height=0.65, post_spacing=1.5, parent=parent, collection=collection)
            add_sloped_railing(f"{name}_VomRailBack_{idx}", (vx - vom_half_w - 0.10, v_y1 + 0.12, back_top_z), (vx + vom_half_w + 0.10, v_y1 + 0.12, back_top_z), mat_rail, height=0.65, post_spacing=1.6, parent=parent, collection=collection)

    return parent


def build_continuous_corner(
    name, corner_inner, dir_a, dir_b, num_steps, step_depth, step_height,
    base_z, parapet_height, mat_concrete, mat_wall, mat_rail, mat_parapet,
    mat_dark, mat_red, mat_yellow, mat_back_ext=None, segments=3, r_inner=4.2,
    tunnel_opening=False, red_vomitory=False, parent_root=None, collection=None,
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

    for s in range(segments):
        t0, t1 = t_vals[s], t_vals[s + 1]
        if not (tunnel_opening and s == tunnel_seg):
            add_quad_prism(f"{name}_LowerWall_{s}", arc_pt(t0, -0.5), arc_pt(t1, -0.5), arc_pt(t1, 0.05), arc_pt(t0, 0.05), 0.0, base_z, mat_wall, parent=parent_root, collection=collection)
            add_sloped_railing(f"{name}_FrontRail_{s}", (*arc_pt(t0, -0.08), base_z), (*arc_pt(t1, -0.08), base_z), mat_rail, height=1.08, post_spacing=2.2, parent=parent_root, collection=collection)
        for i in range(num_steps):
            if tunnel_opening and s == tunnel_seg and i < tunnel_tiers:
                continue
            r0, r1 = i * step_depth, (i + 1) * step_depth + 0.04
            z_top = base_z + (i + 1) * step_height
            add_quad_prism(f"{name}_Tier_{i:02d}_s{s}", arc_pt(t0, r0), arc_pt(t1, r0), arc_pt(t1, r1), arc_pt(t0, r1), z_top - (step_height + 0.55), z_top, mat_concrete, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_ParapetIn_{s}", arc_pt(t0, total_depth), arc_pt(t1, total_depth), arc_pt(t1, total_depth + 0.30), arc_pt(t0, total_depth + 0.30), 0.0, top_z + parapet_height, mat_parapet, parent=parent_root, collection=collection)
        if mat_back_ext is not None:
            add_quad_prism(f"{name}_ParapetOut_{s}", arc_pt(t0, total_depth + 0.28), arc_pt(t1, total_depth + 0.28), arc_pt(t1, total_depth + 0.58), arc_pt(t0, total_depth + 0.58), 0.0, top_z + parapet_height, mat_back_ext, parent=parent_root, collection=collection)

    if tunnel_opening:
        t0, t1 = t_vals[tunnel_seg], t_vals[tunnel_seg + 1]
        r_tun = tunnel_tiers * step_depth
        z_tun_top = base_z + tunnel_tiers * step_height
        add_quad_prism(f"{name}_TunnelWallL", arc_pt(t0 - 0.02, -0.4), arc_pt(t0 + 0.02, -0.4), arc_pt(t0 + 0.02, r_tun + 0.4), arc_pt(t0 - 0.02, r_tun + 0.4), 0.0, z_tun_top + 0.6, mat_wall, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelWallR", arc_pt(t1 - 0.02, -0.4), arc_pt(t1 + 0.02, -0.4), arc_pt(t1 + 0.02, r_tun + 0.4), arc_pt(t1 - 0.02, r_tun + 0.4), 0.0, z_tun_top + 0.6, mat_wall, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelBackDark", arc_pt(t0, r_tun + 0.2), arc_pt(t1, r_tun + 0.2), arc_pt(t1, r_tun + 2.2), arc_pt(t0, r_tun + 2.2), 0.0, z_tun_top - 0.2, mat_dark, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_TunnelLintel", arc_pt(t0 - 0.02, r_tun - 0.4), arc_pt(t1 + 0.02, r_tun - 0.4), arc_pt(t1 + 0.02, r_tun + 0.6), arc_pt(t0 - 0.02, r_tun + 0.6), z_tun_top - 0.9, z_tun_top + 0.35, mat_concrete, parent=parent_root, collection=collection)
        for edge_t in (t0, t1):
            add_sloped_railing(f"{name}_TunnelRail_{edge_t:.2f}", (*arc_pt(edge_t, 0.0), base_z), (*arc_pt(edge_t, r_tun), z_tun_top), mat_rail, height=1.05, parent=parent_root, collection=collection)
        for side_t0, side_t1 in ((max(0.0, t0 - 0.14), t0 - 0.02), (t1 + 0.02, min(1.0, t1 + 0.14))):
            for i in range(num_steps):
                z_top = base_z + (i + 1) * step_height + 0.03
                add_quad_prism(f"{name}_TunnelStair_{side_t0:.2f}_{i:02d}", arc_pt(side_t0, i * step_depth), arc_pt(side_t1, i * step_depth), arc_pt(side_t1, (i + 1) * step_depth), arc_pt(side_t0, (i + 1) * step_depth), z_top - 0.05, z_top, mat_yellow, parent=parent_root, collection=collection)

    if red_vomitory:
        tm, tw = 0.5, 0.16
        r0, r1 = 4.5 * step_depth, 7.5 * step_depth
        z_front, z_back = base_z + 4.5 * step_height, base_z + 7.5 * step_height
        z_floor = max(0.3, z_front - 2.0)
        add_quad_prism(f"{name}_RedVomFloor", arc_pt(tm - tw, r0), arc_pt(tm + tw, r0), arc_pt(tm + tw, r1 + 0.3), arc_pt(tm - tw, r1 + 0.3), z_floor - 0.2, z_floor, mat_dark, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_RedVomWallL", arc_pt(tm - tw - 0.03, r0), arc_pt(tm - tw, r0), arc_pt(tm - tw, r1 + 0.2), arc_pt(tm - tw - 0.03, r1 + 0.2), z_floor, z_back + 0.45, mat_red, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_RedVomWallR", arc_pt(tm + tw, r0), arc_pt(tm + tw + 0.03, r0), arc_pt(tm + tw + 0.03, r1 + 0.2), arc_pt(tm + tw, r1 + 0.2), z_floor, z_back + 0.45, mat_red, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_RedVomBackLintel", arc_pt(tm - tw - 0.03, r1), arc_pt(tm + tw + 0.03, r1), arc_pt(tm + tw + 0.03, r1 + 0.28), arc_pt(tm - tw - 0.03, r1 + 0.28), z_floor + 2.1, z_back + 0.45, mat_red, parent=parent_root, collection=collection)
        add_quad_prism(f"{name}_RedVomDoorDark", arc_pt(tm - tw * 0.85, r1 + 0.18), arc_pt(tm + tw * 0.85, r1 + 0.18), arc_pt(tm + tw * 0.85, r1 + 1.0), arc_pt(tm - tw * 0.85, r1 + 1.0), z_floor, z_floor + 2.1, mat_dark, parent=parent_root, collection=collection)
        add_sloped_railing(f"{name}_RedVomRailL", (*arc_pt(tm - tw - 0.015, r0), z_front + 0.45), (*arc_pt(tm - tw - 0.015, r1 + 0.14), z_back + 0.45), mat_rail, height=0.65, parent=parent_root, collection=collection)
        add_sloped_railing(f"{name}_RedVomRailR", (*arc_pt(tm + tw + 0.015, r0), z_front + 0.45), (*arc_pt(tm + tw + 0.015, r1 + 0.14), z_back + 0.45), mat_rail, height=0.65, parent=parent_root, collection=collection)
        add_sloped_railing(f"{name}_RedVomRailBack", (*arc_pt(tm - tw - 0.015, r1 + 0.14), z_back + 0.45), (*arc_pt(tm + tw + 0.015, r1 + 0.14), z_back + 0.45), mat_rail, height=0.65, parent=parent_root, collection=collection)


def build_goal(name, x_pos, facing_dir, mat_white, mat_net, parent_root=None, collection=None):
    w, h, d, post_r = 7.32, 2.44, 2.2, 0.065
    add_cylinder(f"{name}_PostL", (x_pos, -w / 2.0, h / 2.0), post_r, h, mat_white, 10, parent=parent_root, collection=collection)
    add_cylinder(f"{name}_PostR", (x_pos, w / 2.0, h / 2.0), post_r, h, mat_white, 10, parent=parent_root, collection=collection)
    add_cylinder(f"{name}_Crossbar", (x_pos, 0.0, h), post_r, w + post_r * 2, mat_white, 10, rot=(math.pi / 2.0, 0.0, 0.0), parent=parent_root, collection=collection)
    bx = x_pos - facing_dir * d
    for sy in (-w / 2.0, w / 2.0):
        add_box(f"{name}_BackBar_{sy}", (x_pos - facing_dir * (d / 2.0), sy, 0.05), (d, 0.06, 0.06), mat_white, parent=parent_root, collection=collection)
        add_box(f"{name}_TopBar_{sy}", (x_pos - facing_dir * (d / 2.0), sy, h - 0.15), (d, 0.05, 0.05), mat_white, parent=parent_root, collection=collection)
        add_box(f"{name}_BackVert_{sy}", (bx, sy, (h - 0.15) / 2.0), (0.05, 0.05, h - 0.15), mat_white, parent=parent_root, collection=collection)
    add_box(f"NoCollide_{name}_NetBack", (bx, 0.0, h / 2.0), (0.04, w, h), mat_net, parent=parent_root, collection=collection)
    add_box(f"NoCollide_{name}_NetTop", (x_pos - facing_dir * (d / 2.0), 0.0, h - 0.05), (d, w, 0.04), mat_net, parent=parent_root, collection=collection)
    add_box(f"NoCollide_{name}_NetSideL", (x_pos - facing_dir * (d / 2.0), -w / 2.0, h / 2.0), (d, 0.04, h), mat_net, parent=parent_root, collection=collection)
    add_box(f"NoCollide_{name}_NetSideR", (x_pos - facing_dir * (d / 2.0), w / 2.0, h / 2.0), (d, 0.04, h), mat_net, parent=parent_root, collection=collection)


def build_floodlight_mast(name, x, y, height, yaw, mat_metal, mat_lamp, parent_root=None, collection=None):
    """Tall rust-brown steel lattice floodlight tower matching Street View 2026!"""
    parent = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(parent)
    parent.location = Vector((x, y, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    if parent_root is not None:
        parent.parent = parent_root

    spread_bot, spread_top = 1.70, 0.76
    for sx in (-1, 1):
        for sy in (-1, 1):
            lx = sx * (spread_bot + spread_top) * 0.25
            ly = sy * (spread_bot + spread_top) * 0.25
            add_box(f"{name}_Leg_{sx}_{sy}", (lx, ly, height / 2.0), (0.18, 0.18, height), mat_metal, parent=parent, collection=collection)
    for z in np.arange(3.0, height, 3.6):
        frac = z / height
        sp = spread_bot * (1.0 - frac) + spread_top * frac
        add_box(f"{name}_BX1_{z:.0f}", (0.0, sp * 0.5, float(z)), (sp, 0.10, 0.10), mat_metal, parent=parent, collection=collection)
        add_box(f"{name}_BX2_{z:.0f}", (0.0, -sp * 0.5, float(z)), (sp, 0.10, 0.10), mat_metal, parent=parent, collection=collection)
        add_box(f"{name}_BY1_{z:.0f}", (sp * 0.5, 0.0, float(z)), (0.10, sp, 0.10), mat_metal, parent=parent, collection=collection)
        add_box(f"{name}_BY2_{z:.0f}", (-sp * 0.5, 0.0, float(z)), (0.10, sp, 0.10), mat_metal, parent=parent, collection=collection)

    add_box(f"{name}_HeadFrame", (0.0, -0.5, height + 1.8), (6.4, 0.65, 3.8), mat_metal, rot_x=math.radians(16), parent=parent, collection=collection)
    for row in range(3):
        for col_i in range(6):
            lx = -2.4 + col_i * 0.96
            lz = height + 0.6 + row * 1.15
            add_box(f"{name}_Lamp_{row}_{col_i}", (lx, -0.82, lz), (0.68, 0.18, 0.68), mat_lamp, rot_x=math.radians(16), parent=parent, collection=collection)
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


def build_terrain_and_canal(mats, col):
    """
    Urban Pelotas ground (muted concrete/paved lot base instead of fake green lawns!),
    recessed Canal do Pepino with concrete walls + green grassy banks + wooden footbridge,
    East unpaved wedge lot + modular precast concrete wall, and SE vacant grassy corner lot.
    """
    mesh = bpy.data.meshes.new("Terrain_Baixada_Heightfield")
    obj = bpy.data.objects.new("Terrain_Baixada_Heightfield", mesh)
    col.objects.link(obj)
    bm = bmesh.new()

    xs = np.linspace(-230.0, 230.0, 116)
    ys = np.linspace(-220.0, 220.0, 111)
    nx, ny = len(xs), len(ys)
    verts_grid = [[None] * nx for _ in range(ny)]

    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            d_canal = dist_point_to_polyline(float(x), float(y), CANAL_POLYLINE)
            z_base = -0.14 + sample_dem_micro_relief(float(x), float(y))
            if d_canal < 3.6:
                z = -1.95
            elif d_canal < 8.5:
                t = (d_canal - 3.6) / 4.9
                z = -1.95 * (1.0 - t) + z_base * t
            else:
                z = z_base
            verts_grid[iy][ix] = bm.verts.new((float(x), float(y), float(z)))

    for iy in range(ny - 1):
        for ix in range(nx - 1):
            bm.faces.new((verts_grid[iy][ix], verts_grid[iy][ix + 1], verts_grid[iy + 1][ix + 1], verts_grid[iy + 1][ix]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    # Urban Pelotas ground color (warm muted grey-earth/concrete, NOT suburban bright green!)
    obj.data.materials.append(mats["urban_ground"])

    # Canal do Pepino: water, low vertical concrete retaining walls (~1.4m), and GREEN GRASSY BANKS!
    for i in range(len(CANAL_POLYLINE) - 1):
        ax, ay = CANAL_POLYLINE[i]
        bx, by = CANAL_POLYLINE[i + 1]
        dx, dy = bx - ax, by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 0.1:
            continue
        nx_v, ny_v = -dy / seg_len, dx / seg_len

        hw = 3.7
        add_quad_prism(f"Canal_Water_{i}", (ax - nx_v * hw, ay - ny_v * hw), (ax + nx_v * hw, ay + ny_v * hw), (bx + nx_v * hw, by + ny_v * hw), (bx - nx_v * hw, by - ny_v * hw), -1.65, -1.45, mats["canal_water"], collection=col)

        for side in (-1.0, 1.0):
            # Vertical weathered concrete channel wall (~1.4m above water)
            r0, r1 = side * 3.75, side * 4.25
            add_quad_prism(f"Canal_Wall_{i}_{side:+.0f}", (ax + nx_v * r0, ay + ny_v * r0), (ax + nx_v * r1, ay + ny_v * r1), (bx + nx_v * r1, by + ny_v * r1), (bx + nx_v * r0, by + ny_v * r0), -2.0, -0.04, mats["concrete_weathered"], collection=col)
            # Green mowed grassy embankment corridor lining both sides of Canal do Pepino
            g0, g1 = side * 4.25, side * 12.2
            add_quad_prism(f"Canal_GrassBank_{i}_{side:+.0f}", (ax + nx_v * g0, ay + ny_v * g0), (ax + nx_v * g1, ay + ny_v * g1), (bx + nx_v * g1, by + ny_v * g1), (bx + nx_v * g0, by + ny_v * g0), -0.25, -0.05, mats["ground_grass"], collection=col)

    # Rustic wooden pedestrian footbridge mid-block over Canal do Pepino (verified in Street View!)
    fb_x, fb_y = 103.5, -2.0
    fb_yaw = math.radians(-4.5)
    add_box("Canal_WoodBridge_Deck", (fb_x, fb_y, 0.10), (10.5, 2.2, 0.18), mats["wood_timber"], rot_z=fb_yaw, collection=col)
    for side in (-1.0, 1.0):
        add_sloped_railing(f"Canal_WoodBridge_Rail_{side:+.0f}", (fb_x - 5.1, fb_y + side * 1.02, 0.18), (fb_x + 5.1, fb_y + side * 1.02, 0.18), mats["wood_timber"], height=1.05, post_spacing=1.7, collection=col)

    # Green grassy park NE of Av. Olavo Afonso Alves
    add_box("NE_Park_Grass", (152.0, 158.0, -0.10), (54.0, 52.0, 0.14), mats["ground_grass"], collection=col)

    # SE Vacant Grassy Corner Lot (5 R. Barão de Butuí, verified in Street View!)
    se_lot = [local_to_world(78, -118), local_to_world(125, -116), local_to_world(132, -138), local_to_world(78, -138)]
    add_polygon_prism("SE_VacantLot_Grass", se_lot, -0.18, -0.03, mats["ground_grass"], collection=col)
    add_precast_wall_segment(se_lot[3], se_lot[2], 2.2, mats["precast_wall"], mats["concrete_weathered"], col, "SE_VacantLot_WallS")

    # East Unpaved Grass/Dirt Wedge Lot + Tall Modular Precast Concrete Wall along the Ciclovia!
    wedge_pts = [local_to_world(54.8, 76.0), (75.0, 88.0), (83.0, -58.0), local_to_world(54.8, -56.0)]
    add_polygon_prism("East_Unpaved_WedgeLot", wedge_pts, -0.18, -0.04, mats["dirt_lot"], collection=col)
    add_precast_wall_segment((75.0, 88.0), (83.2, -58.0), 2.85, mats["precast_wall"], mats["concrete_weathered"], col, "East_PrecastPerimeterWall")


# ---------------------------------------------------------------------------
# Real Pelotas Streets, Paralelepípedo, Ciclovia, Curbs & Concrete Utility Poles
# ---------------------------------------------------------------------------

def point_in_other_road(px, py, self_name, all_roads, margin=0.35):
    """Returns True if world point (px, py) lies inside the asphalt corridor of another road."""
    for r_name, r_pts, r_w in all_roads:
        if r_name == self_name:
            continue
        if dist_point_to_polyline(px, py, r_pts) < (r_w * 0.5 + margin):
            return True
    return False


def add_utility_pole_line(name, self_road_name, pts, side_offset, all_roads, mats, col, spacing=28.0, include_wires=True):
    """
    Authentic Pelotas concrete utility poles: skips any intersection or canal opening so poles
    NEVER stand inside a roadway or crossing!
    """
    pole_tops = []
    p_idx = 0
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 10.0:
            continue
        ux, uy = dx / seg_len, dy / seg_len
        nx_v, ny_v = -uy, ux
        yaw = math.atan2(dy, dx)
        d = 8.0
        while d < seg_len - 6.0:
            px = ax + ux * d + nx_v * side_offset
            py = ay + uy * d + ny_v * side_offset
            if point_in_other_road(px, py, self_road_name, all_roads, margin=2.2) or dist_point_to_polyline(px, py, CANAL_POLYLINE) < 6.0:
                d += spacing
                continue
            add_box(f"{name}_BaseW_{p_idx}", (px, py, 1.35), (0.24, 0.24, 2.5), mats["white"], rot_z=yaw, collection=col)
            add_box(f"{name}_Shaft_{p_idx}", (px, py, 5.75), (0.20, 0.20, 6.3), mats["concrete_weathered"], rot_z=yaw, collection=col)
            add_box(f"{name}_Crossarm_{p_idx}", (px, py, 8.65), (0.14, 1.85, 0.14), mats["concrete_weathered"], rot_z=yaw, collection=col)
            dir_s = -1.0 if side_offset > 0 else 1.0
            arm_x = px + nx_v * (dir_s * 1.05)
            arm_y = py + ny_v * (dir_s * 1.05)
            add_box(f"{name}_LampArm_{p_idx}", (arm_x, arm_y, 7.65), (2.1, 0.08, 0.08), mats["steel_dark"], rot_z=yaw + math.pi / 2.0, collection=col)
            add_box(f"{name}_LampBulb_{p_idx}", (arm_x + nx_v * (dir_s * 0.85), arm_y + ny_v * (dir_s * 0.85), 7.55), (0.55, 0.24, 0.12), mats["lamp"], rot_z=yaw + math.pi / 2.0, collection=col)
            if p_idx % 3 == 1:
                add_box(f"{name}_Transformer_{p_idx}", (px + nx_v * (dir_s * 0.42), py + ny_v * (dir_s * 0.42), 6.55), (0.65, 0.72, 0.95), mats["concrete"], rot_z=yaw, collection=col)
            pole_tops.append((px, py, 8.55))
            p_idx += 1
            d += spacing

    if include_wires and len(pole_tops) >= 2:
        for k in range(len(pole_tops) - 1):
            x0, y0, z0 = pole_tops[k]
            x1, y1, z1 = pole_tops[k + 1]
            span = math.hypot(x1 - x0, y1 - y0)
            if 5.0 < span < 48.0:
                wyaw = math.atan2(y1 - y0, x1 - x0)
                mx, my = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                for wz in (8.60, 7.90):
                    add_box(f"NoCollide_{name}_Wire_{k}_{wz:.1f}", (mx, my, wz), (span, 0.035, 0.035), mats["black"], rot_z=wyaw, collection=col)


def add_road_polyline(
    name, pts, width, mat_surface, mat_sidewalk, mat_line, col, all_roads,
    sidewalk_w=2.6, dashed=True, solid_center=False, is_canal_crossing=False,
    mat_curb_left=None, mat_curb_right=None, surface_uv=0.0, z_top_override=0.02,
):
    """
    Intersection-clean road builder:
    - Continuous smooth asphalt through every junction (NO guardrails inside streets!)
    - Sidewalks, curbs & centerlines automatically CLIPPED out of every crossing roadway!
    """
    hw = width * 0.5
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        seg_len = math.hypot(dx, dy)
        if seg_len < 0.5:
            continue
        nx_v, ny_v = -dy / seg_len, dx / seg_len
        ux, uy = dx / seg_len, dy / seg_len
        yaw = math.atan2(dy, dx)

        ext = 0.8
        a_ex, a_ey = ax - ux * ext, ay - uy * ext
        b_ex, b_ey = bx + ux * ext, by + uy * ext
        p0 = (a_ex - nx_v * hw, a_ey - ny_v * hw)
        p1 = (a_ex + nx_v * hw, a_ey + ny_v * hw)
        p2 = (b_ex + nx_v * hw, b_ey + ny_v * hw)
        p3 = (b_ex - nx_v * hw, b_ey - ny_v * hw)

        mid_x, mid_y = (ax + bx) * 0.5, (ay + by) * 0.5
        crosses_canal = is_canal_crossing and dist_point_to_polyline(mid_x, mid_y, CANAL_POLYLINE) < 16.0
        z_bot = -0.55 if crosses_canal else -0.22
        z_top = z_top_override

        add_quad_prism(f"{name}_Surf_{i}", p0, p1, p2, p3, z_bot, z_top, mat_surface, collection=col, uv_scale=surface_uv)

        # Intersection-clipped sidewalks & curbs: test 1.5m slices and merge uninterrupted runs!
        if sidewalk_w > 0.1:
            n_slices = max(1, int(math.ceil(seg_len / 1.5)))
            step_l = seg_len / n_slices
            for side, curb_mat in ((1.0, mat_curb_left), (-1.0, mat_curb_right)):
                r_in = side * hw
                r_out = side * (hw + sidewalk_w)
                r_mid = side * (hw + sidewalk_w * 0.5)
                runs = []
                cur_start = None
                for k in range(n_slices):
                    d0, d1 = k * step_l, (k + 1) * step_l
                    dm = (d0 + d1) * 0.5
                    # Check inner, middle & outer edge of sidewalk slice against ALL other roads
                    blocked = False
                    for r_test in (r_in + side * 0.25, r_mid, r_out - side * 0.25):
                        tx = ax + ux * dm + nx_v * r_test
                        ty = ay + uy * dm + ny_v * r_test
                        if point_in_other_road(tx, ty, name, all_roads, margin=0.35):
                            blocked = True
                            break
                    if not blocked:
                        if cur_start is None:
                            cur_start = d0
                    else:
                        if cur_start is not None:
                            runs.append((cur_start, d0))
                            cur_start = None
                if cur_start is not None:
                    runs.append((cur_start, seg_len))

                for r_idx, (da, db) in enumerate(runs):
                    if db - da < 0.8:
                        continue
                    xa, ya = ax + ux * da, ay + uy * da
                    xb, yb = ax + ux * db, ay + uy * db
                    add_quad_prism(
                        f"{name}_SW_{i}_{side:+.0f}_{r_idx}",
                        (xa + nx_v * r_in, ya + ny_v * r_in),
                        (xa + nx_v * r_out, ya + ny_v * r_out),
                        (xb + nx_v * r_out, yb + ny_v * r_out),
                        (xb + nx_v * r_in, yb + ny_v * r_in),
                        z_bot, z_top + 0.13, mat_sidewalk, collection=col,
                    )
                    if curb_mat is not None:
                        c_out = side * (hw + 0.18)
                        add_quad_prism(
                            f"{name}_Curb_{i}_{side:+.0f}_{r_idx}",
                            (xa + nx_v * r_in, ya + ny_v * r_in),
                            (xa + nx_v * c_out, ya + ny_v * c_out),
                            (xb + nx_v * c_out, yb + ny_v * c_out),
                            (xb + nx_v * r_in, yb + ny_v * r_in),
                            z_top, z_top + 0.145, curb_mat, collection=col,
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


def add_bus_stop(name, x, y, yaw, mats, col):
    parent = bpy.data.objects.new(name, None)
    col.objects.link(parent)
    parent.location = Vector((x, y, 0.14))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    add_box(f"{name}_Roof", (0.0, 0.0, 2.45), (3.6, 1.5, 0.10), mats["metal_roof"], parent=parent, collection=col)
    add_box(f"{name}_Back", (0.0, -0.64, 1.25), (3.4, 0.07, 2.3), mats["glass_dark"], parent=parent, collection=col)
    for px in (-1.65, 0.0, 1.65):
        add_box(f"{name}_Post_{px}", (px, -0.64, 1.22), (0.08, 0.08, 2.44), mats["metal_roof"], parent=parent, collection=col)
    add_box(f"{name}_Bench", (0.0, -0.25, 0.48), (2.4, 0.42, 0.08), mats["steel_dark"], parent=parent, collection=col)
    add_box(f"{name}_Sign", (1.95, 0.35, 2.15), (0.45, 0.06, 0.55), mats["blue_sign"], parent=parent, collection=col)
    add_cylinder(f"{name}_SignPole", (1.95, 0.35, 1.15), 0.04, 2.3, mats["steel_dark"], 6, parent=parent, collection=col)


def build_bordering_streets(mats, col):
    """
    Exact OSM bordering streets with intersection-clipped sidewalks, ZERO guardrails inside streets,
    NO crosswalk stripes, clean bridge crossings over Canal do Pepino & clean utility pole spacing.
    """
    joao_pessoa = [(-124.0, -148.0), (-112.8, -117.4), (-86.9, -45.4), (-47.0, 63.1), (-18.4, 144.0), (-13.7, 157.7), (-3.0, 185.0)]
    general_neto = [(-110.0, 193.0), (-87.5, 184.9), (-13.7, 157.7), (80.3, 125.5), (100.9, 120.1), (113.9, 116.5)]
    xavier_ferreira = [(75.8, 200.0), (80.3, 125.5), (81.3, 108.4), (92.7, -95.9), (98.1, -187.4), (100.2, -210.0)]
    av_jk = [(111.0, 195.0), (113.2, 127.1), (113.9, 116.5), (115.5, 59.4), (121.1, -34.8), (125.9, -111.9), (131.0, -192.3), (133.0, -210.0)]
    barao_butui = [(-165.0, -99.5), (-112.8, -117.4), (-28.9, -145.6), (61.3, -175.0), (98.1, -187.4), (131.0, -192.3), (165.0, -195.0)]

    stub_sete = [(-120.0, 89.0), (-47.0, 63.1)]
    stub_princesa_w = [(-150.0, -22.8), (-86.9, -45.4)]
    stub_princesa_se = [(46.0, -82.8), (92.7, -95.9)]
    stub_jose = [(-48.0, -205.0), (-28.9, -145.6)]
    stub_olavo = [(113.9, 116.5), (175.0, 121.0)]
    stub_baldomero = [(115.5, 59.4), (129.4, 68.0), (175.0, 33.0)]
    stub_ernestina = [(121.1, -34.8), (158.6, -29.9), (175.0, -18.0)]

    # Master list of ALL road corridors used to cleanly clip sidewalks, curbs, centerlines & poles at EVERY intersection!
    all_roads = [
        ("Road_JoaoPessoa", joao_pessoa, 9.6),
        ("Road_GeneralNeto", general_neto, 10.0),
        ("Road_XavierFerreira", xavier_ferreira, 9.2),
        ("Road_AvJK", av_jk, 10.0),
        ("Road_BaraoButui", barao_butui, 9.2),
        ("Stub_SeteSetembro", stub_sete, 8.2),
        ("Stub_PrincesaIsabel_W", stub_princesa_w, 8.4),
        ("Stub_PrincesaIsabel_SE", stub_princesa_se, 7.2),
        ("Stub_JosePatrocinio", stub_jose, 8.2),
        ("Stub_OlavoAfonso", stub_olavo, 9.0),
        ("Stub_BaldomeroTrapaga", stub_baldomero, 8.0),
        ("Stub_ErnestinaMursa", stub_ernestina, 7.8),
    ]

    # 1. WEST: Rua Doutor João Pessoa
    add_road_polyline("Road_JoaoPessoa", joao_pessoa, 9.6, mats["asphalt"], mats["sidewalk"], mats["yellow_road"], col, all_roads, sidewalk_w=2.8, solid_center=True, mat_curb_left=mats["white_road"], mat_curb_right=mats["yellow_road"], z_top_override=0.025)
    add_utility_pole_line("Poles_JoaoPessoa", "Road_JoaoPessoa", joao_pessoa, +5.25, all_roads, mats, col, spacing=26.0)

    dx_w, dy_w = local_to_world(-59.8, -8.5)
    add_box("Dumpster_JoaoPessoa", (dx_w, dy_w, 0.72), (1.35, 1.05, 1.15), mats["black"], rot_z=-PITCH_AZIMUTH_RAD, collection=col)

    # 2. NORTH: Rua General Neto (bridges over Canal do Pepino cleanly, NO guardrails inside streets!)
    add_road_polyline("Road_GeneralNeto", general_neto, 10.0, mats["asphalt"], mats["sidewalk"], mats["white_road"], col, all_roads, sidewalk_w=2.6, is_canal_crossing=True, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.022)
    add_utility_pole_line("Poles_GeneralNeto", "Road_GeneralNeto", general_neto, +5.4, all_roads, mats, col, spacing=28.0)

    # 3. EAST (West of Canal): Rua Xavier Ferreira + TERRACOTTA RED 2-LANE CICLOVIA
    add_road_polyline("Road_XavierFerreira", xavier_ferreira, 9.2, mats["asphalt"], mats["sidewalk"], mats["white_road"], col, all_roads, sidewalk_w=2.0, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.024)
    ciclovia_pts = [(p[0] - 6.8, p[1]) for p in xavier_ferreira[2:5]]
    add_road_polyline("Ciclovia_East", ciclovia_pts, 2.4, mats["ciclovia_red"], mats["ground_grass"], mats["white_road"], col, all_roads, sidewalk_w=1.4, dashed=True, z_top_override=0.018)

    # 4. EAST (East of Canal): Avenida Juscelino Kubitschek de Oliveira
    add_road_polyline("Road_AvJK", av_jk, 10.0, mats["asphalt"], mats["sidewalk"], mats["white_road"], col, all_roads, sidewalk_w=2.4, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.024)
    add_utility_pole_line("Poles_AvJK", "Road_AvJK", av_jk, -5.5, all_roads, mats, col, spacing=30.0)

    # 5. SOUTH: Rua Barão de Butuí
    add_road_polyline("Road_BaraoButui", barao_butui, 9.2, mats["asphalt"], mats["sidewalk"], mats["yellow_road"], col, all_roads, sidewalk_w=2.5, solid_center=True, is_canal_crossing=True, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], z_top_override=0.022)
    add_utility_pole_line("Poles_BaraoButui", "Road_BaraoButui", barao_butui, -5.0, all_roads, mats, col, spacing=28.0)

    # 6. Immediate Cross-Street Stubs (clipped cleanly at junctions!)
    add_road_polyline("Stub_SeteSetembro", stub_sete, 8.2, mats["cobblestone"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.3, dashed=False, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], surface_uv=0.45, z_top_override=0.018)
    add_road_polyline("Stub_PrincesaIsabel_W", stub_princesa_w, 8.4, mats["cobblestone"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.3, dashed=False, mat_curb_left=mats["white_road"], mat_curb_right=mats["white_road"], surface_uv=0.45, z_top_override=0.018)
    add_road_polyline("Stub_PrincesaIsabel_SE", stub_princesa_se, 7.2, mats["cobblestone"], mats["sidewalk"], None, col, all_roads, sidewalk_w=1.8, dashed=False, surface_uv=0.45, z_top_override=0.018)
    add_road_polyline("Stub_JosePatrocinio", stub_jose, 8.2, mats["asphalt"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.2, dashed=False, z_top_override=0.018)
    add_road_polyline("Stub_OlavoAfonso", stub_olavo, 9.0, mats["asphalt"], mats["sidewalk"], mats["white_road"], col, all_roads, sidewalk_w=2.3, dashed=False, z_top_override=0.018)
    add_road_polyline("Stub_BaldomeroTrapaga", stub_baldomero, 8.0, mats["asphalt"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.0, dashed=False, z_top_override=0.018)
    add_road_polyline("Stub_ErnestinaMursa", stub_ernestina, 7.8, mats["asphalt"], mats["sidewalk"], None, col, all_roads, sidewalk_w=2.0, dashed=False, z_top_override=0.018)

    # Bus stops cleanly on sidewalks (clear of intersections!)
    xf_yaw = math.atan2(-187.4 - 125.5, 98.1 - 80.3)
    add_bus_stop("BusStop_NE_West", 75.5, 98.0, xf_yaw + math.pi, mats, col)
    add_bus_stop("BusStop_NE_East", 121.0, 96.0, xf_yaw, mats, col)
    add_bus_stop("BusStop_SE", 92.2, -165.0, xf_yaw + math.pi, mats, col)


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

    add_box(f"{name}_Body", (0.0, 0.0, height * 0.5), (w_u, d_v, height), mat_wall, parent=parent, collection=col, uv_scale=wall_uv)

    # Pelotas roof styles
    if roof_type == "platibanda":
        # Classic Pelotas stepped flat front parapet concealing pitched clay-tile roof behind!
        parapet_h = 0.85
        add_box(f"{name}_Platibanda", (0.0, 0.0, height + parapet_h * 0.5), (w_u + 0.14, d_v + 0.14, parapet_h), mat_wall, parent=parent, collection=col)
        add_box(f"{name}_Cornice", (0.0, 0.0, height + parapet_h + 0.08), (w_u + 0.28, d_v + 0.28, 0.16), mats["white"], parent=parent, collection=col)
        # Concealed pitched roof behind platibanda
        ridge_h = min(1.8, min(w_u, d_v) * 0.16)
        add_box(f"{name}_InnerRoof", (0.0, 0.0, height + ridge_h * 0.45), (w_u - 0.8, d_v - 0.8, 0.24), mat_roof, rot_x=math.radians(7.0), parent=parent, collection=col)
    elif roof_type == "gable":
        ridge_h = min(2.3, min(w_u, d_v) * 0.22)
        if w_u >= d_v:
            slope_d = math.hypot(d_v * 0.5 + 0.35, ridge_h)
            ang = math.atan2(ridge_h, d_v * 0.5 + 0.35)
            add_box(f"{name}_RoofA", (0.0, -d_v * 0.25, height + ridge_h * 0.5), (w_u + 0.35, slope_d, 0.20), mat_roof, rot_x=ang, parent=parent, collection=col)
            add_box(f"{name}_RoofB", (0.0, d_v * 0.25, height + ridge_h * 0.5), (w_u + 0.35, slope_d, 0.20), mat_roof, rot_x=-ang, parent=parent, collection=col)
        else:
            slope_w = math.hypot(w_u * 0.5 + 0.35, ridge_h)
            ang = math.atan2(ridge_h, w_u * 0.5 + 0.35)
            add_box(f"{name}_RoofA", (-w_u * 0.25, 0.0, height + ridge_h * 0.5), (slope_w, d_v + 0.35, 0.20), mat_roof, rot_y=-ang, parent=parent, collection=col)
            add_box(f"{name}_RoofB", (w_u * 0.25, 0.0, height + ridge_h * 0.5), (slope_w, d_v + 0.35, 0.20), mat_roof, rot_y=ang, parent=parent, collection=col)
    else:
        # Flat modern concrete parapet + blue Brazilian water tank
        add_box(f"{name}_Parapet", (0.0, 0.0, height + 0.35), (w_u + 0.18, d_v + 0.18, 0.70), mat_wall, parent=parent, collection=col)
        add_cylinder(f"{name}_Tank", (w_u * 0.18, -d_v * 0.18, height + 0.95), 0.65, 1.05, mats["blue_tank"], 8, parent=parent, collection=col)

    # Street-facing facade details
    is_u_face = face_dir in ("+u", "-u")
    s = 1.0 if face_dir in ("+u", "+v") else -1.0
    span = d_v if is_u_face else w_u
    half_depth = (w_u if is_u_face else d_v) * 0.5

    def place_on_face(tag, offset_along, z_pos, along_size, thick, z_size, mat, extra_out=0.06, rot_tilt=0.0):
        out = s * (half_depth + extra_out)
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

    # Front masonry muro + iron security fence (grade) for Pelotas houses
    if front_wall:
        place_on_face("FrontMuro", 0.0, 0.55, span, 0.22, 1.10, mat_wall, extra_out=1.65)
        place_on_face("FrontGradeTop", 0.0, 1.95, span, 0.06, 0.06, mats["steel_dark"], extra_out=1.65)
        for g_off in np.arange(-span * 0.46, span * 0.48, 0.95):
            place_on_face(f"GradeBar_{g_off:.1f}", float(g_off), 1.50, 0.05, 0.05, 0.90, mats["steel_dark"], extra_out=1.65)

    if awning_mat is not None:
        place_on_face("Awning", 0.0, 2.85, span * 0.90, 1.45, 0.14, awning_mat, extra_out=0.72, rot_tilt=math.radians(14))

    if sign_text:
        sign_z = min(height - 0.50, 3.50 if floors == 1 else 3.70)
        board_w = min(span * 0.92, 11.5)
        place_on_face("SignBoard", 0.0, sign_z, board_w, 0.22, 1.00, sign_bg or mats["black"], extra_out=0.16)
        txt_size = min(0.58, (board_w * 0.90) / max(6, len(sign_text) * 0.68))
        if is_u_face:
            txt_loc = (s * (half_depth + 0.30), 0.0, sign_z)
            txt_rot = (math.pi / 2.0, 0.0, math.pi / 2.0 if s > 0 else -math.pi / 2.0)
        else:
            txt_loc = (0.0, s * (half_depth + 0.30), sign_z)
            txt_rot = (math.pi / 2.0, 0.0, math.pi if s > 0 else 0.0)
        add_3d_text(f"{name}_SignText", sign_text, txt_loc, txt_rot, txt_size, mats["white"], extrude=0.03, parent=parent, collection=col)

    return parent


def build_modern_north_complex(mats, col):
    """
    EXACTLY TWO TWIN MODERN APARTMENT TOWERS behind the North goal (verified in 759 R. Dr. João Pessoa
    Street View jul. de 2026 & satellite photo!):
    - Shared ~5.2m weathered grey concrete parking/commercial podium (dark recessed ground floor on R. João Pessoa)
    - TWO distinct twin towers separated by a clear ~10m open sky gap (NOT 3 towers!):
      * West Tower (fronting R. Dr. João Pessoa, recessed cleanly at u = -55.4)
      * East Tower (behind center/east of North goal, with rooftop solar panels on eastern section)
    - 5 balcony floors per tower (~21.5m total height + small rooftop penthouse & twin chimney vents),
      light grey/white stucco, continuous glass-railing balconies facing stadium & R. Gen. Neto,
      Studio Xavante entrance canopy & red-brick sidewalk trim along R. General Neto.
    """
    # Flush directly against the back of Arquibancada Norte (v = +71.8) up to Rua General Neto (v = +134.0)!
    # Center v = (71.8 + 134.0) / 2 = +102.9, podium depth = 62.2m -> ZERO gap to the North Stand!
    cx, cy = local_to_world(-24.0, 102.9)
    parent = bpy.data.objects.new("North_Modern_Complex", None)
    col.objects.link(parent)
    parent.location = Vector((cx, cy, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, -PITCH_AZIMUTH_RAD), "XYZ")

    # Shared weathered grey concrete podium (u in [-55.4, +7.4] -> w=62.8m, v in [+71.8, +134.0] -> d=62.2m)
    podium_top = 6.2
    podium_d = 62.2
    add_box("Complex_Podium", (0.0, 0.0, podium_top * 0.5), (62.8, podium_d, podium_top), mats["concrete_weathered"], parent=parent, collection=col)
    # Dark charcoal recessed ground floor along R. Dr. João Pessoa (-u = -31.4)
    add_box("Complex_WestDarkGround", (-31.35, 0.0, 2.2), (0.35, podium_d - 2.0, 4.4), mats["apt_dark"], parent=parent, collection=col)
    # Normal wide recessed sidewalk slab along R. Dr. João Pessoa (stops cleanly south of R. General Neto!)
    add_box("Complex_WestSidewalk", (-34.3, 0.0, 0.07), (5.8, podium_d, 0.16), mats["sidewalk"], parent=parent, collection=col)

    # Rua General Neto (North face, +v = +31.1): dark-framed glass storefronts + STUDIO XAVANTE canopy
    north_face_y = podium_d * 0.5  # +31.1
    add_box("StudioX_GlassFront", (-2.0, north_face_y + 0.1, 2.0), (42.0, 0.18, 3.2), mats["glass_dark"], parent=parent, collection=col)
    add_box("StudioX_Canopy", (-6.0, north_face_y + 1.8, 3.95), (14.5, 3.2, 0.38), mats["white"], parent=parent, collection=col)
    add_3d_text("StudioX_Text", "STUDIO XAVANTE", (-6.0, north_face_y + 3.48, 3.95), (math.pi / 2.0, 0.0, math.pi), 0.56, mats["apt_dark"], extrude=0.04, parent=parent, collection=col)
    add_box("StudioX_BrickTrim", (0.0, north_face_y + 2.8, 0.16), (62.8, 0.85, 0.04), mats["exposed_brick"], parent=parent, collection=col, uv_scale=0.6)
    add_box("StudioX_Tactile", (0.0, north_face_y + 1.9, 0.165), (62.8, 0.35, 0.03), mats["yellow_road"], parent=parent, collection=col)

    # OSORIO CUSTOM SHOP on West face (-u = -31.4, facing Rua Dr. João Pessoa)
    add_box("Osorio_Glass", (-31.55, 16.0, 1.8), (0.18, 12.0, 2.8), mats["glass_dark"], parent=parent, collection=col)
    add_box("Osorio_SignBg", (-31.65, 16.0, 3.85), (0.25, 13.0, 1.05), mats["black"], parent=parent, collection=col)
    add_3d_text("Osorio_SignTxt", "OSORIO CUSTOM SHOP", (-31.82, 16.0, 3.85), (math.pi / 2.0, 0.0, -math.pi / 2.0), 0.56, mats["white"], extrude=0.03, parent=parent, collection=col)

    # EXACTLY TWO TWIN TOWERS WITH THE ~10m OPEN GAP BETWEEN THEM RESTORED,
    # AND BOTH FLUSH (COLADOS) RIGHT AGAINST THE BACK OF ARQUIBANCADA NORTE (v = +71.8)!
    # South face of both towers: 102.9 - 3.0 - 28.0 = +71.9m (zero gap to North Stand back wall at +71.8m!)
    num_floors = 9
    floor_h = 3.2
    tower_h = num_floors * floor_h  # 28.8m -> top at 35.0m (6+ full floors above North Stand!)
    towers = [
        ("Tower_West", -19.2, -3.0, 23.5, 56.0, tower_h, False),
        ("Tower_East", 15.6, -2.8, 25.5, 55.6, tower_h, True),
    ]
    for tname, tu, tv, tw, td, th, has_solar in towers:
        # Main light warm-grey / off-white stucco tower core
        add_box(f"{tname}_Core", (tu, tv, podium_top + th * 0.5), (tw, td, th), mats["concrete"], parent=parent, collection=col)
        # Clean top cornice parapet
        add_box(f"{tname}_TopParapet", (tu, tv, podium_top + th + 0.45), (tw + 0.3, td + 0.3, 0.90), mats["white"], parent=parent, collection=col)
        # Compact rooftop penthouse/elevator volume + twin vertical chimney vents
        add_box(f"{tname}_Penthouse", (tu, tv + 4.0, podium_top + th + 1.8), (tw * 0.48, td * 0.32, 2.4), mats["concrete"], parent=parent, collection=col)
        add_box(f"{tname}_Vent1", (tu + 1.4, tv - td * 0.34, podium_top + th + 2.0), (0.55, 0.55, 2.6), mats["concrete_weathered"], parent=parent, collection=col)
        add_box(f"{tname}_Vent2", (tu + 2.2, tv - td * 0.34, podium_top + th + 1.6), (0.45, 0.45, 1.9), mats["concrete_weathered"], parent=parent, collection=col)

        # 9 residential floors (6+ full floors clearly visible above North Stand's top parapet!)
        for fl in range(num_floors):
            fz_bot = podium_top + fl * floor_h
            fz_mid = fz_bot + floor_h * 0.5
            for side_v in (-1.0, 1.0):
                by = tv + side_v * (td * 0.5)
                # Recessed dark glazing behind balcony
                add_box(f"{tname}_Glass_{side_v:+.0f}_{fl}", (tu, by + side_v * 0.08, fz_mid), (tw - 1.6, 0.16, floor_h - 0.55), mats["glass_dark"], parent=parent, collection=col)
                # Projecting horizontal white floor slab
                add_box(f"{tname}_Slab_{side_v:+.0f}_{fl}", (tu, by + side_v * 0.72, fz_bot + 0.14), (tw + 0.2, 1.45, 0.28), mats["white"], parent=parent, collection=col)
                # Translucent/light-tinted glass balcony railing + slim top metal rail
                add_box(f"{tname}_BalcGlass_{side_v:+.0f}_{fl}", (tu, by + side_v * 1.38, fz_bot + 0.72), (tw - 0.6, 0.07, 0.96), mats["balcony_glass"], parent=parent, collection=col)
                add_box(f"{tname}_BalcTopRail_{side_v:+.0f}_{fl}", (tu, by + side_v * 1.38, fz_bot + 1.22), (tw - 0.4, 0.09, 0.07), mats["white"], parent=parent, collection=col)
            # Side square windows in neat vertical columns on West side of BOTH towers (visible in 759 R. Dr. João Pessoa photo!)
            for w_off in (-18.0, -9.0, 0.0, 9.0, 18.0):
                add_box(f"{tname}_SideWinW_{fl}_{w_off:.0f}", (tu - tw * 0.5 - 0.08, tv + w_off, fz_mid), (0.14, 2.2, 1.45), mats["glass_dark"], parent=parent, collection=col)
                add_box(f"{tname}_SideFrameW_{fl}_{w_off:.0f}", (tu - tw * 0.5 - 0.05, tv + w_off, fz_mid), (0.08, 2.45, 1.68), mats["white"], parent=parent, collection=col)

        # Vertical framing columns along South & North balcony edges (matching photo!)
        for col_frac in (-0.48, -0.16, 0.16, 0.48):
            cx_col = tu + col_frac * tw
            for side_v in (-1.0, 1.0):
                by = tv + side_v * (td * 0.5 + 1.28)
                add_box(f"{tname}_Col_{side_v:+.0f}_{col_frac:.2f}", (cx_col, by, podium_top + th * 0.5), (0.48, 0.48, th), mats["white"], parent=parent, collection=col)

        # Rooftop solar panel arrays on East Tower (verified in Google Maps satellite!)
        if has_solar:
            roof_z = podium_top + th + 0.40
            for r_i, sy in enumerate(np.arange(tv - td * 0.36, tv + td * 0.36, 4.4)):
                add_box(f"{tname}_Solar_{r_i}", (tu + 3.5, float(sy), roof_z + 0.45), (tw * 0.62, 2.5, 0.10), mats["solar_panel"], rot_x=math.radians(-16), parent=parent, collection=col, uv_scale=0.35)


def build_gas_station_ne(mats, col):
    """
    Real NE Corner Gas Station (Street View jul. de 2026!):
    Positioned strictly INSIDE the NE lot (u in [+9.0, +29.0], v in [+106.5, +130.5]) so NOTHING
    encroaches on Rua General Neto (v >= 136.9) or Rua Xavier Ferreira (u >= 32.4 at top)!
    """
    wx, wy = local_to_world(19.0, 118.5)
    parent = bpy.data.objects.new("Posto_RodOil_NE", None)
    col.objects.link(parent)
    parent.location = Vector((wx, wy, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, -PITCH_AZIMUTH_RAD), "XYZ")

    # Concrete forecourt slab (strictly inside lot bounds!)
    add_box("Posto_Pad", (0.0, 0.0, 0.04), (20.0, 24.0, 0.14), mats["concrete"], parent=parent, collection=col)

    # White canopy with red fascia + cream/beige accent trim
    canopy_z = 5.6
    add_box("Posto_Canopy", (0.5, 2.5, canopy_z), (14.8, 11.4, 0.95), mats["white"], parent=parent, collection=col)
    add_box("Posto_CanopyRed", (0.5, 2.5, canopy_z + 0.25), (15.0, 11.6, 0.38), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_CanopyCream", (0.5, 2.5, canopy_z - 0.18), (14.95, 11.55, 0.20), mats["building_cream"], parent=parent, collection=col)
    for lx in (-4.0, 0.5, 5.0):
        add_box(f"Posto_UnderLight_{lx}", (lx, 2.5, canopy_z - 0.50), (1.2, 8.2, 0.08), mats["lamp"], parent=parent, collection=col)

    # 4 DARK CHARCOAL STEEL COLUMNS + 3 pump islands + yellow bollards
    for px in (-4.0, 5.0):
        for py in (-0.6, 5.6):
            add_box(f"Posto_Col_{px}_{py}", (px, py, canopy_z * 0.5), (0.55, 0.55, canopy_z), mats["apt_dark"], parent=parent, collection=col)
    for ix, px in enumerate((-4.0, 0.5, 5.0)):
        add_box(f"Posto_Island_{ix}", (px, 2.5, 0.22), (1.20, 5.8, 0.24), mats["concrete_dark"], parent=parent, collection=col)
        for by in (-0.3, 5.3):
            add_cylinder(f"Posto_Bollard_{ix}_{by}", (px, by, 0.60), 0.10, 0.85, mats["yellow_stair"], 6, parent=parent, collection=col)
        for py in (0.9, 4.1):
            add_box(f"Posto_PumpBody_{ix}_{py}", (px, py, 1.15), (0.80, 0.52, 1.75), mats["red_brasil"], parent=parent, collection=col)
            add_box(f"Posto_PumpDisp_{ix}_{py}", (px, py, 1.48), (0.84, 0.40, 0.52), mats["white"], parent=parent, collection=col)
            add_box(f"Posto_PumpTop_{ix}_{py}", (px, py, 1.92), (0.82, 0.55, 0.18), mats["yellow_stair"], parent=parent, collection=col)

    # Convenience store + raised dark outdoor deck with 3 wooden picnic/bistro tables
    add_box("Posto_Shop", (-1.0, -8.5, 2.3), (14.0, 5.6, 4.6), mats["white"], parent=parent, collection=col)
    add_box("Posto_ShopTrim", (-1.0, -5.65, 4.25), (14.2, 0.28, 0.72), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_ShopGlass", (-1.0, -5.68, 1.75), (11.0, 0.15, 2.6), mats["glass_dark"], parent=parent, collection=col)
    add_box("Posto_Deck", (-1.0, -4.0, 0.24), (10.8, 2.8, 0.28), mats["apt_dark"], parent=parent, collection=col)
    for tx in (-4.4, -1.0, 2.4):
        add_box(f"Posto_TableTop_{tx}", (tx, -4.0, 0.96), (1.30, 0.82, 0.08), mats["wood_timber"], parent=parent, collection=col)
        add_box(f"Posto_TableBenchA_{tx}", (tx, -4.60, 0.64), (1.30, 0.28, 0.06), mats["wood_timber"], parent=parent, collection=col)
        add_box(f"Posto_TableBenchB_{tx}", (tx, -3.40, 0.64), (1.30, 0.28, 0.06), mats["wood_timber"], parent=parent, collection=col)
        add_box(f"Posto_TableLeg_{tx}", (tx, -4.0, 0.64), (0.14, 0.72, 0.58), mats["steel_dark"], parent=parent, collection=col)

    add_3d_text("Posto_RodOil_N", "RodOil  •  POSTO DO BRASIL", (0.5, 8.42, canopy_z + 0.16), (math.pi / 2.0, 0.0, math.pi), 0.50, mats["white"], extrude=0.04, parent=parent, collection=col)
    add_3d_text("Posto_RodOil_E", "RodOil", (8.12, 2.5, canopy_z + 0.16), (math.pi / 2.0, 0.0, math.pi / 2.0), 0.68, mats["white"], extrude=0.04, parent=parent, collection=col)

    # Corner price totem strictly INSIDE the NE lot corner (u = 27.6, v = 128.5 — well clear of both streets!)
    add_box("Posto_TotemBase", (8.6, 10.0, 4.2), (1.75, 0.55, 8.4), mats["white"], parent=parent, collection=col)
    add_box("Posto_TotemTopRed", (8.6, 10.0, 7.6), (1.80, 0.60, 1.7), mats["red_brasil"], parent=parent, collection=col)
    add_box("Posto_TotemYellow", (8.6, 10.0, 6.55), (1.78, 0.58, 0.45), mats["yellow_stair"], parent=parent, collection=col)
    add_box("Posto_TotemPanel", (8.6, 10.0, 4.4), (1.48, 0.62, 3.4), mats["black"], parent=parent, collection=col)
    add_3d_text("Posto_TotemTxt", "RodOil", (8.6, 10.35, 7.6), (math.pi / 2.0, 0.0, math.pi), 0.36, mats["white"], extrude=0.02, parent=parent, collection=col)


def add_tree(name, x, y, height, radius, mats, col, rng=None, palm=False):
    if palm:
        # Young Pelotas palm tree (seen along Canal do Pepino & RodOil!)
        add_cylinder(f"{name}_PalmTrunk", (x, y, height * 0.45), 0.16, height * 0.90, mats["trunk"], 6, collection=col)
        for ang_deg in range(0, 360, 60):
            rad = math.radians(ang_deg)
            fx = x + math.cos(rad) * radius * 0.65
            fy = y + math.sin(rad) * radius * 0.65
            add_box(f"NoCollide_{name}_Frond_{ang_deg}", (fx, fy, height * 0.92), (radius * 1.4, 0.42, 0.12), mats["foliage"], rot_y=math.radians(18), rot_z=rad, collection=col)
        return
    add_cylinder(f"{name}_Trunk", (x, y, height * 0.30), max(0.18, radius * 0.11), height * 0.62, mats["trunk"], 6, collection=col)
    foliage_mat = mats["foliage_dark"] if (rng and rng.random() < 0.45) else mats["foliage"]
    for k, (ox, oy, oz, rf) in enumerate([(0.0, 0.0, height * 0.74, 1.0), (radius * 0.42, radius * 0.25, height * 0.66, 0.72), (-radius * 0.38, -radius * 0.22, height * 0.68, 0.75)]):
        add_icosphere(f"NoCollide_{name}_Leaf_{k}", (x + ox, y + oy, oz), radius * rf, foliage_mat, subdivisions=1, scale=(1.05, 1.0, 0.85), collection=col)


def add_vehicle(name, x, y, yaw, kind, paint_mat, mats, col):
    parent = bpy.data.objects.new(name, None)
    col.objects.link(parent)
    parent.location = Vector((x, y, 0.02))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")

    if kind == "bus":
        L, W, H = 10.6, 2.55, 3.05
        add_box(f"{name}_Body", (0.0, 0.0, 0.45 + H * 0.5), (L, W, H - 0.35), paint_mat, parent=parent, collection=col)
        add_box(f"{name}_Stripe", (0.0, 0.0, 1.15), (L + 0.04, W + 0.04, 0.36), mats["red_brasil"], parent=parent, collection=col)
        add_box(f"{name}_WinSide", (0.2, 0.0, 2.15), (L - 1.2, W + 0.05, 0.95), mats["glass_dark"], parent=parent, collection=col)
        add_box(f"{name}_WinFront", (L * 0.5 + 0.02, 0.0, 2.05), (0.08, W - 0.25, 1.25), mats["glass_dark"], parent=parent, collection=col)
        wheel_xs, wheel_r = (-3.2, 3.1), 0.48
    elif kind == "truck":
        L, W = 6.8, 2.35
        add_box(f"{name}_Cargo", (-1.1, 0.0, 1.85), (4.5, W, 2.45), mats["white"], parent=parent, collection=col)
        add_box(f"{name}_Cab", (2.15, 0.0, 1.45), (2.1, W - 0.15, 1.75), paint_mat, parent=parent, collection=col)
        add_box(f"{name}_Windshield", (3.22, 0.0, 1.72), (0.08, W - 0.35, 0.85), mats["glass_dark"], parent=parent, collection=col)
        wheel_xs, wheel_r = (-2.1, 2.0), 0.44
    else:
        is_suv = kind == "suv"
        L, W = (4.55, 1.92) if is_suv else (4.25, 1.78)
        body_h, cab_l, cab_h = (0.82, 2.45, 0.72) if is_suv else (0.68, 2.05, 0.58)
        add_box(f"{name}_Body", (0.0, 0.0, 0.32 + body_h * 0.5), (L, W, body_h), paint_mat, parent=parent, collection=col)
        add_box(f"{name}_Cabin", (-0.25, 0.0, 0.32 + body_h + cab_h * 0.45), (cab_l, W - 0.18, cab_h), paint_mat, parent=parent, collection=col)
        add_box(f"{name}_Glass", (-0.25, 0.0, 0.32 + body_h + cab_h * 0.45), (cab_l + 0.06, W - 0.12, cab_h * 0.72), mats["glass_dark"], parent=parent, collection=col)
        add_box(f"{name}_HeadL", (L * 0.5 + 0.02, -W * 0.34, 0.68), (0.06, 0.34, 0.18), mats["lamp"], parent=parent, collection=col)
        add_box(f"{name}_HeadR", (L * 0.5 + 0.02, W * 0.34, 0.68), (0.06, 0.34, 0.18), mats["lamp"], parent=parent, collection=col)
        add_box(f"{name}_Tail", (-L * 0.5 - 0.02, 0.0, 0.70), (0.06, W * 0.82, 0.16), mats["red_brasil"], parent=parent, collection=col)
        wheel_xs, wheel_r = (-L * 0.30, L * 0.30), (0.35 if is_suv else 0.31)

    for wx_o in wheel_xs:
        for wy_o in (-W * 0.48, W * 0.48):
            add_cylinder(f"{name}_Wheel_{wx_o:.1f}_{wy_o:.1f}", (wx_o, wy_o, wheel_r), wheel_r, 0.24, mats["tire"], 8, rot=(math.pi / 2.0, 0.0, 0.0), parent=parent, collection=col)


def add_person(name, x, y, z_ground, yaw, shirt_mat, pants_mat, skin_mat, mats, col, xavante_fan=False):
    parent = bpy.data.objects.new(name, None)
    col.objects.link(parent)
    parent.location = Vector((x, y, z_ground))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")
    add_box(f"NoCollide_{name}_LegL", (0.0, -0.10, 0.42), (0.16, 0.15, 0.84), pants_mat, parent=parent, collection=col)
    add_box(f"NoCollide_{name}_LegR", (0.0, 0.10, 0.42), (0.16, 0.15, 0.84), pants_mat, parent=parent, collection=col)
    torso_mat = mats["red_brasil"] if xavante_fan else shirt_mat
    add_box(f"NoCollide_{name}_Torso", (0.0, 0.0, 1.14), (0.24, 0.42, 0.62), torso_mat, parent=parent, collection=col)
    if xavante_fan:
        add_box(f"NoCollide_{name}_Band", (0.0, 0.0, 1.14), (0.26, 0.43, 0.16), mats["black"], parent=parent, collection=col)
    add_box(f"NoCollide_{name}_ArmL", (0.0, -0.28, 1.12), (0.13, 0.12, 0.56), torso_mat, parent=parent, collection=col)
    add_box(f"NoCollide_{name}_ArmR", (0.0, 0.28, 1.12), (0.13, 0.12, 0.56), torso_mat, parent=parent, collection=col)
    add_icosphere(f"NoCollide_{name}_Head", (0.0, 0.0, 1.60), 0.14, skin_mat, subdivisions=1, parent=parent, collection=col)


def build_surrounding_buildings_and_pois(mats, col):
    """Maps CONTIGUOUS wall-to-wall Pelotas rowhouses, real Street-View facades, shops, church, trees, vehicles & people."""
    rng = np.random.default_rng(2026)

    # 1. Studio Xavante 4-Wing Modern Complex (North of North Stand)
    build_modern_north_complex(mats, col)

    # 2. NE Corner RodOil / Posto do Brasil Gas Station
    build_gas_station_ne(mats, col)

    # 3. WEST BLOCK — Contiguous Wall-to-Wall Pelotas Streetscape across R. Dr. João Pessoa!
    # Verified in Street View jul. de 2026 (including final_step_184.png!):
    # - 4-story beige ceramic-tiled apartment building with Bendito Açaí & brown roll-up shutters
    # - 1-story dark charcoal building with RED vertical accent stripes opposite Pavilhão Social
    # - 1-story terracotta exposed-brick platibanda shop & 2-story grey recessed-balcony house
    # - Contiguous rowhouses with platibandas & iron gates on SW block
    west_row_front = [
        # North of R. Sete de Setembro (v in [+52..+136], contiguous!)
        ("W_TcheFarmacias", -81.5, 128.0, 14.5, 16.0, 5.2, mats["white"], mats["roof_metal_dark"], "platibanda", "+u", "TCHE FARMACIAS", mats["blue_sign"], mats["blue_sign"], mats["metal_roof"], None, False, False, 1, 0.0),
        ("W_RowN1", -81.5, 111.0, 14.5, 18.0, 6.2, mats["building_cream"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, mats["shutter_brown"], None, False, True, 2, 0.0),
        ("W_RowN2", -81.5, 93.0, 14.5, 18.0, 5.4, mats["wall_salmon"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, mats["metal_roof"], None, False, False, 1, 0.0),
        # 3-story sage-green & white building visible on the left of 759 R. Dr. João Pessoa Street View!
        ("W_SageGreen3F", -81.5, 67.0, 15.0, 32.0, 9.8, mats["sage_green"], mats["concrete_dark"], "flat", "+u", None, None, None, None, mats["white"], True, False, 3, 0.0),
        # Mid-block between R. Sete de Setembro (v=+43.6) and R. Princesa Isabel (v=-71.9) — EXACT STREET VIEW MATCH!
        ("W_RowMid1_Grey2F", -81.5, 29.0, 14.5, 14.0, 6.8, mats["concrete"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, mats["steel_dark"], None, False, True, 2, 0.0),
        ("W_RowMid2_BrickShop", -81.5, 15.5, 14.5, 13.0, 4.6, mats["exposed_brick"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, mats["black"], None, False, False, 1, 0.48),
        # 4-STORY SQUARE BEIGE CERAMIC-TILED BUILDING (Bendito Açaí at ground level — visible right side of final_step_184.png!)
        ("W_BeigeTile4F_Bendito", -82.0, -1.0, 15.5, 20.0, 13.2, mats["beige_tile"], mats["concrete_dark"], "flat", "+u", "BENDITO ACAI", mats["purple_sign"], mats["purple_sign"], mats["shutter_brown"], None, False, False, 4, 0.25),
        # 1-STORY DARK CHARCOAL COMMERCIAL BUILDING WITH RED VERTICAL STRIPES (exact match to final_step_184.png!)
        ("W_CharcoalRedStripes", -81.5, -23.5, 14.5, 25.0, 4.5, mats["apt_dark"], mats["roof_metal_dark"], "platibanda", "+u", "MANU KIDS FESTAS", mats["black"], None, mats["steel_dark"], mats["red_brasil"], False, False, 1, 0.0),
        # BAR XAVANTE — Verified in final_step_298.png directly across R. Dr. João Pessoa from Pavilhão Social / SW Entrance!
        ("W_BarXavante_Opp", -81.5, -49.5, 14.5, 27.0, 4.8, mats["concrete_dark"], mats["roof_metal_dark"], "platibanda", "+u", "BAR XAVANTE", mats["red_brasil"], None, mats["metal_roof"], mats["red_brasil"], False, False, 1, 0.0),
        # South of R. Princesa Isabel (v in [-138..-82], contiguous wall-to-wall!)
        ("W_PadariaBrasil", -81.5, -90.0, 14.5, 16.0, 5.4, mats["building_cream"], mats["roof_terracotta"], "platibanda", "+u", "PADARIA BRASIL", mats["wall_ochre"], mats["red_brasil"], mats["shutter_brown"], None, False, False, 2, 0.0),
        ("W_RowS1", -81.5, -106.5, 14.5, 17.0, 6.2, mats["wall_peach"], mats["roof_terracotta"], "platibanda", "+u", None, None, None, None, None, True, True, 2, 0.0),
        ("W_BarDaButui", -81.5, -124.5, 14.5, 19.0, 5.0, mats["white"], mats["roof_terracotta"], "platibanda", "+u", "BAR DA BUTUI", mats["black"], mats["yellow_stair"], mats["metal_roof"], None, False, False, 1, 0.0),
    ]
    for s in west_row_front:
        add_pelotas_building(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], mats, col, roof_type=s[8], face_dir=s[9], sign_text=s[10], sign_bg=s[11], awning_mat=s[12], shutter_mat=s[13], accent_stripes_mat=s[14], front_wall=s[15], balcony=s[16], floors=s[17], wall_uv=s[18])

    # Second-row urban depth behind West frontage (JK Quitinetes + Gás da Balsa + contiguous roofs)
    add_pelotas_building("W_GasDaBalsa", -104.0, 22.0, 16.0, 16.0, 4.8, mats["building_cream"], mats["roof_metal_dark"], mats, col, roof_type="platibanda", face_dir="+u", sign_text="GAS DA BALSA 24H", sign_bg=mats["blue_sign"], floors=1)
    add_pelotas_building("W_JKQuitinetes", -104.0, -4.0, 16.5, 22.0, 11.8, mats["building_cream"], mats["concrete_dark"], mats, col, roof_type="flat", face_dir="+u", sign_text="JK QUITINETES", sign_bg=mats["steel_dark"], balcony=True, floors=4)
    for idx, (bv, bw, bh, mw) in enumerate(((-122, 20, 5.4, mats["wall_salmon"]), (-98, 22, 6.2, mats["white"]), (-48, 24, 5.8, mats["building_cream"]), (64, 20, 5.6, mats["wall_ochre"]), (92, 24, 6.4, mats["white"]), (118, 22, 5.5, mats["wall_peach"]))):
        add_pelotas_building(f"W_Back_{idx}", -104.0, float(bv), 16.0, float(bw), bh, mw, mats["roof_terracotta"], mats, col, roof_type="gable", face_dir="+u", floors=1 + (idx % 2))

    # 4. NORTH SIDE OF RUA GENERAL NETO — Contiguous wall-to-wall shops stopping cleanly at u <= +16.25
    # (completely clear of Rua Xavier Ferreira which enters at u = +19.8..+24.4 at v = +160..+167!)
    north_row = [
        ("N_RowW2", -88.0, 160.0, 18.0, 14.0, 6.2, mats["wall_salmon"], mats["roof_terracotta"], "platibanda", "-v", None, None, None, mats["metal_roof"], 2, 0.0),
        ("N_RowW1", -47.0, 160.0, 16.0, 14.0, 6.4, mats["building_cream"], mats["roof_terracotta"], "platibanda", "-v", None, None, None, mats["steel_dark"], 2, 0.0),
        ("N_PastelariaNeto", -31.0, 160.0, 16.0, 14.0, 4.8, mats["wall_ochre"], mats["roof_terracotta"], "platibanda", "-v", "PASTELARIA DA NETO", mats["red_brasil"], mats["yellow_stair"], mats["metal_roof"], 1, 0.0),
        ("N_Lorenzeto", -15.5, 160.0, 15.0, 14.0, 5.2, mats["exposed_brick"], mats["roof_metal_dark"], "platibanda", "-v", "LORENZETO BIKES", mats["blue_sign"], mats["blue_sign"], mats["steel_dark"], 1, 0.45),
        ("N_ParadaBeer", -0.5, 160.0, 15.0, 14.0, 5.4, mats["white"], mats["roof_metal_dark"], "platibanda", "-v", "PARADA BEER", mats["black"], mats["yellow_stair"], mats["black"], 2, 0.0),
        ("N_GagoLanches", 11.5, 160.0, 9.5, 14.0, 5.8, mats["building_cream"], mats["roof_terracotta"], "platibanda", "-v", "GAGO LANCHES", mats["black"], None, mats["metal_roof"], 2, 0.0),
    ]
    for s in north_row:
        add_pelotas_building(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], mats, col, roof_type=s[8], face_dir=s[9], sign_text=s[10], sign_bg=s[11], awning_mat=s[12], shutter_mat=s[13], floors=s[14], wall_uv=s[15])

    # 5. SOUTH BLOCK — Street View Verified!
    # 5a. BAR ESTRELA DALVA immediately south of recessed SW entrance (aligned on SAME recessed setback u = -55.4!)
    add_pelotas_building("SW_BarEstrelaDalva", -48.4, -81.0, 14.0, 14.0, 4.6, mats["white"], mats["roof_terracotta"], mats, col, roof_type="platibanda", face_dir="-u", sign_text="BAR ESTRELA DALVA", sign_bg=mats["red_brasil"], awning_mat=None, shutter_mat=mats["white"], floors=1)
    add_pelotas_building("SW_CRSolucoes", -49.5, -97.0, 14.0, 18.0, 5.2, mats["white"], mats["roof_terracotta"], mats, col, roof_type="platibanda", face_dir="-u", sign_text="CR SOLUCOES", sign_bg=mats["blue_sign"], shutter_mat=mats["steel_dark"], floors=1)
    add_pelotas_building("SW_DetalhamentoMartins", -49.5, -116.0, 14.0, 20.0, 5.0, mats["concrete"], mats["roof_metal_dark"], mats, col, roof_type="platibanda", face_dir="-u", sign_text="DETALHAMENTO MARTINS", sign_bg=mats["black"], awning_mat=mats["red_brasil"], shutter_mat=mats["steel_dark"], floors=1)
    # Recessed sidewalk strip in front of Bar Estrela Dalva -> Barão de Butuí
    sw_sw_x, sw_sw_y = local_to_world(-58.3, -104.0)
    add_box("SW_RecessedSidewalk", (sw_sw_x, sw_sw_y, 0.07), (5.8, 62.0, 0.16), mats["sidewalk"], rot_z=-PITCH_AZIMUTH_RAD, collection=col)

    # 5b. CONTIGUOUS 1-story Pelotas casas geminadas backing onto South Stand along NORTH side of Rua Barão de Butuí!
    # (Street View: orange exposed-brick platibanda, white stucco w/ dark brown garage, grey stucco w/ arched windows, pink hipped-roof, plus SE sky-blue shop!)
    south_north_row = [
        ("S_NRow1_Brick", -37.0, -129.0, 17.0, 16.0, 4.6, mats["exposed_brick"], mats["roof_terracotta"], "platibanda", "-v", None, None, None, mats["shutter_brown"], True, 1, 0.45),
        ("S_NRow2_White", -20.0, -129.0, 17.0, 16.0, 4.8, mats["white"], mats["roof_terracotta"], "gable", "-v", None, None, None, mats["shutter_brown"], True, 1, 0.0),
        ("S_NRow3_Grey", -3.0, -129.0, 17.0, 16.0, 4.8, mats["concrete"], mats["roof_terracotta"], "gable", "-v", None, None, None, mats["white"], True, 1, 0.0),
        ("S_NRow4_Leka", 14.0, -128.5, 17.0, 16.0, 4.6, mats["wall_pink"], mats["roof_terracotta"], "gable", "-v", "LEKA LANCHES", mats["red_brasil"], mats["yellow_stair"], mats["metal_roof"], False, 1, 0.0),
        ("S_NRow5_Cream", 31.0, -128.0, 17.0, 16.0, 4.8, mats["building_cream"], mats["roof_terracotta"], "platibanda", "-v", None, None, None, mats["shutter_brown"], True, 1, 0.0),
        ("S_NRow6_Garage", 48.0, -127.5, 17.0, 16.0, 4.4, mats["white"], mats["roof_metal_dark"], "platibanda", "-v", None, None, None, mats["white"], False, 1, 0.0),
        # Small SKY-BLUE 1-story shop at SE corner next to vacant grassy lot (exact Street View detail!)
        ("S_NRow7_SkyBlue", 64.5, -127.0, 16.0, 15.0, 4.2, mats["sky_blue"], mats["roof_terracotta"], "platibanda", "-v", None, None, None, mats["steel_dark"], False, 1, 0.0),
    ]
    for s in south_north_row:
        add_pelotas_building(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], mats, col, roof_type=s[8], face_dir=s[9], sign_text=s[10], sign_bg=s[11], awning_mat=s[12], shutter_mat=s[13], front_wall=s[14], floors=s[15], wall_uv=s[16])

    # Mid-block rowhouses directly behind South Stand (filling lot depth cleanly)
    for idx, (bu, mw) in enumerate(((-30, mats["building_cream"]), (-12, mats["wall_ochre"]), (6, mats["white"]))):
        add_pelotas_building(f"S_InnerBack_{idx}", float(bu), -106.0, 18.0, 18.0, 5.2, mw, mats["roof_terracotta"], mats, col, roof_type="gable", face_dir="-v", floors=1)

    # 5c. SOUTH OPPOSITE SIDE of Rua Barão de Butuí: Contiguous 2-story sobrados & 1-story homes (peach, cream, white, cantilevered balconies & iron grades!)
    south_opp_row = [
        ("S_Opp1", -52.0, -163.5, 18.0, 15.0, 6.8, mats["wall_peach"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, True, 2),
        ("S_Opp2_ComMartins", -33.5, -163.5, 19.0, 15.0, 6.6, mats["white"], mats["roof_metal_dark"], "platibanda", "+v", "COMERCIAL MARTINS", mats["blue_sign"], mats["blue_sign"], False, True, 2),
        ("S_Opp3", -14.5, -163.5, 19.0, 15.0, 4.8, mats["building_cream"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, False, 1),
        ("S_Opp4", 4.5, -163.0, 19.0, 15.0, 7.0, mats["wall_peach"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, True, 2),
        ("S_Opp5", 43.0, -162.0, 19.0, 15.0, 6.4, mats["white"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, True, 2),
        ("S_Opp6", 62.5, -161.5, 20.0, 15.0, 5.2, mats["building_cream"], mats["roof_terracotta"], "gable", "+v", None, None, None, True, False, 1),
        ("S_Opp7", 82.5, -161.0, 20.0, 15.0, 6.8, mats["wall_salmon"], mats["roof_terracotta"], "platibanda", "+v", None, None, None, True, True, 2),
        ("S_Opp8", 103.0, -160.5, 21.0, 15.0, 5.0, mats["white"], mats["roof_metal_dark"], "platibanda", "+v", None, None, None, True, False, 1),
    ]
    for s in south_opp_row:
        add_pelotas_building(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], mats, col, roof_type=s[8], face_dir=s[9], sign_text=s[10], sign_bg=s[11], awning_mat=s[12], front_wall=s[13], balcony=s[14], floors=s[15])

    # 6. EAST BANK (Across Canal do Pepino & Av. JK — Street View Verified!)
    # Includes: white/grey gable-roofed church with gable cross, bright cobalt-blue 1-story buildings,
    # 3-story mustard-yellow corner apartment building, Pac Man Lanches, Boteco do Guga, Minimercado Behling!
    east_yaw = math.radians(-4.0)
    # White/grey gable-roofed church (Centro Filadélfia area) with gable cross!
    church = add_pelotas_building("E_Church_Filadelfia", 136.0, 96.0, 18.0, 22.0, 7.2, mats["white"], mats["concrete_dark"], mats, col, roof_type="gable", face_dir="-u", sign_text="CENTRO FILADELFIA", sign_bg=mats["blue_sign"], floors=2, world_coords=True, custom_yaw=east_yaw)
    add_box("E_Church_CrossV", (-9.15, 0.0, 8.6), (0.14, 0.24, 2.2), mats["white"], parent=church, collection=col)
    add_box("E_Church_CrossH", (-9.15, 0.0, 9.0), (0.14, 1.35, 0.24), mats["white"], parent=church, collection=col)

    east_buildings = [
        ("E_Cobalt1", 136.0, 68.0, 15.0, 16.0, 4.8, mats["cobalt_blue"], mats["roof_metal_dark"], "platibanda", "-u", None, None, None, 1),
        ("E_PacManLanches", 136.5, 44.0, 15.0, 16.0, 5.2, mats["wall_ochre"], mats["roof_metal_dark"], "platibanda", "-u", "PAC MAN LANCHES", mats["red_brasil"], mats["yellow_stair"], 1),
        ("E_Cobalt2", 138.0, 18.0, 15.0, 18.0, 4.6, mats["cobalt_blue"], mats["roof_terracotta"], "platibanda", "-u", None, None, None, 1),
        # 3-story mustard-yellow corner apartment building (verified in Street View across Av. JK!)
        ("E_MustardApt3F", 140.0, -10.0, 16.0, 18.0, 10.2, mats["mustard_yellow"], mats["concrete_dark"], "flat", "-u", None, None, None, 3),
        ("E_BotecoDoGuga", 142.0, -52.0, 15.0, 16.0, 4.9, mats["wall_salmon"], mats["roof_metal_dark"], "platibanda", "-u", "BOTECO DO GUGA", mats["black"], mats["red_brasil"], 1),
        ("E_MinimercadoBehling", 144.0, -76.0, 16.0, 18.0, 5.4, mats["white"], mats["roof_metal_dark"], "platibanda", "-u", "MINIMERCADO BEHLING", mats["blue_sign"], mats["yellow_stair"], 1),
        ("E_House3", 146.0, -104.0, 16.0, 20.0, 5.8, mats["building_cream"], mats["roof_terracotta"], "gable", "-u", None, None, None, 2),
        ("E_House4", 148.0, -135.0, 16.0, 20.0, 5.2, mats["wall_peach"], mats["roof_terracotta"], "platibanda", "-u", None, None, None, 1),
        ("E_House5", 150.0, -165.0, 16.0, 20.0, 5.6, mats["white"], mats["roof_terracotta"], "gable", "-u", None, None, None, 1),
    ]
    for s in east_buildings:
        add_pelotas_building(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], mats, col, roof_type=s[8], face_dir=s[9], sign_text=s[10], sign_bg=s[11], awning_mat=s[12], floors=s[13], world_coords=True, custom_yaw=east_yaw)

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
            if abs(py - 121.0) < 14.0 or abs(py + 189.0) < 15.0 or abs(py + 2.0) < 7.0:
                continue
            for side in (-1.0, 1.0):
                tx = px + nx_v * side * float(rng.uniform(5.2, 7.0))
                ty = py + ny_v * side * float(rng.uniform(5.2, 7.0))
                is_palm = (tree_idx % 5 == 0)
                add_tree(f"Tree_Canal_{tree_idx}", tx, ty, float(rng.uniform(6.0, 9.5)), float(rng.uniform(2.5, 4.0)), mats, col, rng, palm=is_palm)
                tree_idx += 1

    # Young palm trees strictly inside Posto lot edge (completely off Rua Xavier Ferreira!)
    for (lu, lv) in ((30.5, 108.0), (30.5, 115.5)):
        wx, wy = local_to_world(lu, lv)
        add_tree(f"Palm_Posto_{tree_idx}", wx, wy, 5.2, 1.9, mats, col, rng, palm=True)
        tree_idx += 1

    # Large dense dark-green leafy tree cluster behind SE/South Stand (verified in Street View & Satellite!)
    for (lu, lv) in ((32, -88), (42, -92), (38, -100), (48, -98), (54, -90), (26, -95), (60, -82), (66, -72)):
        wx, wy = local_to_world(lu, lv)
        add_tree(f"Tree_SECluster_{tree_idx}", wx, wy, float(rng.uniform(8.2, 12.2)), float(rng.uniform(3.6, 5.2)), mats, col, rng)
        tree_idx += 1

    # NE Park trees across Canal
    for (wx, wy) in ((132, 145), (144, 152), (156, 148), (138, 164), (152, 166), (165, 158), (148, 138)):
        add_tree(f"Tree_NEPark_{tree_idx}", float(wx), float(wy), float(rng.uniform(8.5, 12.5)), float(rng.uniform(3.8, 5.4)), mats, col, rng)
        tree_idx += 1

    # Small street trees in sidewalk cutouts along R. Barão de Butuí & East ciclovia strip (strictly off asphalt!)
    for (lu, lv) in ((-40, -141), (-12, -141), (20, -140), (54, -139), (-96, 56), (-98, -88), (64, 18), (68, -22), (74, -46)):
        wx, wy = local_to_world(lu, lv)
        add_tree(f"Tree_Urban_{tree_idx}", wx, wy, float(rng.uniform(5.2, 8.0)), float(rng.uniform(2.2, 3.3)), mats, col, rng)
        tree_idx += 1

    # 8. VEHICLES (including angled cars parked under Pavilhão Social overhang just like final_step_184.png!)
    car_paints = [mats["white"], mats["car_silver"], mats["car_dark"], mats["car_blue"], mats["red_brasil"], mats["car_grey"]]
    jp_yaw = math.atan2(157.7 - (-117.4), -13.7 - (-112.8))
    gn_yaw = math.atan2(125.5 - 157.7, 80.3 - (-13.7))
    xf_yaw = math.atan2(-187.4 - 125.5, 98.1 - 80.3)

    v_idx = 0
    # Angled parking cars ONLY in the open northern underpass under the elevated ramp (v in [-16.5..-24.5], matching final_step_184.png!)
    for lv in (-16.5, -20.5, -24.5):
        wx, wy = local_to_world(-60.4, lv)
        add_vehicle(f"Car_PavAngled_{v_idx}", wx, wy, jp_yaw + math.radians(52), "suv" if v_idx == 0 else "car", mats["white"] if v_idx < 2 else car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1

    # Parallel parked cars along R. Dr. João Pessoa (strictly on asphalt, clear of corners, ramp & SW forecourt!)
    for lv, side_u in ((-105, -69.5), (-88, -69.5), (-44, -69.5), (-14, -69.5), (8, -69.5), (28, -62.5), (58, -69.5), (84, -62.5), (112, -69.5)):
        wx, wy = local_to_world(side_u, lv)
        add_vehicle(f"Car_JP_{v_idx}", wx, wy, jp_yaw + (0.0 if side_u > -66 else math.pi), "suv" if v_idx % 3 == 0 else "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1
    for lv in (-78, -2, 72):
        wx, wy = local_to_world(-65.5, lv)
        add_vehicle(f"Car_JP_Move_{v_idx}", wx, wy, jp_yaw, "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1

    # Matchday broadcast/service trucks in NW yard
    for lv in (30.0, 44.0):
        wx, wy = local_to_world(-50.0, lv)
        add_vehicle(f"Truck_NW_{v_idx}", wx, wy, jp_yaw, "truck", mats["red_brasil"] if v_idx % 2 == 0 else mats["car_blue"], mats, col)
        v_idx += 1

    # Cars refueling cleanly under repositioned RodOil / Posto do Brasil canopy (center u=19.0, v=118.5)
    for (lu, lv) in ((17.2, 121.0), (22.0, 121.0), (17.5, 115.0)):
        ox, oy = local_to_world(lu, lv)
        add_vehicle(f"Car_Posto_{v_idx}", ox, oy, gn_yaw + math.pi, "suv" if v_idx % 2 == 0 else "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1

    # Pelotas city bus + traffic on R. Xavier Ferreira, Av. JK, R. Gen. Neto & R. Barão de Butuí
    add_vehicle("Bus_XavierFerreira", 81.8, 72.0, xf_yaw, "bus", mats["white"], mats, col)
    for ty in (148.0, 18.0, -42.0, -118.0, -162.0):
        frac = (125.5 - ty) / (125.5 - (-187.4))
        tx = 80.3 + frac * (98.1 - 80.3) + (1.8 if v_idx % 2 == 0 else -1.8)
        add_vehicle(f"Car_XF_{v_idx}", tx, ty, xf_yaw, "suv" if v_idx % 3 == 0 else "car", car_paints[v_idx % len(car_paints)], mats, col)
        v_idx += 1
    for ty in (-150.0, -78.0, -10.0, 52.0, 105.0, 158.0):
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
        # Fans gathered in the RECESSED "ESTÁDIO BENTO FREITAS" checkerboard forecourt (u = -59..-57, v = -70..-53)
        (-58.2, -69.5), (-57.6, -64.8), (-58.8, -60.5), (-57.5, -56.0), (-59.4, -62.5),
        # Pedestrians WALKING UNDERNEATH THE PAVILHÃO SOCIAL inside the covered colonnade (u = -57.5, v = -48..-18)!
        (-57.6, -47.0), (-57.2, -41.0), (-58.0, -34.5), (-57.4, -27.0), (-57.8, -19.5),
        # Pedestrians on the RECESSED wide northern sidewalk past the ramp (u = -58.2)
        (-58.4, -5.0), (-57.8, 10.0), (-58.2, 26.0), (-58.0, 42.0),
        # Opposite sidewalk (Bar Xavante, Bendito Açaí, etc.)
        (-71.8, -56.0), (-72.2, -51.5), (-71.5, -47.0),
        (-71.8, -22.0), (-71.6, 2.5), (-72.0, 5.0), (-71.5, 22.0), (-71.8, 52.0),
        (-58.2, 118.0), (-58.6, 126.0), (-32.0, 149.5), (-8.0, 149.2), (16.0, 149.5),
        (-48.0, -142.0), (-22.0, -142.2), (12.0, -141.5), (42.0, -141.0),
    ]
    for (lu, lv) in crowd_local:
        wx, wy = local_to_world(lu, lv)
        add_person(f"Person_{p_idx}", wx, wy, 0.14, float(rng.uniform(0, 2 * math.pi)), shirts[p_idx % len(shirts)], pants[p_idx % len(pants)], skins[p_idx % len(skins)], mats, col, xavante_fan=(p_idx % 2 == 0))
        p_idx += 1
    posto_p1 = local_to_world(18.0, 117.5)
    posto_p2 = local_to_world(21.5, 118.5)
    posto_p3 = local_to_world(16.5, 114.5)
    for (wx, wy, wz) in [(posto_p1[0], posto_p1[1], 0.12), (posto_p2[0], posto_p2[1], 0.12), (posto_p3[0], posto_p3[1], 0.38), (75.8, 97.2, 0.15), (75.5, 99.4, 0.15), (120.5, 96.5, 0.15), (-84.5, -38.0, 0.04), (-83.5, -37.2, 0.04), (103.5, -2.0, 0.20), (128.0, 44.0, 0.15), (132.0, -52.0, 0.15)]:
        add_person(f"Person_W_{p_idx}", wx, wy, wz, float(rng.uniform(0, 2 * math.pi)), shirts[p_idx % len(shirts)], pants[p_idx % len(pants)], skins[p_idx % len(skins)], mats, col, xavante_fan=(p_idx % 3 == 0))
        p_idx += 1


# ---------------------------------------------------------------------------
# Fast Material-Batched Mesh Merger
# ---------------------------------------------------------------------------

def merge_meshes_by_material(col):
    bpy.context.view_layer.update()
    groups = {}
    mesh_objs = [o for o in list(col.objects) if o.type == "MESH"]
    for obj in mesh_objs:
        mat = obj.data.materials[0] if len(obj.data.materials) > 0 else None
        mat_name = mat.name if mat else "Default"
        is_nocollide = obj.name.startswith("NoCollide_")
        groups.setdefault((is_nocollide, mat_name), (mat, []))[1].append(obj)

    merged_objs = []
    for (is_nocollide, mat_name), (mat, objs) in groups.items():
        new_name = f"{'NoCollide_' if is_nocollide else 'World_'}{mat_name}"
        bm = bmesh.new()
        uv_layer = bm.loops.layers.uv.new("UVMap")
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
                    if src_uv is not None:
                        for nl, ol in zip(nf.loops, f.loops):
                            nl[uv_layer].uv = ol[src_uv].uv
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
    print(f"[Optimize] Merged {len(mesh_objs)} objects into {len(merged_objs)} material-batched meshes.")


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
        "concrete": make_material("Mat_Concrete_Light", (0.72, 0.70, 0.65), roughness=0.88),
        "concrete_weathered": make_material("Mat_Concrete_Weathered", (0.60, 0.59, 0.56), roughness=0.92),
        "concrete_dark": make_material("Mat_Concrete_Dark", (0.36, 0.36, 0.35), roughness=0.90),
        "wall_black": make_material("Mat_Wall_BlackPitch", (0.06, 0.06, 0.07), roughness=0.78),
        "red_brasil": make_material("Mat_Brasil_Red", (0.68, 0.08, 0.09), roughness=0.72),
        "red_coral_deck": make_material("Mat_Stand_RedDeck", (0.58, 0.15, 0.14), roughness=0.84),
        "seat_red": make_material("Mat_Social_SeatRed", (0.52, 0.05, 0.06), roughness=0.55),
        "pink_wall": make_material("Mat_West_RedWall", (0.68, 0.16, 0.18), roughness=0.82),
        "yellow_stair": make_material("Mat_Yellow_Stair", (0.90, 0.66, 0.12), roughness=0.78),
        "black": make_material("Mat_Black_Matte", (0.06, 0.06, 0.07), roughness=0.75),
        "white": make_material("Mat_White", (0.93, 0.93, 0.91), roughness=0.68),
        "white_road": make_material("Mat_Road_White", (0.88, 0.88, 0.86), roughness=0.85),
        "yellow_road": make_material("Mat_Road_Yellow", (0.88, 0.68, 0.10), roughness=0.85),
        "ciclovia_red": make_material("Mat_Ciclovia_Red", (0.52, 0.17, 0.13), roughness=0.90),
        "metal_roof": make_material("Mat_Metal_Roof", (0.68, 0.70, 0.72), roughness=0.45, metallic=0.55),
        "glass_dark": make_material("Mat_Glass_Dark", (0.07, 0.11, 0.15), roughness=0.16, metallic=0.25),
        "balcony_glass": make_material("Mat_Balcony_Glass", (0.52, 0.62, 0.68), roughness=0.14, metallic=0.18, alpha=0.55),
        "sage_green": make_material("Mat_Wall_SageGreen", (0.44, 0.56, 0.42), roughness=0.82),
        "steel_dark": make_material("Mat_Steel_Dark", (0.14, 0.14, 0.15), roughness=0.55, metallic=0.65),
        "rust_steel": make_material("Mat_Rust_Lattice", (0.36, 0.19, 0.12), roughness=0.78, metallic=0.48),
        "lamp": make_material("Mat_Lamp_Glow", (1.0, 0.97, 0.88), roughness=0.2, emission=(1.0, 0.95, 0.82), emission_strength=2.2),
        "net": make_material("Mat_Goal_Net", (0.92, 0.92, 0.92), roughness=0.9, alpha=0.38),
        "asphalt": make_material("Mat_Asphalt", (0.16, 0.17, 0.18), roughness=0.94),
        "sidewalk": make_material("Mat_Sidewalk", (0.64, 0.63, 0.59), roughness=0.90),
        "urban_ground": make_material("Mat_Urban_Ground", (0.46, 0.45, 0.41), roughness=0.95),
        "ground_grass": make_material("Mat_Outer_Ground", (0.20, 0.30, 0.15), roughness=0.95),
        "dirt_lot": make_material("Mat_Dirt_Lot", (0.36, 0.34, 0.25), roughness=0.96),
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
        "blue_tank": make_material("Mat_WaterTank_Blue", (0.10, 0.38, 0.68), roughness=0.45),
        "purple_sign": make_material("Mat_Sign_Purple", (0.36, 0.10, 0.48), roughness=0.55),
        "car_silver": make_material("Mat_Car_Silver", (0.72, 0.74, 0.76), roughness=0.28, metallic=0.65),
        "car_dark": make_material("Mat_Car_Dark", (0.10, 0.11, 0.13), roughness=0.30, metallic=0.50),
        "car_blue": make_material("Mat_Car_Blue", (0.10, 0.24, 0.48), roughness=0.30, metallic=0.55),
        "car_grey": make_material("Mat_Car_Grey", (0.34, 0.36, 0.38), roughness=0.32, metallic=0.50),
        "tire": make_material("Mat_Tire_Black", (0.04, 0.04, 0.05), roughness=0.90),
        "skin_light": make_material("Mat_Skin_Light", (0.85, 0.68, 0.56), roughness=0.80),
        "skin_med": make_material("Mat_Skin_Med", (0.68, 0.48, 0.36), roughness=0.80),
        "skin_dark": make_material("Mat_Skin_Dark", (0.40, 0.25, 0.17), roughness=0.82),
    }

    # STADIUM ROOT rotated to TRUE GEOGRAPHIC ORIENTATION (19.585 deg NNE-SSW)
    stadium_root = bpy.data.objects.new("Stadium_Root", None)
    col.objects.link(stadium_root)
    stadium_root.location = Vector((0.0, 0.0, 0.0))
    stadium_root.rotation_euler = Euler((0.0, 0.0, -math.pi / 2.0 - PITCH_AZIMUTH_RAD), "XYZ")

    # 1. GRAMADO OFICIAL
    pitch_mesh = bpy.data.meshes.new("Pitch_Turf")
    pitch_obj = bpy.data.objects.new("Pitch_Turf", pitch_mesh)
    col.objects.link(pitch_obj)
    pitch_obj.parent = stadium_root
    bm = bmesh.new()
    v1, v2, v3, v4 = bm.verts.new((-58.0, -39.0, 0.0)), bm.verts.new((58.0, -39.0, 0.0)), bm.verts.new((58.0, 39.0, 0.0)), bm.verts.new((-58.0, 39.0, 0.0))
    face = bm.faces.new((v1, v2, v3, v4))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    for loop, uv in zip(face.loops, [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]):
        loop[uv_layer].uv = uv
    bm.to_mesh(pitch_mesh)
    bm.free()
    pitch_obj.data.materials.append(mats["pitch"])

    build_goal("Goal_North", -52.5, 1.0, mats["white"], mats["net"], parent_root=stadium_root, collection=col)
    build_goal("Goal_South", 52.5, -1.0, mats["white"], mats["net"], parent_root=stadium_root, collection=col)
    for cx in (-52.5, 52.5):
        for cy in (-34.0, 34.0):
            add_cylinder(f"CornerFlag_Pole_{cx}_{cy}", (cx, cy, 0.78), 0.025, 1.56, mats["white"], 8, parent=stadium_root, collection=col)
            add_box(f"CornerFlag_Cloth_{cx}_{cy}", (cx + 0.2, cy, 1.38), (0.4, 0.02, 0.28), mats["red_brasil"], parent=stadium_root, collection=col)

    bowl_steps, bowl_step_d, bowl_step_h, bowl_base_z = 16, 0.92, 0.48, 2.45
    corner_r_se, corner_r_ne = 4.2, 10.5

    # 2. ARQUIBANCADA LESTE (open 2-tier raw grey concrete pillar-beam rear frame visible from Rua Xavier Ferreira!)
    east_x_min, east_x_max = -56.5 + corner_r_ne, 56.5 - corner_r_se
    east_len, east_cx = east_x_max - east_x_min, (east_x_min + east_x_max) * 0.5
    build_stepped_stand(
        name="Arquibancada_Leste", length=east_len, num_steps=bowl_steps, step_depth=bowl_step_d, step_height=bowl_step_h, base_z=bowl_base_z,
        mat_concrete=mats["concrete"], mat_wall=mats["wall_black"], mat_rail=mats["steel_dark"], mat_parapet=mats["black"],
        origin=(east_cx, 39.0, 0.0), rot_z=0.0, vomitory_positions=[-35.0, -19.0, -3.0, 13.0, 29.0, 41.0],
        mat_yellow=mats["yellow_stair"], mat_red=mats["red_brasil"], mat_dark=mats["black"], mat_back_ext=mats["concrete_weathered"],
        paint_red_tiers=False, open_back_frame=True, parapet_height=2.2, side_wall_left=False, side_wall_right=False, parent_root=stadium_root, collection=col,
    )
    for sx in (-36.0, 8.0):
        add_box(f"Sign_Osirnet_E_{sx}", (sx, 53.55, 11.25), (7.6, 0.28, 1.85), mats["black"], parent=stadium_root, collection=col)
        add_box(f"Sign_Osirnet_RedL_{sx}", (sx - 3.55, 53.50, 11.25), (0.55, 0.32, 1.85), mats["red_brasil"], parent=stadium_root, collection=col)
        add_box(f"Sign_Osirnet_RedR_{sx}", (sx + 3.55, 53.50, 11.25), (0.55, 0.32, 1.85), mats["red_brasil"], parent=stadium_root, collection=col)
        add_3d_text(f"Text_Osirnet_E_{sx}", "osirnet", (sx, 53.32, 11.20), (math.pi / 2.0, 0.0, 0.0), 1.05, mats["white"], extrude=0.05, parent=stadium_root, collection=col)

    # 3. ARQUIBANCADA SUL ("A MAIOR E MAIS FIEL", 22 degraus)
    south_steps = 22
    south_depth = south_steps * bowl_step_d
    south_top_z = bowl_base_z + south_steps * bowl_step_h
    south_parapet_h = 2.4
    south_y_west, south_y_east = -28.0, 39.0 - corner_r_se
    south_len, south_cy = south_y_east - south_y_west, (south_y_west + south_y_east) * 0.5
    build_stepped_stand(
        name="Arquibancada_Sul", length=south_len, num_steps=south_steps, step_depth=bowl_step_d, step_height=bowl_step_h, base_z=bowl_base_z,
        mat_concrete=mats["concrete"], mat_wall=mats["wall_black"], mat_rail=mats["steel_dark"], mat_parapet=mats["black"],
        origin=(56.5, south_cy, 0.0), rot_z=-math.pi / 2.0, vomitory_positions=[-21.0, -7.0, 7.0, 21.0],
        mat_yellow=mats["yellow_stair"], mat_red=mats["red_brasil"], mat_dark=mats["black"], mat_back_ext=mats["concrete_weathered"],
        paint_red_tiers=False, parapet_height=south_parapet_h, side_wall_left=False, side_wall_right=False, parent_root=stadium_root, collection=col,
    )
    for tag, join_y, dy_dir in (("SE", south_y_east, 1.0), ("SW", south_y_west, -1.0)):
        for i in range(bowl_steps, south_steps):
            rx0, rx1 = 56.5 + i * bowl_step_d, 56.5 + (i + 1) * bowl_step_d + 0.05
            step_top = bowl_base_z + (i + 1) * bowl_step_h
            y0, y1 = join_y - 0.05 * dy_dir, join_y + 0.45 * dy_dir
            add_quad_prism(f"South_{tag}_HeightStep_{i:02d}", (rx0, min(y0, y1)), (rx1, min(y0, y1)), (rx1, max(y0, y1)), (rx0, max(y0, y1)), step_top - 0.5, step_top + south_parapet_h, mats["black"], parent=stadium_root, collection=col)

    sw_r_inner, sw_ox, sw_oy = 15.0, 56.5 - 15.0, south_y_west
    sw_ang0, sw_ang1 = 0.0, -math.radians(38.0)

    def sw_arc_pt(t, radial_offset):
        ang = sw_ang0 + (sw_ang1 - sw_ang0) * t
        r = sw_r_inner + radial_offset
        return (sw_ox + math.cos(ang) * r, sw_oy + math.sin(ang) * r)

    sw_depth, sw_top_z = bowl_steps * bowl_step_d, bowl_base_z + bowl_steps * bowl_step_h
    add_quad_prism("SW_Wing_LowerWall", sw_arc_pt(0.0, -0.5), sw_arc_pt(1.0, -0.5), sw_arc_pt(1.0, 0.05), sw_arc_pt(0.0, 0.05), 0.0, bowl_base_z, mats["wall_black"], parent=stadium_root, collection=col)
    add_sloped_railing("SW_Wing_FrontRail", (*sw_arc_pt(0.0, -0.08), bowl_base_z), (*sw_arc_pt(1.0, -0.08), bowl_base_z), mats["steel_dark"], height=1.08, parent=stadium_root, collection=col)
    for i in range(bowl_steps):
        r0, r1 = i * bowl_step_d, (i + 1) * bowl_step_d + 0.04
        z_top = bowl_base_z + (i + 1) * bowl_step_h
        add_quad_prism(f"SW_Wing_Tier_{i:02d}", sw_arc_pt(0.0, r0), sw_arc_pt(1.0, r0), sw_arc_pt(1.0, r1), sw_arc_pt(0.0, r1), z_top - (bowl_step_h + 0.55), z_top, mats["concrete"], parent=stadium_root, collection=col)
        add_quad_prism(f"SW_Wing_Stair_{i:02d}", sw_arc_pt(0.55, i * bowl_step_d), sw_arc_pt(0.72, i * bowl_step_d), sw_arc_pt(0.72, (i + 1) * bowl_step_d), sw_arc_pt(0.55, (i + 1) * bowl_step_d), z_top - 0.02, z_top + 0.03, mats["yellow_stair"], parent=stadium_root, collection=col)
    add_quad_prism("SW_Wing_BackParapet_In", sw_arc_pt(0.0, sw_depth), sw_arc_pt(1.0, sw_depth), sw_arc_pt(1.0, sw_depth + 0.30), sw_arc_pt(0.0, sw_depth + 0.30), 0.0, sw_top_z + 2.2, mats["black"], parent=stadium_root, collection=col)
    add_quad_prism("SW_Wing_BackParapet_Out", sw_arc_pt(0.0, sw_depth + 0.28), sw_arc_pt(1.0, sw_depth + 0.28), sw_arc_pt(1.0, sw_depth + 0.58), sw_arc_pt(0.0, sw_depth + 0.58), 0.0, sw_top_z + 2.2, mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_sloped_railing("SW_Wing_EndRail", (*sw_arc_pt(1.0, 0.0), bowl_base_z), (*sw_arc_pt(1.0, sw_depth), sw_top_z), mats["steel_dark"], height=1.15, parent=stadium_root, collection=col)

    cam_x = 56.5 + south_depth + 0.2
    add_box("South_CameraBox_Body", (cam_x + 1.2, south_cy, south_top_z + 2.3), (3.6, 5.2, 3.4), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("South_CameraBox_Glass", (cam_x - 0.55, south_cy, south_top_z + 2.55), (0.18, 4.4, 1.55), mats["glass_dark"], parent=stadium_root, collection=col)
    add_box("South_CameraBox_Roof", (cam_x + 1.2, south_cy, south_top_z + 4.1), (4.0, 5.6, 0.28), mats["black"], parent=stadium_root, collection=col)
    add_3d_text("Text_A_Maior", "A  MAIOR  E", (56.5 + south_depth - 0.08, south_cy + 14.5, south_top_z + south_parapet_h * 0.52), (math.pi / 2.0, 0.0, -math.pi / 2.0), 1.85, mats["white"], extrude=0.06, parent=stadium_root, collection=col)
    add_3d_text("Text_Mais_Fiel", "MAIS  FIEL", (56.5 + south_depth - 0.08, south_cy - 14.5, south_top_z + south_parapet_h * 0.52), (math.pi / 2.0, 0.0, -math.pi / 2.0), 1.85, mats["white"], extrude=0.06, parent=stadium_root, collection=col)

    add_box("South_Scoreboard_Pillar", (56.5 + south_depth + 3.2, south_cy, 10.5), (2.4, 3.6, 21.0), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("South_Scoreboard_Box", (56.5 + south_depth + 2.8, south_cy, 18.8), (2.8, 9.6, 4.6), mats["black"], parent=stadium_root, collection=col)
    add_box("South_Scoreboard_TopSign", (56.5 + south_depth + 2.8, south_cy, 22.0), (0.6, 9.2, 1.9), mats["concrete_dark"], parent=stadium_root, collection=col)

    # -----------------------------------------------------------------------
    # 3B. SW MAIN ENTRANCE WALL "ESTÁDIO BENTO FREITAS" — RECESSED ~5.8m FROM CURB!
    # Spans cleanly from South end of Pavilhão Social (x_stad = +50.5) to Bar Estrela Dalva (+73.5)
    # -----------------------------------------------------------------------
    ent_y = -55.4
    ent_cx = 62.0
    ent_w = 22.8
    # Wide red-and-grey checkerboard forecourt plaza (continuous into the walkable colonnade under Pavilhão Social!)
    add_box("West_CheckerPlaza_Colonnade", (43.5, -58.3, 0.07), (61.0, 6.2, 0.16), mats["checker_paver"], parent=stadium_root, collection=col, uv_scale=0.35)
    # Normal concrete-slab wide sidewalk north of Pavilhão Social (y_stad = -61.2 .. -55.2, same level & recession!)
    add_box("West_NorthWideSidewalk", (-23.5, -58.3, 0.07), (73.0, 6.2, 0.16), mats["sidewalk"], parent=stadium_root, collection=col)

    # Recessed red entrance wall + dark vertical pilasters + grey/tan header frieze
    add_box("Entrance_Red_Lower", (ent_cx, ent_y, 1.72), (ent_w, 0.55, 3.44), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Entrance_Black_Cornice", (ent_cx, ent_y - 0.08, 3.48), (ent_w + 0.3, 0.65, 0.18), mats["black"], parent=stadium_root, collection=col)
    add_box("Entrance_Grey_Frieze", (ent_cx, ent_y - 0.02, 4.18), (ent_w + 0.2, 0.60, 1.25), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Entrance_TopCap", (ent_cx, ent_y - 0.06, 4.86), (ent_w + 0.4, 0.68, 0.16), mats["black"], parent=stadium_root, collection=col)
    for pil_x in (50.8, 56.4, 62.0, 67.6, 73.2):
        add_box(f"Entrance_Pilaster_{pil_x}", (pil_x, ent_y - 0.14, 2.40), (0.36, 0.42, 4.80), mats["apt_dark"], parent=stadium_root, collection=col)
    # 3 wide white vertical-ribbed metal roll-up shutter gates + central GEB crest pier
    for gx, gw in ((53.6, 4.6), (59.2, 4.4), (69.6, 5.2)):
        add_box(f"Entrance_Shutter_{gx}", (gx, ent_y - 0.26, 1.68), (gw, 0.12, 3.12), mats["white"], parent=stadium_root, collection=col)
    add_box("Entrance_CrestPier", (64.4, ent_y - 0.18, 1.72), (1.65, 0.38, 3.44), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Entrance_Crest_Bg", (64.4, ent_y - 0.39, 1.95), (0.98, 0.08, 1.10), mats["black"], parent=stadium_root, collection=col)
    add_box("Entrance_Crest_Red", (64.4, ent_y - 0.43, 1.95), (0.64, 0.06, 0.74), mats["red_brasil"], parent=stadium_root, collection=col)
    add_3d_text("Text_Estadio_Bento_Freitas", "ESTÁDIO BENTO FREITAS", (ent_cx, ent_y - 0.35, 4.18), (math.pi / 2.0, 0.0, 0.0), 1.05, mats["white"], extrude=0.05, parent=stadium_root, collection=col)
    # Thin curb bollards along the street edge of the recessed SW plaza
    for bx in np.arange(52.0, 74.5, 2.8):
        add_cylinder(f"Entrance_Bollard_{bx:.1f}", (float(bx), -60.8, 0.55), 0.06, 0.85, mats["steel_dark"], 6, parent=stadium_root, collection=col)

    # 4. ARQUIBANCADA NORTE + CURVA NOROESTE PASSANDO UM POUCO A LINHA DO ESCANTEIO (-34.0 -> -41.0!)
    # Verified in 759 R. Dr. João Pessoa Street View (jul. de 2026):
    # - Straight North Stand runs to y = -31.5 (just inside corner flag line -34.0)
    # - Smooth 4-segment NW Curve (r_inner = 12.0, sweep 52 deg) wraps gently PAST the corner flag line
    #   (reaching y = -41.0, x = -51.9; outer edge y = -52.6 cleanly behind the red street wall at -55.4!)
    north_y_west, north_y_east = -31.5, 39.0 - corner_r_ne
    north_len, north_cy = north_y_east - north_y_west, (north_y_west + north_y_east) * 0.5
    build_stepped_stand(
        name="Arquibancada_Norte", length=north_len, num_steps=bowl_steps, step_depth=bowl_step_d, step_height=bowl_step_h, base_z=bowl_base_z,
        mat_concrete=mats["concrete"], mat_wall=mats["wall_black"], mat_rail=mats["steel_dark"], mat_parapet=mats["black"],
        origin=(-56.5, north_cy, 0.0), rot_z=math.pi / 2.0, vomitory_positions=[-16.0, 0.0, 16.0],
        mat_yellow=mats["yellow_stair"], mat_red=mats["red_brasil"], mat_dark=mats["black"], mat_back_ext=mats["concrete_weathered"],
        paint_red_tiers=False, parapet_height=2.2, side_wall_left=False, side_wall_right=False, parent_root=stadium_root, collection=col,
    )
    nw_segs = 4
    nw_r_inner, nw_ox, nw_oy = 12.0, -56.5 + 12.0, north_y_west
    nw_ang0, nw_ang1 = math.pi, math.pi + math.radians(52.0)

    def nw_arc_pt(t, radial_offset):
        ang = nw_ang0 + (nw_ang1 - nw_ang0) * t
        r = nw_r_inner + radial_offset
        return (nw_ox + math.cos(ang) * r, nw_oy + math.sin(ang) * r)

    nw_depth, nw_top_z = bowl_steps * bowl_step_d, bowl_base_z + bowl_steps * bowl_step_h
    for s in range(nw_segs):
        t0, t1 = s / float(nw_segs), (s + 1) / float(nw_segs)
        add_quad_prism(f"NW_Curve_LowerWall_{s}", nw_arc_pt(t0, -0.5), nw_arc_pt(t1, -0.5), nw_arc_pt(t1, 0.05), nw_arc_pt(t0, 0.05), 0.0, bowl_base_z, mats["wall_black"], parent=stadium_root, collection=col)
        add_sloped_railing(f"NW_Curve_FrontRail_{s}", (*nw_arc_pt(t0, -0.08), bowl_base_z), (*nw_arc_pt(t1, -0.08), bowl_base_z), mats["steel_dark"], height=1.08, parent=stadium_root, collection=col)
        for i in range(bowl_steps):
            r0, r1 = i * bowl_step_d, (i + 1) * bowl_step_d + 0.04
            z_top = bowl_base_z + (i + 1) * bowl_step_h
            add_quad_prism(f"NW_Curve_Tier_{i:02d}_{s}", nw_arc_pt(t0, r0), nw_arc_pt(t1, r0), nw_arc_pt(t1, r1), nw_arc_pt(t0, r1), z_top - (bowl_step_h + 0.55), z_top, mats["concrete"], parent=stadium_root, collection=col)
        add_quad_prism(f"NW_Curve_ParapetIn_{s}", nw_arc_pt(t0, nw_depth), nw_arc_pt(t1, nw_depth), nw_arc_pt(t1, nw_depth + 0.30), nw_arc_pt(t0, nw_depth + 0.30), 0.0, nw_top_z + 2.2, mats["black"], parent=stadium_root, collection=col)
        add_quad_prism(f"NW_Curve_ParapetOut_{s}", nw_arc_pt(t0, nw_depth + 0.28), nw_arc_pt(t1, nw_depth + 0.28), nw_arc_pt(t1, nw_depth + 0.58), nw_arc_pt(t0, nw_depth + 0.58), 0.0, nw_top_z + 2.2, mats["concrete_weathered"], parent=stadium_root, collection=col)
    # Exposed structural support columns under the free NW curved end (visible in 759 R. Dr. João Pessoa photo!)
    for frac in (0.35, 0.72, 0.98):
        p_col = nw_arc_pt(1.0, frac * nw_depth)
        h_col = bowl_base_z + frac * (nw_top_z - bowl_base_z)
        add_box(f"NW_Curve_EndCol_{frac:.2f}", (p_col[0], p_col[1], h_col * 0.5), (0.58, 0.58, h_col), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_sloped_railing("NW_Curve_EndRail", (*nw_arc_pt(1.0, 0.0), bowl_base_z), (*nw_arc_pt(1.0, nw_depth), nw_top_z), mats["steel_dark"], height=1.15, parent=stadium_root, collection=col)

    build_continuous_corner("Curva_Sudeste", (56.5, 39.0), (0.0, 1.0), (1.0, 0.0), bowl_steps, bowl_step_d, bowl_step_h, bowl_base_z, 2.2, mats["concrete"], mats["wall_black"], mats["steel_dark"], mats["black"], mats["black"], mats["red_brasil"], mats["yellow_stair"], mat_back_ext=mats["concrete_weathered"], segments=3, r_inner=corner_r_se, red_vomitory=True, parent_root=stadium_root, collection=col)
    build_continuous_corner("Curva_Nordeste", (-56.5, 39.0), (-1.0, 0.0), (0.0, 1.0), bowl_steps, bowl_step_d, bowl_step_h, bowl_base_z, 2.2, mats["concrete"], mats["wall_black"], mats["steel_dark"], mats["black"], mats["black"], mats["red_brasil"], mats["yellow_stair"], mat_back_ext=mats["concrete_weathered"], segments=3, r_inner=corner_r_ne, tunnel_opening=True, parent_root=stadium_root, collection=col)

    # 5. PAVILHÃO SOCIAL — ADVANCES OVER SIDEWALK TO y_stad = -59.8, WALKABLE UNDERNEATH!
    # Exact Street View profile (670-739 R. Dr. João Pessoa, jul. de 2026):
    # - Inner ground-floor wall sits BACK at y_stad = -55.4 (aligned with recessed SW entrance & northern wall!)
    # - Open walkable covered colonnade (galeria sob as sociais): y_stad = -59.6 .. -55.4 (4.2m wide, 3.55m headroom!)
    #   with red-painted ceiling soffit, dark-grey transverse beams, dark-grey outer columns at y_stad = -59.4,
    #   and numbered recessed ticket windows (bilheterias 01, 02, 03) on the red inner wall!
    # - Upper floors (2nd & 3rd stories, z = 3.70..15.8m) PROJECT OUTWARD to y_stad = -59.8 over the colonnade!
    # - Access ramp runs along outermost street curb edge (y_stad = -59.9..-61.7), solid concrete wall on south/mid
    #   rise and OPEN UNDERPASS (vão livre) on northern third so pedestrians & parked cars pass freely!
    # Pavilhão Social positioned at x_stad in [+14.5, +50.5]:
    # - Clean ~2.8m separation from Arquibancada Sul SW_Wing (which starts at x_stad = +53.32) -> ZERO intersection!
    # - Flush (colado) against the Press/Radio Cabins module (WN_* ending at x_stad = +14.5) -> ZERO gap!
    pav_len, pav_cx, pav_y_front = 36.0, 32.5, -38.2  # x_stad in [+14.5, +50.5]
    pav_y_inner = -55.4   # Recessed ground-floor inner wall (aligned with entrance & north wall!)
    pav_y_outer = -59.8   # Advancing upper facade overhanging the walkable sidewalk colonnade!
    pav_h = 15.8
    colonnade_h = 3.70

    low_steps, low_d, low_h, low_base_z = 9, 0.72, 0.40, 0.55
    low_top_z, low_y_end = low_base_z + low_steps * low_h, pav_y_front - low_steps * low_d

    add_box("Pav_Low_FrontCurb", (pav_cx, pav_y_front + 0.15, 0.35), (pav_len, 0.3, 0.7), mats["black"], parent=stadium_root, collection=col)
    add_box("Pav_Low_FenceTop", (pav_cx, pav_y_front + 0.18, 2.25), (pav_len, 0.06, 0.06), mats["steel_dark"], parent=stadium_root, collection=col)
    for fx in np.arange(pav_cx - pav_len / 2.0 + 1.0, pav_cx + pav_len / 2.0, 3.5):
        add_box("Pav_Low_FencePost", (float(fx), pav_y_front + 0.18, 1.35), (0.06, 0.06, 1.9), mats["steel_dark"], parent=stadium_root, collection=col)
    for i in range(low_steps):
        y_pos, z_top = pav_y_front - (i + 0.5) * low_d, low_base_z + (i + 1) * low_h
        add_box(f"Pav_Low_Tier_{i:02d}", (pav_cx, y_pos, z_top / 2.0), (pav_len, low_d + 0.03, z_top), mats["red_brasil"], parent=stadium_root, collection=col)
    for sx in (pav_cx - 9.5, pav_cx + 9.5, pav_cx - pav_len / 2.0 + 1.2):
        for i in range(low_steps):
            add_box(f"Pav_Low_Stair_{sx}_{i:02d}", (sx, pav_y_front - (i + 0.5) * low_d, low_base_z + (i + 1) * low_h + 0.025), (1.6, low_d * 0.95, 0.05), mats["yellow_stair"], parent=stadium_root, collection=col)

    mid_z_bot, mid_z_top = low_top_z, 6.15
    add_box("Pav_Mid_BlackFascia", (pav_cx, low_y_end - 0.55, (mid_z_bot + mid_z_top) / 2.0), (pav_len, 1.1, mid_z_top - mid_z_bot), mats["black"], parent=stadium_root, collection=col)
    add_box("Pav_Mid_Walkway", (pav_cx, low_y_end - 0.65, mid_z_top + 0.1), (pav_len, 1.8, 0.22), mats["concrete"], parent=stadium_root, collection=col)
    add_box("Pav_Mid_RailTop", (pav_cx, low_y_end + 0.15, mid_z_top + 1.15), (pav_len, 0.08, 0.08), mats["steel_dark"], parent=stadium_root, collection=col)
    for rx in np.arange(pav_cx - pav_len / 2.0 + 1.0, pav_cx + pav_len / 2.0, 3.2):
        add_box("Pav_Mid_RailPost", (float(rx), low_y_end + 0.15, mid_z_top + 0.65), (0.07, 0.07, 1.0), mats["steel_dark"], parent=stadium_root, collection=col)

    # Elevated Social Grandstand (11 red tiers, ALL above z=6.0m so ground colonnade z=0..3.7m is 100% open & walkable!)
    up_steps, up_d, up_h = 11, 1.22, 0.56
    up_y_start, up_base_z = low_y_end - 1.15, mid_z_top + 0.2
    up_top_z = up_base_z + up_steps * up_h
    for i in range(up_steps):
        y_pos, z_top = up_y_start - (i + 0.5) * up_d, up_base_z + (i + 1) * up_h
        if i >= 3:
            add_box(f"Pav_Up_Tier_{i:02d}", (pav_cx, y_pos, z_top - 0.35), (pav_len, up_d + 0.04, 0.70), mats["red_brasil"], parent=stadium_root, collection=col)
            add_box(f"Pav_Up_SeatRow_{i:02d}", (pav_cx, y_pos - 0.15, z_top + 0.22), (pav_len - 1.6, 0.28, 0.36), mats["seat_red"], parent=stadium_root, collection=col)
        else:
            side_w, seat_w = (pav_len - 6.0) / 2.0, (pav_len - 6.0) / 2.0 - 1.2
            add_box(f"Pav_Up_TierL_{i:02d}", (pav_cx - 3.0 - side_w / 2.0, y_pos, z_top - 0.35), (side_w, up_d + 0.04, 0.70), mats["red_brasil"], parent=stadium_root, collection=col)
            add_box(f"Pav_Up_TierR_{i:02d}", (pav_cx + 3.0 + side_w / 2.0, y_pos, z_top - 0.35), (side_w, up_d + 0.04, 0.70), mats["red_brasil"], parent=stadium_root, collection=col)
            add_box(f"Pav_Up_SeatRowL_{i:02d}", (pav_cx - 3.0 - side_w / 2.0, y_pos - 0.15, z_top + 0.22), (seat_w, 0.28, 0.36), mats["seat_red"], parent=stadium_root, collection=col)
            add_box(f"Pav_Up_SeatRowR_{i:02d}", (pav_cx + 3.0 + side_w / 2.0, y_pos - 0.15, z_top + 0.22), (seat_w, 0.28, 0.36), mats["seat_red"], parent=stadium_root, collection=col)

    add_box("Pav_Up_VomFloor", (pav_cx, up_y_start - 1.5, up_base_z - 0.15), (6.0, 3.0, 0.3), mats["black"], parent=stadium_root, collection=col)
    add_box("Pav_Up_VomBackDark", (pav_cx, up_y_start - 3.0, up_base_z + 0.95), (6.0, 0.25, 2.0), mats["black"], parent=stadium_root, collection=col)
    add_box("Pav_Up_VomL", (pav_cx - 3.12, up_y_start - 1.5, up_base_z + 0.75), (0.24, 3.1, 1.5), mats["concrete"], parent=stadium_root, collection=col)
    add_box("Pav_Up_VomR", (pav_cx + 3.12, up_y_start - 1.5, up_base_z + 0.75), (0.24, 3.1, 1.5), mats["concrete"], parent=stadium_root, collection=col)
    for sx in (pav_cx - 9.5, pav_cx + 9.5):
        for i in range(up_steps):
            add_box(f"Pav_Up_Stair_{sx}_{i:02d}", (sx, up_y_start - (i + 0.5) * up_d, up_base_z + (i + 1) * up_h + 0.03), (1.7, up_d * 0.96, 0.06), mats["yellow_stair"], parent=stadium_root, collection=col)
    for side in (-1.0, 1.0):
        sx = pav_cx + side * (pav_len / 2.0 - 0.08)
        add_sloped_railing(f"Pav_Low_EndRail_{side}", (sx, pav_y_front, low_base_z), (sx, low_y_end, low_top_z), mats["steel_dark"], height=1.05, parent=stadium_root, collection=col)
        add_sloped_railing(f"Pav_Up_EndRail_{side}", (sx, up_y_start, up_base_z), (sx, pav_y_outer + 0.35, up_top_z), mats["steel_dark"], height=1.1, parent=stadium_root, collection=col)

    # 5D. WALKABLE GROUND-LEVEL COLONNADE (GALERIA SOB AS SOCIAIS: y = -59.6 .. -55.4, z = 0.14 .. 3.70m!)
    # Recessed inner red wall at y_stad = -55.4 (aligned seamlessly with SW entrance wall & northern wall!)
    add_box("Pavilhao_InnerGroundWall", (pav_cx, pav_y_inner + 0.25, colonnade_h * 0.5), (pav_len, 0.55, colonnade_h), mats["red_brasil"], parent=stadium_root, collection=col)
    # Recessed numbered ticket windows (bilheterias 01..06) & high transom ribbon windows inside the colonnade!
    for bx in np.arange(pav_cx - pav_len / 2.0 + 3.0, pav_cx + pav_len / 2.0 - 1.5, 4.2):
        add_box(f"Pav_TransomWin_{bx:.1f}", (float(bx), pav_y_inner - 0.04, 2.75), (3.2, 0.10, 0.95), mats["glass_dark"], parent=stadium_root, collection=col)
        if bx > pav_cx - 2.0:
            # Ticket booth window (bilheteria) + white number plaque above (seen in final_step_298.png!)
            add_box(f"Pav_TicketWin_{bx:.1f}", (float(bx), pav_y_inner - 0.05, 1.25), (0.85, 0.12, 0.92), mats["glass_dark"], parent=stadium_root, collection=col)
            add_box(f"Pav_TicketPlaque_{bx:.1f}", (float(bx), pav_y_inner - 0.06, 1.84), (0.85, 0.08, 0.24), mats["white"], parent=stadium_root, collection=col)
        else:
            # Club/office dark doorway in northern colonnade bays
            add_box(f"Pav_ClubDoor_{bx:.1f}", (float(bx), pav_y_inner - 0.05, 1.18), (1.35, 0.12, 2.25), mats["glass_dark"], parent=stadium_root, collection=col)

    # Red-painted flat ceiling soffit overhanging the entire walkable colonnade (y = -59.8 .. -55.4)!
    col_depth = abs(pav_y_outer - pav_y_inner)
    col_cy = (pav_y_outer + pav_y_inner) * 0.5
    add_box("Pavilhao_ColonnadeCeiling", (pav_cx, col_cy, colonnade_h + 0.14), (pav_len + 0.2, col_depth + 0.4, 0.28), mats["red_brasil"], parent=stadium_root, collection=col)
    # Dark-grey longitudinal fascia beam along outer colonnade edge
    add_box("Pavilhao_OuterBeamLong", (pav_cx, pav_y_outer + 0.35, colonnade_h - 0.05), (pav_len + 0.3, 0.65, 0.62), mats["apt_dark"], parent=stadium_root, collection=col)

    # 5E. ADVANCING UPPER STORIES (z = 3.70 .. 15.8m) AT y_stad = -59.8 OVERHANGING THE COLONNADE!
    num_bays = 6
    add_box("Pavilhao_UpperFacade", (pav_cx, pav_y_outer + 0.25, colonnade_h + (pav_h - colonnade_h) * 0.5), (pav_len, 0.55, pav_h - colonnade_h), mats["red_brasil"], parent=stadium_root, collection=col)
    # End walls ABOVE the colonnade (closing South & North sides of upper floors while leaving z=0..3.7m 100% open!)
    for end_tag, end_x in (("SouthEnd", pav_cx + pav_len / 2.0 - 0.25), ("NorthEnd", pav_cx - pav_len / 2.0 + 0.25)):
        add_box(f"Pavilhao_{end_tag}_UpperWall", (end_x, col_cy, colonnade_h + (pav_h - colonnade_h) * 0.44), (0.45, col_depth, (pav_h - colonnade_h) * 0.88), mats["red_brasil"], parent=stadium_root, collection=col)
        add_box(f"Pavilhao_{end_tag}_ColBeam", (end_x, col_cy, colonnade_h - 0.05), (0.55, col_depth + 0.2, 0.58), mats["apt_dark"], parent=stadium_root, collection=col)
        # Middle intermediate dark-grey column on south/north colonnade end (seen in final_step_298.png!)
        add_box(f"Pavilhao_{end_tag}_MidCol", (end_x, col_cy, colonnade_h * 0.5), (0.52, 0.52, colonnade_h), mats["apt_dark"], parent=stadium_root, collection=col)

    roof_depth = abs(pav_y_outer - up_y_start) + 4.4
    roof_cy = (up_y_start + pav_y_outer) / 2.0 + 1.5
    for i in range(num_bays + 1):
        px = pav_cx - pav_len / 2.0 + i * (pav_len / num_bays)
        # Ground-level dark-grey square colonnade column at y_stad = -59.5 (open between columns!)
        add_box(f"Pavilhao_ColPillar_{i}", (px, pav_y_outer + 0.35, colonnade_h * 0.5), (0.58, 0.58, colonnade_h), mats["apt_dark"], parent=stadium_root, collection=col)
        # Transverse dark-grey ceiling beam spanning from outer column to inner recessed wall
        add_box(f"Pavilhao_TransBeam_{i}", (px, col_cy, colonnade_h - 0.05), (0.48, col_depth, 0.52), mats["apt_dark"], parent=stadium_root, collection=col)
        # Upper weathered grey concrete structural pier/buttress fin (above colonnade -> roof!)
        add_box(f"Pavilhao_UpperButtress_{i}", (px, pav_y_outer - 0.15, colonnade_h + (pav_h - colonnade_h) * 0.5 + 0.2), (0.78, 1.05, (pav_h - colonnade_h) + 0.6), mats["concrete_weathered"], parent=stadium_root, collection=col)
        # Cantilevered concrete roof ribs
        add_box(f"Pavilhao_RoofRib_{i}", (px, roof_cy, pav_h + 0.45), (0.62, roof_depth + 0.8, 0.95), mats["concrete_weathered"], rot_x=math.radians(3.0), parent=stadium_root, collection=col)

    # Horizontal concrete floor bands + ribbon windows & exterior AC units on advancing upper facade
    for band_z in (7.4, 11.4, 14.5):
        add_box(f"Pavilhao_FloorBand_{band_z:.1f}", (pav_cx, pav_y_outer - 0.04, band_z), (pav_len + 0.2, 0.22, 0.42), mats["concrete_weathered"], parent=stadium_root, collection=col)
    for floor_z in (5.6, 9.4):
        for bay in range(num_bays):
            bx = pav_cx - pav_len / 2.0 + (bay + 0.5) * (pav_len / num_bays)
            add_box(f"Pavilhao_WinFrame_{floor_z}_{bay}", (bx, pav_y_outer - 0.02, floor_z), (4.85, 0.14, 1.75), mats["white"], parent=stadium_root, collection=col)
            add_box(f"Pavilhao_Win_{floor_z}_{bay}", (bx, pav_y_outer - 0.08, floor_z), (4.55, 0.12, 1.48), mats["glass_dark"], parent=stadium_root, collection=col)
            add_box(f"Pavilhao_AC_{floor_z}_{bay}", (bx + 1.8, pav_y_outer - 0.30, floor_z - 0.65), (0.72, 0.40, 0.48), mats["white"], parent=stadium_root, collection=col)

    add_box("Pavilhao_RoofSlab", (pav_cx, roof_cy, pav_h + 0.22), (pav_len + 1.2, roof_depth, 0.34), mats["concrete_weathered"], rot_x=math.radians(3.0), parent=stadium_root, collection=col)
    roof_front_y = roof_cy + roof_depth / 2.0 - 0.4
    for i in range(12):
        lx = (pav_cx - pav_len / 2.0 + 2.2) + i * ((pav_len - 4.4) / 11.0)
        add_box(f"Pavilhao_RoofLightHousing_{i}", (lx, roof_front_y, pav_h + 1.25), (1.15, 0.4, 0.95), mats["white"], rot_x=math.radians(-18), parent=stadium_root, collection=col)
        add_box(f"Pavilhao_RoofLightGlow_{i}", (lx, roof_front_y + 0.22, pav_h + 1.22), (0.95, 0.08, 0.72), mats["lamp"], rot_x=math.radians(-18), parent=stadium_root, collection=col)

    # 5F. EXTERNAL ACCESS RAMP ALONG OUTERMOST CURB EDGE (y_stad = -59.95 .. -61.65)
    # Aligned with Pavilhão Social (x_stad in [+14.5, +50.5]):
    # - Starts at sidewalk level (z = 0.14m) at x = +49.0, rises South -> North to 2nd floor landing (z = 4.15m) at x = +14.5
    # - Solid concrete wall under south/middle rise (x = +27.5..+48.5), OPEN UNDERPASS (vão livre) on northern third (x = +14.5..+27.5)
    ramp_x0, ramp_x1, ramp_z0, ramp_z1 = 49.0, 14.5, 0.14, 4.15
    ramp_y_in, ramp_y_out = -59.95, -61.65
    ramp_cy, ramp_w = (ramp_y_in + ramp_y_out) * 0.5, abs(ramp_y_in - ramp_y_out)
    ramp_dx, ramp_dz = ramp_x0 - ramp_x1, ramp_z1 - ramp_z0
    add_box("Pavilhao_Ramp_Deck", ((ramp_x0 + ramp_x1) * 0.5, ramp_cy, (ramp_z0 + ramp_z1) * 0.5 - 0.16), (math.hypot(ramp_dx, ramp_dz), ramp_w, 0.34), mats["concrete_weathered"], rot_y=math.atan2(ramp_dz, ramp_dx), parent=stadium_root, collection=col)
    n_solid = 8
    sx_start, sx_end = 48.5, 27.5
    for k in range(n_solid):
        xa = sx_start - (k / n_solid) * (sx_start - sx_end)
        xb = sx_start - ((k + 1) / n_solid) * (sx_start - sx_end)
        xm = (xa + xb) * 0.5
        t = (ramp_x0 - xm) / ramp_dx
        zh = max(0.25, ramp_z0 + t * ramp_dz - 0.12)
        add_box(f"Pavilhao_Ramp_SolidWall_{k}", (xm, ramp_cy, zh * 0.5), (abs(xa - xb) + 0.08, ramp_w - 0.12, zh), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Pavilhao_Ramp_TopLanding", (13.5, -58.6, ramp_z1 - 0.18), (3.8, 6.2, 0.36), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("Pavilhao_Ramp_LandingSoffitRed", (13.5, -58.6, ramp_z1 - 0.38), (3.7, 6.0, 0.08), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("Pavilhao_Ramp_NorthCornerPillar", (11.9, ramp_y_out + 0.35, (ramp_z1 - 0.25) * 0.5), (0.52, 0.52, ramp_z1 - 0.25), mats["apt_dark"], parent=stadium_root, collection=col)
    for rx in (27.5, 21.0):
        rz = ramp_z0 + ((ramp_x0 - rx) / ramp_dx) * ramp_dz - 0.25
        add_box(f"Pavilhao_Ramp_UnderPillar_{rx}", (rx, ramp_y_out + 0.30, rz * 0.5), (0.42, 0.42, rz), mats["apt_dark"], parent=stadium_root, collection=col)

    add_sloped_railing("Pavilhao_Ramp_RailOut", (ramp_x0, ramp_y_out + 0.08, ramp_z0), (ramp_x1, ramp_y_out + 0.08, ramp_z1), mats["black"], height=1.08, post_spacing=2.0, parent=stadium_root, collection=col)
    add_sloped_railing("Pavilhao_Ramp_RailIn", (ramp_x0, ramp_y_in - 0.08, ramp_z0), (ramp_x1, ramp_y_in - 0.08, ramp_z1), mats["black"], height=1.08, post_spacing=2.0, parent=stadium_root, collection=col)
    add_sloped_railing("Pavilhao_Ramp_TopRail", (ramp_x1, ramp_y_out + 0.08, ramp_z1), (11.7, ramp_y_out + 0.08, ramp_z1), mats["black"], height=1.08, post_spacing=1.8, parent=stadium_root, collection=col)
    add_box("Pavilhao_Ramp_RedMidBar", ((ramp_x0 + ramp_x1) * 0.5, ramp_y_out + 0.04, (ramp_z0 + ramp_z1) * 0.5 + 0.56), (math.hypot(ramp_dx, ramp_dz), 0.07, 0.07), mats["red_brasil"], rot_y=math.atan2(ramp_dz, ramp_dx), parent=stadium_root, collection=col)

    # 6. ALA OESTE-NORTE: FLUSH (COLADA) AT x_stad = +14.5 WITH PAVILHÃO SOCIAL + RECESSED NORTHERN WALL!
    wn_len, wn_cx = 41.0, -6.0  # x_stad in [-26.5, +14.5] -> seamlessly meets Pavilhão Social at +14.5!
    wn_steps, wn_d, wn_h = 7, 0.72, 0.40
    add_box("WN_FrontRedWall", (wn_cx, -38.15, 1.15), (wn_len, 0.35, 2.3), mats["red_brasil"], parent=stadium_root, collection=col)
    for i in range(wn_steps):
        y_pos, z_top = -38.6 - (i + 0.5) * wn_d, 0.65 + (i + 1) * wn_h
        add_box(f"WN_Low_Tier_{i:02d}", (wn_cx, y_pos, z_top / 2.0), (wn_len, wn_d + 0.03, z_top), mats["red_brasil"], parent=stadium_root, collection=col)
    for sx in (wn_cx - 8.5, wn_cx + 8.5):
        for i in range(wn_steps):
            add_box(f"WN_Low_Stair_{sx}_{i:02d}", (sx, -38.6 - (i + 0.5) * wn_d, 0.65 + (i + 1) * wn_h + 0.025), (1.8, wn_d * 0.95, 0.05), mats["yellow_stair"], parent=stadium_root, collection=col)
    add_sloped_railing("WN_Low_EndRail", (wn_cx - wn_len / 2.0 + 0.06, -38.6, 0.65), (wn_cx - wn_len / 2.0 + 0.06, -38.6 - wn_steps * wn_d, 0.65 + wn_steps * wn_h), mats["steel_dark"], height=1.05, parent=stadium_root, collection=col)

    # VIP red-header booth flush at x_stad = +14.5 (spans [+7.5, +14.5] touching Pavilhão Social directly!)
    add_box("WN_VIP_RedHeader", (11.0, -45.2, 7.6), (7.0, 4.4, 1.15), mats["red_brasil"], parent=stadium_root, collection=col)
    add_box("WN_VIP_Body", (11.0, -45.2, 5.7), (7.0, 4.2, 2.7), mats["white"], parent=stadium_root, collection=col)
    add_box("WN_VIP_Glass", (11.0, -43.05, 5.85), (6.2, 0.16, 1.55), mats["glass_dark"], parent=stadium_root, collection=col)

    # Press/Radio cabins block flush against VIP booth (spans [-26.5, +7.5])
    cab_len, cab_cx = 34.0, -9.5
    add_box("WN_Cabins_BlackBase", (cab_cx, -45.6, 4.65), (cab_len, 4.8, 2.2), mats["black"], parent=stadium_root, collection=col)
    add_box("WN_Cabins_WinWall", (cab_cx, -45.6, 6.45), (cab_len, 4.6, 1.5), mats["white"], parent=stadium_root, collection=col)
    add_box("WN_Cabins_Windows", (cab_cx, -43.25, 6.45), (cab_len - 1.2, 0.16, 1.15), mats["glass_dark"], parent=stadium_root, collection=col)
    for mx in np.arange(cab_cx - cab_len / 2.0 + 2.4, cab_cx + cab_len / 2.0 - 1.0, 2.9):
        add_box("WN_Cabin_Mullion", (float(mx), -43.18, 6.45), (0.28, 0.22, 1.35), mats["white"], parent=stadium_root, collection=col)
    add_box("WN_Cabins_BlackTop", (cab_cx, -45.6, 7.85), (cab_len + 0.4, 4.9, 1.35), mats["black"], parent=stadium_root, collection=col)

    # RECESSED Northern Red Wall with BLACK VERTICAL PILASTERS at y_stad = -55.4 (EXACT SAME SETBACK AS ENTRANCE!)
    # Runs from north end of Pavilhão Social (x = +14.5) to the wide dark metal gates at x = -43.0!
    nwall_y = -55.4
    add_box("West_RedWall_Main", (-14.25, nwall_y + 0.25, 1.85), (57.5, 0.50, 3.7), mats["pink_wall"], parent=stadium_root, collection=col)
    add_box("West_RedWall_Pipe", (-14.25, nwall_y - 0.05, 2.15), (57.5, 0.08, 0.08), mats["red_brasil"], parent=stadium_root, collection=col)
    for px in np.arange(-42.5, 14.5, 3.8):
        add_box(f"West_BlackPilaster_{px:.1f}", (float(px), nwall_y - 0.02, 1.85), (0.42, 0.18, 3.72), mats["apt_dark"], parent=stadium_root, collection=col)
        if px < 10.5:
            add_box(f"West_HighWin_{px:.1f}", (float(px) + 1.9, nwall_y - 0.02, 2.75), (2.1, 0.10, 0.80), mats["glass_dark"], parent=stadium_root, collection=col)
            if int(abs(px)) % 8 == 0:
                add_box(f"West_AC_{px:.1f}", (float(px) + 1.9, nwall_y - 0.20, 3.05), (0.72, 0.36, 0.48), mats["white"], parent=stadium_root, collection=col)

    # Two wide dark vertical-slat metal gates near x = -43..-57 (773 R. Dr. João Pessoa) revealing North Stand behind!
    add_box("NW_Gate_Left", (-46.5, nwall_y + 0.10, 1.65), (6.0, 0.16, 3.3), mats["steel_dark"], parent=stadium_root, collection=col)
    add_box("NW_Gate_MidPillar", (-50.0, nwall_y + 0.10, 1.85), (0.85, 0.55, 3.7), mats["concrete_weathered"], parent=stadium_root, collection=col)
    add_box("NW_Gate_Right", (-53.5, nwall_y + 0.10, 1.65), (6.0, 0.16, 3.3), mats["steel_dark"], parent=stadium_root, collection=col)
    # Grey concrete party wall transitioning from NW gates (-56.5) to Studio Xavante podium (-71.8)
    add_box("NW_ConcretePartyWall", (-64.2, nwall_y + 0.25, 2.80), (15.5, 0.55, 5.6), mats["concrete_weathered"], parent=stadium_root, collection=col)

    add_box("West_ConcreteTower", (-15.0, -50.5, 5.8), (8.5, 6.2, 11.6), mats["concrete_weathered"], parent=stadium_root, collection=col)

    add_box("Dugout_Unified_Back", (-2.0, -37.95, 1.15), (18.5, 0.2, 2.2), mats["black"], parent=stadium_root, collection=col)
    add_box("Dugout_Unified_Roof", (-2.0, -37.25, 2.3), (19.0, 1.65, 0.18), mats["white"], parent=stadium_root, collection=col)
    add_box("Dugout_Unified_Bench", (-2.0, -37.45, 0.55), (17.8, 0.55, 0.16), mats["red_brasil"], parent=stadium_root, collection=col)

    # 7. 3 REAL RUST-BROWN STEEL LATTICE FLOODLIGHT TOWERS (2 East + 1 NW clear of Press Cabins; SW lighting on Pavilhão roof!)
    build_floodlight_mast("Floodlight_NE", -24.0, 57.5, 30.0, 0.0, mats["rust_steel"], mats["lamp"], parent_root=stadium_root, collection=col)
    build_floodlight_mast("Floodlight_SE", 30.0, 57.5, 30.0, 0.0, mats["rust_steel"], mats["lamp"], parent_root=stadium_root, collection=col)
    build_floodlight_mast("Floodlight_NW", -30.5, -42.5, 31.0, math.radians(165), mats["rust_steel"], mats["lamp"], parent_root=stadium_root, collection=col)

    # 8. REAL STREET-VIEW TERRAIN, STREETS, CANAL, BUILDINGS, VEHICLES & PEOPLE
    build_terrain_and_canal(mats, col)
    build_bordering_streets(mats, col)
    build_surrounding_buildings_and_pois(mats, col)

    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_BLEND)
    print(f"[Save] Saved editable Blender project: {OUTPUT_BLEND}")

    merge_meshes_by_material(col)

    tmp_glb = OUTPUT_GLB + ".tmp.glb"
    bpy.ops.export_scene.gltf(
        filepath=tmp_glb,
        export_format="GLB",
        export_apply=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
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
