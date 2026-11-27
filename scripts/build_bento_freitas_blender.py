import math
import os
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler

ROOT_DIR = r"C:\Users\User\Desktop\bentofreitas"
OUTPUT_BLEND = os.path.join(ROOT_DIR, "Estadio_Bento_Freitas_Blender.blend")
OUTPUT_GLB = os.path.join(ROOT_DIR, "Estadio_Bento_Freitas_Blender.glb")


# ---------------------------------------------------------------------------
# Helpers: Materials & Procedural Textures
# ---------------------------------------------------------------------------

def make_material(name, color, roughness=0.8, metallic=0.0, emission=None, emission_strength=0.0, alpha=1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None and emission_strength > 0.0:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    if alpha < 1.0:
        bsdf.inputs["Alpha"].default_value = alpha
        mat.blend_method = "BLEND" if hasattr(mat, "blend_method") else None
    return mat


def make_pitch_texture(width=2048, height=1024):
    """Generates a crisp 2048x1024 football pitch texture with mowed stripes & FIFA markings."""
    # Total turf plane is 118m (X) x 80m (Y); official pitch is 105m x 68m centered.
    plane_w, plane_h = 118.0, 80.0
    pitch_w, pitch_h = 105.0, 68.0

    xs = np.linspace(-plane_w / 2.0, plane_w / 2.0, width, dtype=np.float32)
    ys = np.linspace(-plane_h / 2.0, plane_h / 2.0, height, dtype=np.float32)
    X, Y = np.meshgrid(xs, ys)

    # Alternating mowed stripes (~5.8m wide)
    stripe = (np.floor((X + pitch_w / 2.0) / 5.833) % 2).astype(np.float32)
    # Subtle organic turf variation
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 0.018, size=(height, width)).astype(np.float32)

    # Base turf colors (rich natural stadium grass)
    r = np.where(stripe > 0.5, 0.145, 0.115) + noise * 0.7
    g = np.where(stripe > 0.5, 0.345, 0.285) + noise
    b = np.where(stripe > 0.5, 0.095, 0.078) + noise * 0.5

    # Slightly darker border grass outside touchlines
    outside = (np.abs(X) > pitch_w / 2.0) | (np.abs(Y) > pitch_h / 2.0)
    r = np.where(outside, r * 0.85, r)
    g = np.where(outside, g * 0.88, g)
    b = np.where(outside, b * 0.85, b)

    # White FIFA field lines (width ~0.16m for crisp visibility)
    lw = 0.16
    hw = pitch_w / 2.0  # 52.5
    hh = pitch_h / 2.0  # 34.0

    lines = np.zeros((height, width), dtype=bool)
    # Outer boundary
    lines |= (np.abs(np.abs(X) - hw) < lw) & (np.abs(Y) <= hh + lw)
    lines |= (np.abs(np.abs(Y) - hh) < lw) & (np.abs(X) <= hw + lw)
    # Halfway line
    lines |= (np.abs(X) < lw) & (np.abs(Y) <= hh)
    # Center circle (r = 9.15m) & center spot
    dist_c = np.sqrt(X * X + Y * Y)
    lines |= np.abs(dist_c - 9.15) < lw
    lines |= dist_c < 0.35

    # Both penalty areas (16.5m deep, 40.32m wide -> y in [-20.16, 20.16])
    for side in (-1.0, 1.0):
        gx = side * hw
        px_edge = side * (hw - 16.5)
        gx_small = side * (hw - 5.5)
        pen_spot_x = side * (hw - 11.0)

        # Penalty box
        lines |= (np.abs(X - px_edge) < lw) & (np.abs(Y) <= 20.16 + lw)
        in_pen_x = (X >= min(gx, px_edge)) & (X <= max(gx, px_edge))
        lines |= (np.abs(np.abs(Y) - 20.16) < lw) & in_pen_x

        # Goal area (5.5m deep, 18.32m wide -> y in [-9.16, 9.16])
        lines |= (np.abs(X - gx_small) < lw) & (np.abs(Y) <= 9.16 + lw)
        in_goal_x = (X >= min(gx, gx_small)) & (X <= max(gx, gx_small))
        lines |= (np.abs(np.abs(Y) - 9.16) < lw) & in_goal_x

        # Penalty spot & arc (r = 9.15m outside penalty box)
        d_pen = np.sqrt((X - pen_spot_x) ** 2 + Y ** 2)
        lines |= d_pen < 0.28
        outside_pen = (X < px_edge) if side > 0 else (X > px_edge)
        lines |= (np.abs(d_pen - 9.15) < lw) & outside_pen

        # Corner arcs (r = 1.0m)
        for cy in (-hh, hh):
            d_cor = np.sqrt((X - gx) ** 2 + (Y - cy) ** 2)
            in_field = (np.abs(X) <= hw) & (np.abs(Y) <= hh)
            lines |= (np.abs(d_cor - 1.0) < lw) & in_field

    r = np.where(lines, 0.93, r)
    g = np.where(lines, 0.94, g)
    b = np.where(lines, 0.92, b)

    rgba = np.ones((height, width, 4), dtype=np.float32)
    rgba[:, :, 0] = np.clip(r, 0.0, 1.0)
    rgba[:, :, 1] = np.clip(g, 0.0, 1.0)
    rgba[:, :, 2] = np.clip(b, 0.0, 1.0)

    img = bpy.data.images.new("Pitch_Grass_Tex", width=width, height=height, alpha=False)
    img.pixels.foreach_set(rgba.ravel())
    img.pack()

    mat = bpy.data.materials.new(name="Mat_Pitch")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.92
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = img
    links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    return mat


# ---------------------------------------------------------------------------
# Helpers: Geometry Builders
# ---------------------------------------------------------------------------

def add_box(name, center, size, mat, rot_z=0.0, rot_x=0.0, rot_y=0.0, collection=None):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.rotation_euler = Euler((rot_x, rot_y, rot_z), "XYZ")
    obj.data.materials.append(mat)
    return obj


def add_cylinder(name, center, radius, depth, mat, segments=12, rot=(0.0, 0.0, 0.0), collection=None):
    mesh = bpy.data.meshes.new(name)
    obj = bpy.data.objects.new(name, mesh)
    (collection or bpy.context.scene.collection).objects.link(obj)
    bm = bmesh.new()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segments,
        radius1=radius,
        radius2=radius,
        depth=depth,
    )
    bm.to_mesh(mesh)
    bm.free()
    obj.location = Vector(center)
    obj.rotation_euler = Euler(rot, "XYZ")
    obj.data.materials.append(mat)
    return obj


def add_3d_text(name, body, location, rotation, size, mat, extrude=0.08, align_x="CENTER", collection=None):
    curve = bpy.data.curves.new(name=f"{name}_curve", type="FONT")
    curve.body = body
    curve.size = size
    curve.extrude = extrude
    curve.align_x = align_x
    curve.align_y = "CENTER"
    obj = bpy.data.objects.new(name, curve)
    (collection or bpy.context.scene.collection).objects.link(obj)
    obj.location = Vector(location)
    obj.rotation_euler = Euler(rotation, "XYZ")
    obj.data.materials.append(mat)

    # Convert font curve to clean mesh for glTF export
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    return bpy.context.active_object


def add_sloped_railing(name, p_start, p_end, mat_rail, height=1.1, post_spacing=1.8, parent=None, collection=None):
    """Builds a sloped metal guardrail (top bar, mid bar, and vertical posts) from 3D point p_start to p_end."""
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

    # Top and mid metal bars aligned along the slope
    for tag, z_off, thick in (("Top", height, 0.07), ("Mid", height * 0.52, 0.05)):
        bar = add_box(
            f"{name}_{tag}",
            (mid.x, mid.y, mid.z + z_off),
            (total_len, thick, thick),
            mat_rail,
            rot_y=pitch,
            rot_z=yaw,
            collection=collection,
        )
        if parent:
            bar.parent = parent

    # Vertical posts along the slope
    num_posts = max(2, int(math.ceil(total_len / post_spacing)) + 1)
    for k in range(num_posts):
        t = k / (num_posts - 1)
        pt = v0.lerp(v1, t)
        post = add_box(
            f"{name}_Post_{k}",
            (pt.x, pt.y, pt.z + height * 0.5),
            (0.06, 0.06, height),
            mat_rail,
            collection=collection,
        )
        if parent:
            post.parent = parent


def build_stepped_stand(
    name,
    length,
    num_steps,
    step_depth,
    step_height,
    base_z,
    mat_concrete,
    mat_wall,
    mat_rail,
    mat_parapet,
    origin,
    rot_z=0.0,
    vomitory_positions=None,
    stair_specs=None,
    mat_yellow=None,
    mat_red=None,
    mat_dark=None,
    parapet_height=2.1,
    side_wall_left=True,
    side_wall_right=True,
    collection=None,
):
    """
    Builds a realistic stepped concrete grandstand centered along local X in [-length/2, +length/2],
    rising along local +Y (away from the pitch).
    """
    parent = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(parent)
    parent.location = Vector(origin)
    parent.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")

    def link_child(obj):
        obj.parent = parent
        return obj

    total_depth = num_steps * step_depth
    top_z = base_z + num_steps * step_height

    # 1. Lower perimeter wall facing pitch (local y = 0)
    link_child(add_box(f"{name}_LowerWall", (0.0, -0.25, base_z / 2.0), (length, 0.5, base_z), mat_wall, collection=collection))

    # Safety railing on top of lower wall
    rail_z = base_z + 0.55
    link_child(add_box(f"{name}_RailTop", (0.0, -0.08, base_z + 1.05), (length, 0.08, 0.08), mat_rail, collection=collection))
    link_child(add_box(f"{name}_RailMid", (0.0, -0.08, rail_z), (length, 0.06, 0.06), mat_rail, collection=collection))
    post_step = 4.0
    for px in np.arange(-length / 2.0 + 1.0, length / 2.0, post_step):
        link_child(add_box(f"{name}_RailPost", (float(px), -0.08, base_z + 0.55), (0.08, 0.08, 1.1), mat_rail, collection=collection))

    # 2. Stepped concrete tiers (with real open-top rectangular cutouts for vomitories!)
    v_step_start = max(3, int(num_steps * 0.34))
    v_step_end = min(num_steps - 2, v_step_start + 3)  # 3 tiers deep opening
    vom_half_w = 1.65

    for i in range(num_steps):
        y_pos = (i + 0.5) * step_depth
        z_top = base_z + (i + 1) * step_height
        block_h = step_height + 0.55

        if vomitory_positions and (v_step_start <= i < v_step_end):
            # Split this tier horizontally around each vomitory opening so the stairwell is truly open!
            sorted_voms = sorted(vomitory_positions)
            cursor = -length / 2.0
            seg_idx = 0
            for vx in sorted_voms:
                gap_l = max(cursor, vx - vom_half_w)
                gap_r = min(length / 2.0, vx + vom_half_w)
                if gap_l - cursor > 0.1:
                    seg_len = gap_l - cursor
                    seg_cx = (cursor + gap_l) * 0.5
                    link_child(add_box(
                        f"{name}_Tier_{i:02d}_s{seg_idx}",
                        (seg_cx, y_pos, z_top - block_h / 2.0),
                        (seg_len, step_depth + 0.04, block_h),
                        mat_concrete,
                        collection=collection,
                    ))
                    seg_idx += 1
                cursor = max(cursor, gap_r)
            if length / 2.0 - cursor > 0.1:
                seg_len = length / 2.0 - cursor
                seg_cx = (cursor + length / 2.0) * 0.5
                link_child(add_box(
                    f"{name}_Tier_{i:02d}_s{seg_idx}",
                    (seg_cx, y_pos, z_top - block_h / 2.0),
                    (seg_len, step_depth + 0.04, block_h),
                    mat_concrete,
                    collection=collection,
                ))
        else:
            link_child(add_box(
                f"{name}_Tier_{i:02d}",
                (0.0, y_pos, z_top - block_h / 2.0),
                (length, step_depth + 0.04, block_h),
                mat_concrete,
                collection=collection,
            ))

    # 3. Structural support pillars underneath stand (skip any pillar that would land inside a vomitory!)
    pillar_spacing = 8.5
    for px in np.arange(-length / 2.0 + 2.0, length / 2.0, pillar_spacing):
        if vomitory_positions and any(abs(float(px) - vx) < 2.3 for vx in vomitory_positions):
            continue
        # Mid and back columns
        for frac in (0.45, 0.92):
            py = frac * total_depth
            pz = base_z + frac * (top_z - base_z)
            link_child(add_box(f"{name}_Pillar", (float(px), py, pz / 2.0), (0.55, 0.55, pz), mat_concrete, collection=collection))

    # 4. Back parapet wall & sloped metal guardrails on free stand ends (NO solid end walls!)
    link_child(add_box(
        f"{name}_BackParapet",
        (0.0, total_depth + 0.25, (top_z + parapet_height) / 2.0),
        (length + 0.2, 0.5, top_z + parapet_height),
        mat_parapet,
        collection=collection,
    ))
    if side_wall_left:
        add_sloped_railing(
            f"{name}_EndRail_L",
            (-length / 2.0 + 0.05, 0.0, base_z),
            (-length / 2.0 + 0.05, total_depth, top_z),
            mat_rail,
            height=1.1,
            parent=parent,
            collection=collection,
        )
    if side_wall_right:
        add_sloped_railing(
            f"{name}_EndRail_R",
            (length / 2.0 - 0.05, 0.0, base_z),
            (length / 2.0 - 0.05, total_depth, top_z),
            mat_rail,
            height=1.1,
            parent=parent,
            collection=collection,
        )

    # 5. Vomitories: OPEN-TOP, OPEN-FRONT recessed stairwell hole with walls on Left, Right, and Back (above doorway) + metal guardrails!
    if vomitory_positions:
        v_y0 = v_step_start * step_depth
        v_y1 = v_step_end * step_depth
        v_depth = v_y1 - v_y0
        v_cy = (v_y0 + v_y1) * 0.5
        v_z_front = base_z + v_step_start * step_height
        v_z_back = base_z + v_step_end * step_height
        v_floor_z = max(0.2, v_z_front - 2.3)
        door_top_z = v_floor_z + 2.15  # Height of the internal doorway opening under the back wall

        for idx, vx in enumerate(vomitory_positions):
            # Recessed internal stairwell floor + 5 descending steps into the hole
            link_child(add_box(
                f"{name}_VomFloor_{idx}",
                (vx, v_cy, v_floor_z),
                (vom_half_w * 2.0, v_depth + 0.4, 0.22),
                mat_dark or mat_rail,
                collection=collection,
            ))
            # Dark doorway hole recessed into the back wall leading under the upper tiers
            link_child(add_box(
                f"{name}_VomDoorHole_{idx}",
                (vx, v_y1 + 0.55, (v_floor_z + door_top_z) * 0.5),
                (vom_half_w * 1.75, 0.9, door_top_z - v_floor_z),
                mat_dark or mat_rail,
                collection=collection,
            ))

            # Padrão unificado do estádio: interior vermelho + acabamento externo preto em TODOS os vomitórios
            wall_mat = mat_red or mat_concrete
            outer_mat = mat_dark or mat_rail

            # Left & Right walls (sloped cleanly along the tiers, open on top, NO front wall!)
            for seg in range(3):
                sy0 = v_y0 + (seg / 3.0) * v_depth
                sy1 = v_y0 + ((seg + 1) / 3.0) * v_depth
                scy = (sy0 + sy1) * 0.5
                s_top = base_z + (v_step_start + seg + 1) * step_height + 0.45
                s_h = s_top - v_floor_z
                s_cz = v_floor_z + s_h * 0.5
                link_child(add_box(f"{name}_VomL_{idx}_{seg}", (vx - vom_half_w - 0.10, scy, s_cz), (0.20, (sy1 - sy0) + 0.04, s_h), wall_mat, collection=collection))
                link_child(add_box(f"{name}_VomR_{idx}_{seg}", (vx + vom_half_w + 0.10, scy, s_cz), (0.20, (sy1 - sy0) + 0.04, s_h), wall_mat, collection=collection))
                # Acabamento externo preto padronizado nas laterais de todos os vomitórios
                link_child(add_box(f"{name}_VomOutL_{idx}_{seg}", (vx - vom_half_w - 0.22, scy, s_cz + 0.15), (0.06, (sy1 - sy0) + 0.04, s_h * 0.58), outer_mat, collection=collection))
                link_child(add_box(f"{name}_VomOutR_{idx}_{seg}", (vx + vom_half_w + 0.22, scy, s_cz + 0.15), (0.06, (sy1 - sy0) + 0.04, s_h * 0.58), outer_mat, collection=collection))

            # Caminho amarelo de segurança completo do início ao fim da arquibancada na altura de cada vomitório
            if mat_yellow:
                # 1) Do primeiro degrau até a entrada frontal do vomitório (centralizado em vx)
                for i in range(v_step_start):
                    y_pos = (i + 0.5) * step_depth
                    z_top = base_z + (i + 1) * step_height + 0.025
                    link_child(add_box(f"{name}_VomPathBot_{idx}_{i:02d}", (vx, y_pos, z_top), (2.2, step_depth * 0.96, 0.05), mat_yellow, collection=collection))
                # 2) Degraus laterais amarelos ladeando o vomitório (esquerda e direita)
                for i in range(v_step_start, v_step_end):
                    y_pos = (i + 0.5) * step_depth
                    z_top = base_z + (i + 1) * step_height + 0.025
                    for side_s in (-1.0, 1.0):
                        sx_side = vx + side_s * (vom_half_w + 0.88)
                        link_child(add_box(f"{name}_VomPathSide_{idx}_{i:02d}_{side_s}", (sx_side, y_pos, z_top), (1.3, step_depth * 0.96, 0.05), mat_yellow, collection=collection))
                # 3) Do topo do vomitório até o último degrau da arquibancada (centralizado em vx)
                for i in range(v_step_end, num_steps):
                    y_pos = (i + 0.5) * step_depth
                    z_top = base_z + (i + 1) * step_height + 0.025
                    link_child(add_box(f"{name}_VomPathTop_{idx}_{i:02d}", (vx, y_pos, z_top), (2.2, step_depth * 0.96, 0.05), mat_yellow, collection=collection))

            # Back wall ABOVE the doorway hole (open below for the doorway!)
            back_top_z = v_z_back + 0.45
            lintel_h = max(0.35, back_top_z - door_top_z)
            link_child(add_box(
                f"{name}_VomBackLintel_{idx}",
                (vx, v_y1 + 0.12, door_top_z + lintel_h * 0.5),
                (vom_half_w * 2.0 + 0.44, 0.24, lintel_h),
                wall_mat,
                collection=collection,
            ))
            # Left & right jambs flanking the doorway opening on the back wall
            jamb_w = 0.28
            jamb_h = door_top_z - v_floor_z
            link_child(add_box(f"{name}_VomJambL_{idx}", (vx - vom_half_w + jamb_w * 0.5, v_y1 + 0.12, v_floor_z + jamb_h * 0.5), (jamb_w, 0.24, jamb_h), wall_mat, collection=collection))
            link_child(add_box(f"{name}_VomJambR_{idx}", (vx + vom_half_w - jamb_w * 0.5, v_y1 + 0.12, v_floor_z + jamb_h * 0.5), (jamb_w, 0.24, jamb_h), wall_mat, collection=collection))

            # Thin dark metal guardrails along Left, Right, and Back edges of the vomitory hole (matching photo!)
            add_sloped_railing(
                f"{name}_VomRailL_{idx}",
                (vx - vom_half_w - 0.10, v_y0, v_z_front + 0.45),
                (vx - vom_half_w - 0.10, v_y1 + 0.12, back_top_z),
                mat_rail,
                height=0.65,
                post_spacing=1.5,
                parent=parent,
                collection=collection,
            )
            add_sloped_railing(
                f"{name}_VomRailR_{idx}",
                (vx + vom_half_w + 0.10, v_y0, v_z_front + 0.45),
                (vx + vom_half_w + 0.10, v_y1 + 0.12, back_top_z),
                mat_rail,
                height=0.65,
                post_spacing=1.5,
                parent=parent,
                collection=collection,
            )
            add_sloped_railing(
                f"{name}_VomRailBack_{idx}",
                (vx - vom_half_w - 0.10, v_y1 + 0.12, back_top_z),
                (vx + vom_half_w + 0.10, v_y1 + 0.12, back_top_z),
                mat_rail,
                height=0.65,
                post_spacing=1.6,
                parent=parent,
                collection=collection,
            )

    # 6. Painted access stairways (yellow / red stripes just like Bento Freitas!)
    if stair_specs:
        for s_idx, (sx, color_key) in enumerate(stair_specs):
            s_mat = mat_red if color_key == "red" else mat_yellow
            if s_mat is None:
                continue
            for i in range(num_steps):
                y_pos = (i + 0.5) * step_depth
                z_top = base_z + (i + 1) * step_height + 0.025
                link_child(add_box(
                    f"{name}_Stair_{s_idx}_{i:02d}",
                    (sx, y_pos, z_top),
                    (1.5, step_depth * 0.96, 0.05),
                    s_mat,
                    collection=collection,
                ))

    return parent


def add_quad_prism(name, p0, p1, p2, p3, z_bot, z_top, mat, collection=None):
    """Creates a clean watertight 3D prism from a 2D quad (p0,p1,p2,p3) extruded from z_bot to z_top."""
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
    bm.to_mesh(mesh)
    bm.free()
    obj.data.materials.append(mat)
    return obj


def build_continuous_corner(
    name,
    corner_inner,
    dir_a,
    dir_b,
    num_steps,
    step_depth,
    step_height,
    base_z,
    parapet_height,
    mat_concrete,
    mat_wall,
    mat_rail,
    mat_parapet,
    mat_dark=None,
    mat_red=None,
    mat_yellow=None,
    segments=3,
    r_inner=4.2,
    tunnel_opening=False,
    red_vomitory=False,
    collection=None,
):
    """
    Connects two perpendicular stands meeting near `corner_inner` with a continuous curved/chamfered
    corner of stepped tiers, lower wall, safety railing, and back parapet (ZERO dividing walls!).
    - `corner_inner`: (cx, cy) pivot point at the inner corner where the two pitch-facing walls meet
    - `dir_a`: unit 2D vector pointing OUTWARD (away from pitch) for Stand A
    - `dir_b`: unit 2D vector pointing OUTWARD (away from pitch) for Stand B
    The corner sweeps smoothly from angle of `dir_a` to angle of `dir_b` around `corner_inner`.
    """
    parent = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(parent)

    def link(o):
        o.parent = parent
        return o

    cx, cy = corner_inner
    ax, ay = dir_a
    bx, by = dir_b
    ang_a = math.atan2(ay, ax)
    ang_b = math.atan2(by, bx)
    # Shortest angular sweep (90 deg)
    diff = (ang_b - ang_a + math.pi) % (2.0 * math.pi) - math.pi

    # Center of the arc sits r_inner inward along -(dir_a + dir_b)
    ox = cx - (ax + bx) * r_inner
    oy = cy - (ay + by) * r_inner

    def arc_pt(t, radial_offset):
        ang = ang_a + diff * t
        r = r_inner + radial_offset
        return (ox + math.cos(ang) * r, oy + math.sin(ang) * r)

    # Custom segment stops: wider middle bay when tunnel_opening (ambulance exit) is enabled
    if tunnel_opening and segments == 3:
        t_stops = [0.0, 0.24, 0.76, 1.0]
    else:
        t_stops = [s / segments for s in range(segments + 1)]

    total_depth = num_steps * step_depth
    top_z = base_z + num_steps * step_height

    # 1. Lower perimeter wall & railing wrapping continuously around the curve
    for s in range(segments):
        t0 = t_stops[s]
        t1 = t_stops[s + 1]
        # Skip middle segment lower wall for the wide ambulance emergency exit!
        if tunnel_opening and s == segments // 2:
            continue
        p0 = arc_pt(t0, -0.5)
        p1 = arc_pt(t1, -0.5)
        p2 = arc_pt(t1, 0.05)
        p3 = arc_pt(t0, 0.05)
        link(add_quad_prism(f"{name}_LowerWall_{s}", p0, p1, p2, p3, 0.0, base_z, mat_wall, collection))
        # Top railing bar
        rp0 = arc_pt(t0, -0.14)
        rp1 = arc_pt(t1, -0.14)
        rp2 = arc_pt(t1, -0.04)
        rp3 = arc_pt(t0, -0.04)
        link(add_quad_prism(f"{name}_RailTop_{s}", rp0, rp1, rp2, rp3, base_z + 0.98, base_z + 1.08, mat_rail, collection))
        link(add_quad_prism(f"{name}_RailMid_{s}", rp0, rp1, rp2, rp3, base_z + 0.50, base_z + 0.58, mat_rail, collection))

    # 2. Continuous curved/chamfered stepped concrete tiers
    tunnel_clear_steps = 6  # z = 2.5 + 6 * 0.48 = 5.38m clearance for ambulance!
    for i in range(num_steps):
        r0 = i * step_depth
        r1 = (i + 1) * step_depth + 0.04
        z_top = base_z + (i + 1) * step_height
        z_bot = z_top - (step_height + 0.55)

        for s in range(segments):
            if tunnel_opening and s == segments // 2 and i < tunnel_clear_steps:
                continue
            t0 = t_stops[s]
            t1 = t_stops[s + 1]
            p0 = arc_pt(t0, r0)
            p1 = arc_pt(t1, r0)
            p2 = arc_pt(t1, r1)
            p3 = arc_pt(t0, r1)
            link(add_quad_prism(f"{name}_Tier_{i:02d}_{s}", p0, p1, p2, p3, z_bot, z_top, mat_concrete, collection))

    # 3. Continuous back parapet wall wrapping around the outer curve
    for s in range(segments):
        t0 = t_stops[s]
        t1 = t_stops[s + 1]
        p0 = arc_pt(t0, total_depth)
        p1 = arc_pt(t1, total_depth)
        p2 = arc_pt(t1, total_depth + 0.55)
        p3 = arc_pt(t0, total_depth + 0.55)
        link(add_quad_prism(f"{name}_Parapet_{s}", p0, p1, p2, p3, 0.0, top_z + parapet_height, mat_parapet, collection))

    # 4. Wide Ambulance Emergency Exit Tunnel (walls, overhead lintel beam, dark interior, yellow side stairs)
    if tunnel_opening:
        mid_s = segments // 2
        t0 = t_stops[mid_s]
        t1 = t_stops[mid_s + 1]
        bridge_z = base_z + tunnel_clear_steps * step_height

        # Flanking concrete retaining walls along both sides of the wide ambulance driveway
        for edge_t in (t0, t1):
            tp0 = arc_pt(edge_t, -0.45)
            tp1 = arc_pt(edge_t, total_depth - 0.5)
            ang = ang_a + diff * edge_t + math.pi / 2.0
            dx, dy = math.cos(ang) * 0.25, math.sin(ang) * 0.25
            link(add_quad_prism(
                f"{name}_TunnelWall_{edge_t:.2f}",
                (tp0[0] - dx, tp0[1] - dy),
                (tp0[0] + dx, tp0[1] + dy),
                (tp1[0] + dx, tp1[1] + dy),
                (tp1[0] - dx, tp1[1] - dy),
                0.0,
                bridge_z,
                mat_wall,
                collection,
            ))

        # Parede de guarda-corpo preta acima do vão da saída de ambulância (proteção dos degraus superiores)
        r_beam = tunnel_clear_steps * step_depth
        link(add_quad_prism(
            f"{name}_TunnelParapetBlack",
            arc_pt(t0, r_beam - 0.65),
            arc_pt(t1, r_beam - 0.65),
            arc_pt(t1, r_beam + 0.15),
            arc_pt(t0, r_beam + 0.15),
            bridge_z - 0.75,
            bridge_z + 1.45,
            mat_dark or mat_wall,
            collection,
        ))

        # Dark recessed interior under the bridged upper tiers
        link(add_quad_prism(
            f"{name}_TunnelDark",
            arc_pt(t0, r_beam + 0.6),
            arc_pt(t1, r_beam + 0.6),
            arc_pt(t1, total_depth - 0.2),
            arc_pt(t0, total_depth - 0.2),
            0.0,
            bridge_z - 0.7,
            mat_dark or mat_rail,
            collection,
        ))

        # Yellow stairs flanking the ambulance exit (matching Image 2!)
        if mat_yellow:
            for side_t in (t0 - 0.045, t1 + 0.045):
                for i in range(num_steps):
                    z_top = base_z + (i + 1) * step_height + 0.03
                    p0 = arc_pt(side_t - 0.025, i * step_depth)
                    p1 = arc_pt(side_t + 0.025, i * step_depth)
                    p2 = arc_pt(side_t + 0.025, (i + 1) * step_depth)
                    p3 = arc_pt(side_t - 0.025, (i + 1) * step_depth)
                    link(add_quad_prism(f"{name}_Stair_{side_t:.2f}_{i:02d}", p0, p1, p2, p3, z_top - 0.05, z_top, mat_yellow, collection))

    # 5. Optional NE Corner Open-Top, Open-Front Red-Walled Vomitory Hole (walls on sides + back above doorway)
    if red_vomitory and mat_red:
        t0 = 0.64
        t1 = 0.86
        r_v0 = 1.6
        r_v1 = 5.4
        vz = base_z + 1.8 * step_height
        # Dark recessed floor inside the open stairwell
        link(add_quad_prism(
            f"{name}_RedVomFloor",
            arc_pt(t0, r_v0),
            arc_pt(t1, r_v0),
            arc_pt(t1, r_v1),
            arc_pt(t0, r_v1),
            vz - 1.2,
            vz + 0.15,
            mat_dark or mat_rail,
            collection,
        ))
        # Red side walls (open on top & open in front!)
        for side_t in (t0, t1):
            link(add_quad_prism(
                f"{name}_RedVomSide_{side_t:.2f}",
                arc_pt(side_t - 0.025, r_v0),
                arc_pt(side_t + 0.025, r_v0),
                arc_pt(side_t + 0.025, r_v1),
                arc_pt(side_t - 0.025, r_v1),
                vz - 0.8,
                vz + 1.55,
                mat_red,
                collection,
            ))
        # Red back wall lintel above the dark doorway
        link(add_quad_prism(
            f"{name}_RedVomBack",
            arc_pt(t0 - 0.025, r_v1 - 0.25),
            arc_pt(t1 + 0.025, r_v1 - 0.25),
            arc_pt(t1 + 0.025, r_v1 + 0.10),
            arc_pt(t0 - 0.025, r_v1 + 0.10),
            vz + 0.95,
            vz + 1.55,
            mat_red,
            collection,
        ))

    return parent


def build_goal(name, x_pos, facing_dir, mat_white, mat_net, collection=None):
    """Builds an official 7.32m x 2.44m 3D goal with net at x_pos."""
    parent = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(parent)
    parent.location = Vector((x_pos, 0.0, 0.0))

    half_w = 3.66
    h = 2.44
    d_top = 1.15
    d_bot = 2.05
    r = 0.065

    def link(o):
        o.parent = parent
        return o

    # Posts & crossbar
    link(add_cylinder(f"{name}_PostL", (0.0, -half_w, h / 2.0), r, h, mat_white, 12, collection=collection))
    link(add_cylinder(f"{name}_PostR", (0.0, half_w, h / 2.0), r, h, mat_white, 12, collection=collection))
    link(add_cylinder(f"{name}_Crossbar", (0.0, 0.0, h), r, half_w * 2.0 + r * 2.0, mat_white, 12, rot=(math.pi / 2.0, 0.0, 0.0), collection=collection))

    # Back net frame bars
    bx_top = -facing_dir * d_top
    bx_bot = -facing_dir * d_bot
    link(add_cylinder(f"{name}_BackTopBar", (bx_top, 0.0, h - 0.1), 0.035, half_w * 2.0, mat_white, 8, rot=(math.pi / 2.0, 0.0, 0.0), collection=collection))
    link(add_cylinder(f"{name}_BackBotBar", (bx_bot, 0.0, 0.04), 0.035, half_w * 2.0, mat_white, 8, rot=(math.pi / 2.0, 0.0, 0.0), collection=collection))

    # Semi-transparent net panels (back, top, left, right)
    link(add_box(f"{name}_NetTop", (bx_top / 2.0, 0.0, h - 0.05), (abs(bx_top), half_w * 2.0, 0.04), mat_net, collection=collection))
    back_angle = math.atan2(d_bot - d_top, h) * (-facing_dir)
    back_len = math.hypot(d_bot - d_top, h)
    link(add_box(f"{name}_NetBack", ((bx_top + bx_bot) / 2.0, 0.0, h / 2.0), (0.04, half_w * 2.0, back_len), mat_net, rot_y=back_angle, collection=collection))
    for sy in (-half_w, half_w):
        link(add_box(f"{name}_NetSide", (bx_bot / 2.0, sy, h / 2.0), (abs(bx_bot), 0.04, h), mat_net, collection=collection))
    return parent


def build_floodlight_mast(name, x, y, height, yaw, mat_pole, mat_metal, mat_lamp, lattice=False, collection=None):
    parent = bpy.data.objects.new(name, None)
    (collection or bpy.context.scene.collection).objects.link(parent)
    parent.location = Vector((x, y, 0.0))
    parent.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")

    def link(o):
        o.parent = parent
        return o

    if not lattice:
        # Red-and-black tubular steel mast (North side of Bento Freitas)
        link(add_cylinder(f"{name}_Base", (0.0, 0.0, 1.5), 0.65, 3.0, mat_metal, 10, collection=collection))
        link(add_cylinder(f"{name}_Pole", (0.0, 0.0, height / 2.0), 0.34, height, mat_pole, 12, collection=collection))
    else:
        # Lattice truss tower (South-West corner of Bento Freitas)
        w = 1.6
        for cx in (-w / 2.0, w / 2.0):
            for cy in (-w / 2.0, w / 2.0):
                link(add_box(f"{name}_Leg", (cx, cy, height / 2.0), (0.14, 0.14, height), mat_metal, collection=collection))
        for z in np.arange(2.5, height, 3.0):
            link(add_box(f"{name}_BraceX", (0.0, -w / 2.0, float(z)), (w, 0.1, 0.1), mat_metal, collection=collection))
            link(add_box(f"{name}_BraceX2", (0.0, w / 2.0, float(z)), (w, 0.1, 0.1), mat_metal, collection=collection))
            link(add_box(f"{name}_BraceY", (-w / 2.0, 0.0, float(z)), (0.1, w, 0.1), mat_metal, collection=collection))
            link(add_box(f"{name}_BraceY2", (w / 2.0, 0.0, float(z)), (0.1, w, 0.1), mat_metal, collection=collection))

    # Floodlight head frame + glowing lamps angled slightly downward toward pitch
    head_w, head_h = 5.4, 3.2
    link(add_box(f"{name}_Frame", (0.0, 0.0, height + 1.4), (head_w, 0.45, head_h), mat_metal, rot_x=math.radians(18), collection=collection))
    for row in range(3):
        for col in range(6):
            lx = -head_w / 2.0 + 0.55 + col * 0.86
            lz = height + 0.45 + row * 0.95
            link(add_box(f"{name}_Lamp_{row}_{col}", (lx, -0.28, lz), (0.62, 0.18, 0.55), mat_lamp, rot_x=math.radians(18), collection=collection))
    return parent


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    col = bpy.context.scene.collection

    # --- Materials matching Estádio Bento Freitas photos ---
    mat_pitch = make_pitch_texture()
    mat_concrete = make_material("Mat_Concrete_Light", (0.74, 0.72, 0.67), roughness=0.88)
    mat_concrete_dark = make_material("Mat_Concrete_Dark", (0.42, 0.42, 0.41), roughness=0.90)
    mat_wall_bluegrey = make_material("Mat_Wall_BlackPitch", (0.06, 0.06, 0.07), roughness=0.78)
    mat_red_brasil = make_material("Mat_Brasil_Red", (0.68, 0.08, 0.09), roughness=0.72)
    mat_pink_wall = make_material("Mat_SouthWest_RedWall", (0.76, 0.25, 0.28), roughness=0.80)
    mat_yellow_stair = make_material("Mat_Yellow_Stair", (0.90, 0.66, 0.12), roughness=0.78)
    mat_black = make_material("Mat_Black_Matte", (0.06, 0.06, 0.07), roughness=0.75)
    mat_white = make_material("Mat_White", (0.94, 0.94, 0.93), roughness=0.65)
    mat_metal_roof = make_material("Mat_Metal_Roof", (0.66, 0.70, 0.74), roughness=0.38, metallic=0.72)
    mat_glass_dark = make_material("Mat_Glass_Dark", (0.08, 0.12, 0.16), roughness=0.18, metallic=0.25)
    mat_steel_dark = make_material("Mat_Steel_Dark", (0.14, 0.14, 0.15), roughness=0.55, metallic=0.65)
    mat_pole_red = make_material("Mat_Pole_Red", (0.55, 0.07, 0.07), roughness=0.50, metallic=0.45)
    mat_lamp = make_material("Mat_Lamp_Glow", (1.0, 0.97, 0.88), roughness=0.2, emission=(1.0, 0.95, 0.82), emission_strength=2.2)
    mat_net = make_material("Mat_Goal_Net", (0.92, 0.92, 0.92), roughness=0.9, alpha=0.38)
    mat_asphalt = make_material("Mat_Asphalt", (0.19, 0.20, 0.21), roughness=0.94)
    mat_ground_outer = make_material("Mat_Outer_Ground", (0.24, 0.30, 0.20), roughness=0.95)
    mat_building_cream = make_material("Mat_Neighbor_Cream", (0.82, 0.79, 0.74), roughness=0.84)
    mat_roof_terracotta = make_material("Mat_Roof_Terracotta", (0.58, 0.24, 0.14), roughness=0.85)
    mat_foliage = make_material("Mat_Tree_Foliage", (0.12, 0.30, 0.10), roughness=0.92)
    mat_trunk = make_material("Mat_Tree_Trunk", (0.25, 0.17, 0.11), roughness=0.95)

    # -----------------------------------------------------------------------
    # 1. GRAMADO OFICIAL (118m x 80m turf plane with UVs mapped 0..1)
    # -----------------------------------------------------------------------
    pitch_mesh = bpy.data.meshes.new("Pitch_Turf")
    pitch_obj = bpy.data.objects.new("Pitch_Turf", pitch_mesh)
    col.objects.link(pitch_obj)
    bm = bmesh.new()
    v1 = bm.verts.new((-59.0, -40.0, 0.0))
    v2 = bm.verts.new((59.0, -40.0, 0.0))
    v3 = bm.verts.new((59.0, 40.0, 0.0))
    v4 = bm.verts.new((-59.0, 40.0, 0.0))
    face = bm.faces.new((v1, v2, v3, v4))
    uv_layer = bm.loops.layers.uv.new("UVMap")
    uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
    for loop, uv in zip(face.loops, uvs):
        loop[uv_layer].uv = uv
    bm.to_mesh(pitch_mesh)
    bm.free()
    pitch_obj.data.materials.append(mat_pitch)

    # Goals at x = -52.5 and x = +52.5
    build_goal("Goal_West", -52.5, 1.0, mat_white, mat_net, col)
    build_goal("Goal_East", 52.5, -1.0, mat_white, mat_net, col)

    # 4 Corner Flags
    for cx in (-52.5, 52.5):
        for cy in (-34.0, 34.0):
            add_cylinder(f"CornerFlag_Pole_{cx}_{cy}", (cx, cy, 0.78), 0.025, 1.56, mat_white, 8, collection=col)
            add_box(f"CornerFlag_Cloth_{cx}_{cy}", (cx + 0.2, cy, 1.38), (0.4, 0.02, 0.28), mat_red_brasil, collection=col)

    # Shared bowl dimensions so North, East, West and both curved corners align seamlessly!
    bowl_steps = 16
    bowl_step_d = 0.94
    bowl_step_h = 0.48
    bowl_base_z = 2.5
    corner_r_ne = 4.2
    corner_r_nw = 10.5  # Raio maior no canto Noroeste para a saída de emergência de ambulância (~8m de largura)

    # -----------------------------------------------------------------------
    # 2. ARQUIBANCADA NORTE (y = +38m, sem paredes laterais nos cantos!)
    # -----------------------------------------------------------------------
    north_x_min = -56.5 + corner_r_nw  # -46.0
    north_x_max = 56.5 - corner_r_ne   # +52.3
    north_len = north_x_max - north_x_min  # 98.3
    north_cx = (north_x_min + north_x_max) * 0.5  # +3.15
    north_voms = [-35.0, -19.0, -3.0, 13.0, 29.0, 41.0]
    north_stairs = []
    build_stepped_stand(
        name="Arquibancada_Norte",
        length=north_len,
        num_steps=bowl_steps,
        step_depth=bowl_step_d,
        step_height=bowl_step_h,
        base_z=bowl_base_z,
        mat_concrete=mat_concrete,
        mat_wall=mat_wall_bluegrey,
        mat_rail=mat_steel_dark,
        mat_parapet=mat_black,
        origin=(north_cx, 38.0, 0.0),
        rot_z=0.0,
        vomitory_positions=north_voms,
        stair_specs=north_stairs,
        mat_yellow=mat_yellow_stair,
        mat_red=mat_red_brasil,
        mat_dark=mat_black,
        parapet_height=2.2,
        side_wall_left=False,
        side_wall_right=False,
        collection=col,
    )

    # Osirnet signage panels on North Stand parapet
    for sx in (-46.0, -2.0):
        add_box(f"Sign_Osirnet_N_{sx}", (sx, 53.2, 11.4), (7.6, 0.35, 1.85), mat_black, collection=col)
        add_box(f"Sign_Osirnet_RedL_{sx}", (sx - 3.55, 53.15, 11.4), (0.55, 0.38, 1.85), mat_red_brasil, collection=col)
        add_box(f"Sign_Osirnet_RedR_{sx}", (sx + 3.55, 53.15, 11.4), (0.55, 0.38, 1.85), mat_red_brasil, collection=col)
        add_3d_text(f"Text_Osirnet_N_{sx}", "osirnet", (sx, 52.98, 11.35), (math.pi / 2.0, 0.0, 0.0), 1.05, mat_white, extrude=0.04, collection=col)

    # -----------------------------------------------------------------------
    # 3. ARQUIBANCADA LESTE (x = +56.5m, MAIS ALTA — 22 degraus, "A MAIOR E MAIS FIEL")
    # Recuo simétrico de altura tanto no lado esquerdo (NE) quanto no direito (SE)!
    # -----------------------------------------------------------------------
    east_steps = 22  # 6 degraus a mais que as alas de 16 degraus
    east_depth = east_steps * bowl_step_d  # 20.68m
    east_top_z = bowl_base_z + east_steps * bowl_step_h  # 13.06m
    east_parapet_h = 2.3
    east_y_south = -28.0
    east_y_north = 38.0 - corner_r_ne  # +33.8
    east_len = east_y_north - east_y_south  # 61.8m
    east_cy = (east_y_south + east_y_north) * 0.5  # +2.9
    east_voms = [-21.0, -7.0, 7.0, 21.0]
    east_stairs = []
    build_stepped_stand(
        name="Arquibancada_Leste",
        length=east_len,
        num_steps=east_steps,
        step_depth=bowl_step_d,
        step_height=bowl_step_h,
        base_z=bowl_base_z,
        mat_concrete=mat_concrete_dark,
        mat_wall=mat_wall_bluegrey,
        mat_rail=mat_steel_dark,
        mat_parapet=mat_black,
        origin=(56.5, east_cy, 0.0),
        rot_z=-math.pi / 2.0,
        vomitory_positions=east_voms,
        stair_specs=east_stairs,
        mat_yellow=mat_yellow_stair,
        mat_red=mat_red_brasil,
        mat_dark=mat_black,
        parapet_height=east_parapet_h,
        side_wall_left=False,   # Connects seamlessly to NE corner!
        side_wall_right=False,  # Connects seamlessly to SE lower angled wing!
        collection=col,
    )

    # Transição de altura (recuo escalonado na mureta preta superior) nos DOIS lados da Leste (NE e SE)
    for tag, join_y, dy_dir in (("NE", east_y_north, 1.0), ("SE", east_y_south, -1.0)):
        for i in range(bowl_steps, east_steps):
            rx0 = 56.5 + i * bowl_step_d
            rx1 = 56.5 + (i + 1) * bowl_step_d + 0.05
            step_top = bowl_base_z + (i + 1) * bowl_step_h
            y0 = join_y - 0.05 * dy_dir
            y1 = join_y + 0.45 * dy_dir
            add_quad_prism(
                f"East_{tag}_HeightStep_{i:02d}",
                (rx0, min(y0, y1)),
                (rx1, min(y0, y1)),
                (rx1, max(y0, y1)),
                (rx0, max(y0, y1)),
                step_top - 0.5,
                step_top + east_parapet_h,
                mat_black,
                collection=col,
            )

    # Ala Sul-Leste rebaixada (16 degraus) curvando PARA DENTRO em direção ao Pavilhão Social (~38°, exato como na foto aérea!)
    se_r_inner = 15.0
    se_ox = 56.5 - se_r_inner  # 41.5 (centro do arco para dentro do campo)
    se_oy = east_y_south       # -28.0
    se_ang0 = 0.0
    se_ang1 = -math.radians(38.0)  # Curva para dentro (-X, -Y) apontando exatamente para o canto do Pavilhão Social!

    def se_arc_pt(t, radial_offset):
        ang = se_ang0 + (se_ang1 - se_ang0) * t
        r = se_r_inner + radial_offset
        return (se_ox + math.cos(ang) * r, se_oy + math.sin(ang) * r)

    se_depth = bowl_steps * bowl_step_d
    se_top_z = bowl_base_z + bowl_steps * bowl_step_h

    # Muro inferior preto + guarda-corpo frontal acompanhando o ângulo para dentro
    add_quad_prism("SE_Wing_LowerWall", se_arc_pt(0.0, -0.5), se_arc_pt(1.0, -0.5), se_arc_pt(1.0, 0.05), se_arc_pt(0.0, 0.05), 0.0, bowl_base_z, mat_wall_bluegrey, col)
    add_sloped_railing("SE_Wing_FrontRail", (*se_arc_pt(0.0, -0.08), bowl_base_z), (*se_arc_pt(1.0, -0.08), bowl_base_z), mat_steel_dark, height=1.08, collection=col)

    # 16 degraus chanfrados para dentro (alinhados perfeitamente aos 16 primeiros degraus da Arquibancada Leste)
    for i in range(bowl_steps):
        r0 = i * bowl_step_d
        r1 = (i + 1) * bowl_step_d + 0.04
        z_top = bowl_base_z + (i + 1) * bowl_step_h
        z_bot = z_top - (bowl_step_h + 0.55)
        add_quad_prism(
            f"SE_Wing_Tier_{i:02d}",
            se_arc_pt(0.0, r0),
            se_arc_pt(1.0, r0),
            se_arc_pt(1.0, r1),
            se_arc_pt(0.0, r1),
            z_bot,
            z_top,
            mat_concrete_dark,
            col,
        )

    # Escada amarela na ala Sudeste (bem visível na foto!)
    for i in range(bowl_steps):
        z_top = bowl_base_z + (i + 1) * bowl_step_h + 0.03
        add_quad_prism(
            f"SE_Wing_Stair_{i:02d}",
            se_arc_pt(0.55, i * bowl_step_d),
            se_arc_pt(0.72, i * bowl_step_d),
            se_arc_pt(0.72, (i + 1) * bowl_step_d),
            se_arc_pt(0.55, (i + 1) * bowl_step_d),
            z_top - 0.05,
            z_top,
            mat_yellow_stair,
            col,
        )

    # Mureta superior preta acompanhando o ângulo da ala Sudeste
    add_quad_prism(
        "SE_Wing_BackParapet",
        se_arc_pt(0.0, se_depth),
        se_arc_pt(1.0, se_depth),
        se_arc_pt(1.0, se_depth + 0.55),
        se_arc_pt(0.0, se_depth + 0.55),
        0.0,
        se_top_z + 2.2,
        mat_black,
        col,
    )
    # Guarda-corpo metálico inclinado na borda livre Sul da ala Sudeste
    add_sloped_railing(
        "SE_Wing_EndRail",
        (*se_arc_pt(1.0, 0.0), bowl_base_z),
        (*se_arc_pt(1.0, se_depth), se_top_z),
        mat_steel_dark,
        height=1.15,
        collection=col,
    )

    # Iconic "A MAIOR E MAIS FIEL" banner facing the pitch on the taller East Stand top parapet
    add_3d_text(
        "Text_Maior_Mais_Fiel",
        "A  MAIOR  E  MAIS  FIEL",
        (56.5 + east_depth - 0.08, east_cy, east_top_z + east_parapet_h * 0.5),
        (math.pi / 2.0, 0.0, -math.pi / 2.0),
        1.75,
        mat_white,
        extrude=0.06,
        collection=col,
    )

    # Torre do Placar eletrônico atrás do centro da Arquibancada Leste (mantida intacta!)
    add_box("East_Scoreboard_Pillar", (56.5 + east_depth + 2.6, east_cy, 10.0), (2.4, 3.6, 20.0), mat_concrete, collection=col)
    add_box("East_Scoreboard_Box", (56.5 + east_depth + 2.2, east_cy, 17.8), (2.8, 9.6, 4.6), mat_black, collection=col)
    add_box("East_Scoreboard_TopSign", (56.5 + east_depth + 2.2, east_cy, 21.1), (0.6, 9.2, 2.0), mat_concrete_dark, collection=col)

    # Entrada Principal "ESTÁDIO BENTO FREITAS" alinhada à frente (junto à fachada Sul do Pavilhão Social e à rua!)
    ent_y = -54.5
    ent_cx = 63.0
    ent_w = 21.5
    # Calçada em frente à entrada e ao Pavilhão Social
    add_box("South_Sidewalk", (36.0, -56.8, -0.02), (82.0, 5.4, 0.18), mat_concrete, collection=col)
    # Parede inferior vermelha + 3 portões brancos + faixa preta divisória + letreiro superior vermelho com moldura escura
    add_box("Entrance_Red_Lower", (ent_cx, ent_y, 1.55), (ent_w, 0.55, 3.1), mat_red_brasil, collection=col)
    add_box("Entrance_Black_Cornice", (ent_cx, ent_y - 0.08, 3.22), (ent_w + 0.4, 0.68, 0.32), mat_black, collection=col)
    add_box("Entrance_Red_Upper", (ent_cx, ent_y, 4.65), (ent_w, 0.55, 2.65), mat_red_brasil, collection=col)
    # Moldura escura superior e lateral da fachada da entrada (como na foto real)
    add_box("Entrance_Frame_Top", (ent_cx, ent_y - 0.06, 6.08), (ent_w + 0.6, 0.68, 0.28), mat_black, collection=col)
    add_box("Entrance_Frame_L", (ent_cx - ent_w / 2.0 - 0.22, ent_y - 0.06, 3.1), (0.45, 0.68, 6.2), mat_black, collection=col)
    add_box("Entrance_Frame_R", (ent_cx + ent_w / 2.0 + 0.22, ent_y - 0.06, 3.1), (0.45, 0.68, 6.2), mat_black, collection=col)
    # 3 portões metálicos brancos + escudo rubro-negro
    for gx, gw in ((55.8, 3.2), (61.2, 3.2), (68.8, 4.6)):
        add_box(f"Entrance_Shutter_{gx}", (gx, ent_y - 0.28, 1.52), (gw, 0.12, 3.0), mat_white, collection=col)
    add_box("Entrance_Crest_Bg", (64.7, ent_y - 0.30, 1.65), (1.15, 0.10, 1.25), mat_black, collection=col)
    add_box("Entrance_Crest_Red", (64.7, ent_y - 0.33, 1.65), (0.75, 0.08, 0.85), mat_red_brasil, collection=col)
    add_3d_text(
        "Text_Estadio_Bento_Freitas",
        "ESTÁDIO BENTO FREITAS",
        (ent_cx, ent_y - 0.32, 4.62),
        (math.pi / 2.0, 0.0, 0.0),
        1.25,
        mat_white,
        extrude=0.07,
        collection=col,
    )

    # -----------------------------------------------------------------------
    # 4. ARQUIBANCADA OESTE (x = -56.5m, conectada à Curva Noroeste e com leve começo de curva no lado esquerdo/Sul-Oeste!)
    # -----------------------------------------------------------------------
    # Runs from y = -26.5 (meets SW gentle curve start!) to y = +27.5 (meets wider NW ambulance exit corner!)
    west_y_south = -26.5
    west_y_max = 38.0 - corner_r_nw  # +27.5
    west_len = west_y_max - west_y_south  # 54.0m
    west_cy = (west_y_south + west_y_max) / 2.0  # +0.5
    west_voms = [-15.0, 0.0, 15.0]
    west_stairs = []
    build_stepped_stand(
        name="Arquibancada_Oeste",
        length=west_len,
        num_steps=bowl_steps,
        step_depth=bowl_step_d,
        step_height=bowl_step_h,
        base_z=bowl_base_z,
        mat_concrete=mat_concrete,
        mat_wall=mat_wall_bluegrey,
        mat_rail=mat_steel_dark,
        mat_parapet=mat_black,
        origin=(-56.5, west_cy, 0.0),
        rot_z=math.pi / 2.0,
        vomitory_positions=west_voms,
        stair_specs=west_stairs,
        mat_yellow=mat_yellow_stair,
        mat_red=mat_red_brasil,
        mat_dark=mat_black,
        parapet_height=2.2,
        side_wall_left=False,   # Conecta suavemente ao começo de curva Sudoeste!
        side_wall_right=False,  # Connects seamlessly to NW corner!
        collection=col,
    )

    # Leve começo de curva no lado esquerdo (Sul-Oeste) da Arquibancada Oeste (conforme foto!)
    sw_curve_segs = 2
    sw_r_inner = 14.0
    sw_ox = -56.5 + sw_r_inner  # Centro do arco suave para dentro do campo
    sw_oy = west_y_south        # -26.5
    sw_ang0 = math.pi           # Aponta para -X (alinhado com a Arquibancada Oeste)
    sw_ang1 = math.pi + math.radians(34.0)  # Leve começo de curva (~34° para Sul-Oeste)

    def sw_arc_pt(t, radial_offset):
        ang = sw_ang0 + (sw_ang1 - sw_ang0) * t
        r = sw_r_inner + radial_offset
        return (sw_ox + math.cos(ang) * r, sw_oy + math.sin(ang) * r)

    sw_depth = bowl_steps * bowl_step_d
    sw_top_z = bowl_base_z + bowl_steps * bowl_step_h

    for s in range(sw_curve_segs):
        t0 = s / sw_curve_segs
        t1 = (s + 1) / sw_curve_segs
        # Muro inferior preto + guarda-corpo frontal
        add_quad_prism(f"SW_Curve_LowerWall_{s}", sw_arc_pt(t0, -0.5), sw_arc_pt(t1, -0.5), sw_arc_pt(t1, 0.05), sw_arc_pt(t0, 0.05), 0.0, bowl_base_z, mat_wall_bluegrey, col)
        add_sloped_railing(f"SW_Curve_FrontRail_{s}", (*sw_arc_pt(t0, -0.08), bowl_base_z), (*sw_arc_pt(t1, -0.08), bowl_base_z), mat_steel_dark, height=1.08, collection=col)
        # 16 degraus contínuos acompanhando a curva leve
        for i in range(bowl_steps):
            r0 = i * bowl_step_d
            r1 = (i + 1) * bowl_step_d + 0.04
            z_top = bowl_base_z + (i + 1) * bowl_step_h
            z_bot = z_top - (bowl_step_h + 0.55)
            add_quad_prism(f"SW_Curve_Tier_{i:02d}_{s}", sw_arc_pt(t0, r0), sw_arc_pt(t1, r0), sw_arc_pt(t1, r1), sw_arc_pt(t0, r1), z_bot, z_top, mat_concrete, col)
        # Mureta superior preta acompanhando a curva
        add_quad_prism(f"SW_Curve_Parapet_{s}", sw_arc_pt(t0, sw_depth), sw_arc_pt(t1, sw_depth), sw_arc_pt(t1, sw_depth + 0.55), sw_arc_pt(t0, sw_depth + 0.55), 0.0, sw_top_z + 2.2, mat_black, col)

    # Guarda-corpo metálico inclinado na extremidade livre do começo de curva Sudoeste
    add_sloped_railing(
        "SW_Curve_EndRail",
        (*sw_arc_pt(1.0, 0.0), bowl_base_z),
        (*sw_arc_pt(1.0, sw_depth), sw_top_z),
        mat_steel_dark,
        height=1.1,
        collection=col,
    )

    # -----------------------------------------------------------------------
    # 4B. CURVAS CONTÍNUAS DOS CANTOS NORDESTE E NOROESTE (sem paredes divisórias!)
    # -----------------------------------------------------------------------
    # Canto Nordeste (une Arquibancada Norte + Arquibancada Leste com vomatório vermelho)
    build_continuous_corner(
        name="Curva_Nordeste",
        corner_inner=(56.5, 38.0),
        dir_a=(0.0, 1.0),    # North Stand outward (+Y)
        dir_b=(1.0, 0.0),    # East Stand outward (+X)
        num_steps=bowl_steps,
        step_depth=bowl_step_d,
        step_height=bowl_step_h,
        base_z=bowl_base_z,
        parapet_height=2.2,
        mat_concrete=mat_concrete,
        mat_wall=mat_wall_bluegrey,
        mat_rail=mat_steel_dark,
        mat_parapet=mat_black,
        mat_dark=mat_black,
        mat_red=mat_red_brasil,
        mat_yellow=mat_yellow_stair,
        segments=3,
        r_inner=corner_r_ne,
        tunnel_opening=False,
        red_vomitory=True,
        collection=col,
    )

    # Canto Noroeste (une Arquibancada Oeste + Arquibancada Norte com saída ampla de emergência de ambulância!)
    build_continuous_corner(
        name="Curva_Noroeste",
        corner_inner=(-56.5, 38.0),
        dir_a=(-1.0, 0.0),   # West Stand outward (-X)
        dir_b=(0.0, 1.0),    # North Stand outward (+Y)
        num_steps=bowl_steps,
        step_depth=bowl_step_d,
        step_height=bowl_step_h,
        base_z=bowl_base_z,
        parapet_height=2.2,
        mat_concrete=mat_concrete,
        mat_wall=mat_wall_bluegrey,
        mat_rail=mat_steel_dark,
        mat_parapet=mat_black,
        mat_dark=mat_black,
        mat_red=mat_red_brasil,
        mat_yellow=mat_yellow_stair,
        segments=3,
        r_inner=corner_r_nw,
        tunnel_opening=True,
        red_vomitory=False,
        collection=col,
    )

    # -----------------------------------------------------------------------
    # 5. PAVILHÃO SOCIAL — 2 NÍVEIS (36m de largura × 15.6m de altura, proporção exata da foto!)
    # -----------------------------------------------------------------------
    pav_len = 36.0
    pav_cx = 34.0  # De x = +16.0 até x = +52.0
    pav_y_front = -36.8
    pav_y_back = -54.2
    pav_h = 15.6

    # 5A. ARQUIBANCADA INFERIOR (pequena, vermelha, 9 degraus próximos ao gramado)
    low_steps = 9
    low_d = 0.72
    low_h = 0.40
    low_base_z = 0.55
    low_top_z = low_base_z + low_steps * low_h  # ~4.15m
    low_y_end = pav_y_front - low_steps * low_d  # ~-43.28m

    # Alambrado / mureta baixa frontal junto ao gramado (preta)
    add_box("Pav_Low_FrontCurb", (pav_cx, pav_y_front + 0.15, 0.35), (pav_len, 0.3, 0.7), mat_black, collection=col)
    add_box("Pav_Low_FenceTop", (pav_cx, pav_y_front + 0.18, 2.25), (pav_len, 0.06, 0.06), mat_steel_dark, collection=col)
    for fx in np.arange(pav_cx - pav_len / 2.0 + 1.0, pav_cx + pav_len / 2.0, 3.5):
        add_box("Pav_Low_FencePost", (float(fx), pav_y_front + 0.18, 1.35), (0.06, 0.06, 1.9), mat_steel_dark, collection=col)

    # 9 degraus vermelhos inferiores
    for i in range(low_steps):
        y_pos = pav_y_front - (i + 0.5) * low_d
        z_top = low_base_z + (i + 1) * low_h
        add_box(
            f"Pav_Low_Tier_{i:02d}",
            (pav_cx, y_pos, z_top / 2.0),
            (pav_len, low_d + 0.03, z_top),
            mat_red_brasil,
            collection=col,
        )

    # Escadas amarelas na arquibancada inferior (2 centrais + 1 na borda oeste)
    for sx in (pav_cx - 9.5, pav_cx + 9.5, pav_cx - pav_len / 2.0 + 1.2):
        for i in range(low_steps):
            y_pos = pav_y_front - (i + 0.5) * low_d
            z_top = low_base_z + (i + 1) * low_h + 0.025
            add_box(f"Pav_Low_Stair_{sx}_{i:02d}", (sx, y_pos, z_top), (1.6, low_d * 0.95, 0.05), mat_yellow_stair, collection=col)

    # 5B. MEZANINO / FAIXA PRETA INTERMEDIÁRIA (separa inferior da social elevada)
    mid_z_bot = low_top_z
    mid_z_top = 6.15
    add_box("Pav_Mid_BlackFascia", (pav_cx, low_y_end - 0.55, (mid_z_bot + mid_z_top) / 2.0), (pav_len, 1.1, mid_z_top - mid_z_bot), mat_black, collection=col)
    add_box("Pav_Mid_Walkway", (pav_cx, low_y_end - 0.65, mid_z_top + 0.1), (pav_len, 1.8, 0.22), mat_concrete, collection=col)
    add_box("Pav_Mid_RailTop", (pav_cx, low_y_end + 0.15, mid_z_top + 1.15), (pav_len, 0.08, 0.08), mat_steel_dark, collection=col)
    for rx in np.arange(pav_cx - pav_len / 2.0 + 1.0, pav_cx + pav_len / 2.0, 3.2):
        add_box("Pav_Mid_RailPost", (float(rx), low_y_end + 0.15, mid_z_top + 0.65), (0.07, 0.07, 1.0), mat_steel_dark, collection=col)

    # 5C. ARQUIBANCADA SOCIAL SUPERIOR ELEVADA (11 degraus vermelhos + cadeiras)
    up_steps = 11
    up_d = 0.88
    up_h = 0.56
    up_y_start = low_y_end - 1.15  # ~-44.43m
    up_base_z = mid_z_top + 0.2    # 6.35m
    up_top_z = up_base_z + up_steps * up_h  # ~12.51m

    mat_seat_red = make_material("Mat_Social_SeatRed", (0.52, 0.05, 0.06), roughness=0.55)

    for i in range(up_steps):
        y_pos = up_y_start - (i + 0.5) * up_d
        z_top = up_base_z + (i + 1) * up_h
        # Degrau de concreto + cobertura vermelha (com recorte aberto nos 3 primeiros degraus para o vomatório central)
        if i >= 3:
            add_box(
                f"Pav_Up_Tier_{i:02d}",
                (pav_cx, y_pos, z_top - 0.35),
                (pav_len, up_d + 0.04, 0.70),
                mat_red_brasil,
                collection=col,
            )
            add_box(f"Pav_Up_SeatRow_{i:02d}", (pav_cx, y_pos - 0.15, z_top + 0.22), (pav_len - 1.6, 0.28, 0.36), mat_seat_red, collection=col)
        else:
            # Degraus e assentos à esquerda e direita do vomatório central aberto
            side_w = (pav_len - 6.0) / 2.0
            seat_w = side_w - 1.2
            add_box(f"Pav_Up_TierL_{i:02d}", (pav_cx - 3.0 - side_w / 2.0, y_pos, z_top - 0.35), (side_w, up_d + 0.04, 0.70), mat_red_brasil, collection=col)
            add_box(f"Pav_Up_TierR_{i:02d}", (pav_cx + 3.0 + side_w / 2.0, y_pos, z_top - 0.35), (side_w, up_d + 0.04, 0.70), mat_red_brasil, collection=col)
            add_box(f"Pav_Up_SeatRowL_{i:02d}", (pav_cx - 3.0 - side_w / 2.0, y_pos - 0.15, z_top + 0.22), (seat_w, 0.28, 0.36), mat_seat_red, collection=col)
            add_box(f"Pav_Up_SeatRowR_{i:02d}", (pav_cx + 3.0 + side_w / 2.0, y_pos - 0.15, z_top + 0.22), (seat_w, 0.28, 0.36), mat_seat_red, collection=col)

    # Vomatório central aberto (sem teto) da Social Superior
    add_box("Pav_Up_VomFloor", (pav_cx, up_y_start - 1.3, up_base_z - 0.15), (6.0, 2.5, 0.3), mat_black, collection=col)
    add_box("Pav_Up_VomBackDark", (pav_cx, up_y_start - 2.55, up_base_z + 0.95), (6.0, 0.25, 2.0), mat_black, collection=col)
    add_box("Pav_Up_VomL", (pav_cx - 3.12, up_y_start - 1.3, up_base_z + 0.75), (0.24, 2.6, 1.5), mat_concrete, collection=col)
    add_box("Pav_Up_VomR", (pav_cx + 3.12, up_y_start - 1.3, up_base_z + 0.75), (0.24, 2.6, 1.5), mat_concrete, collection=col)

    # 2 escadas amarelas na arquibancada social superior (alinhadas com a inferior)
    for sx in (pav_cx - 9.5, pav_cx + 9.5):
        for i in range(up_steps):
            y_pos = up_y_start - (i + 0.5) * up_d
            z_top = up_base_z + (i + 1) * up_h + 0.03
            add_box(f"Pav_Up_Stair_{sx}_{i:02d}", (sx, y_pos, z_top), (1.7, up_d * 0.96, 0.06), mat_yellow_stair, collection=col)

    # Guarda-corpos metálicos inclinados nas extremidades laterais do Pavilhão Social (sem paredes altas!)
    for side in (-1.0, 1.0):
        sx = pav_cx + side * (pav_len / 2.0 - 0.08)
        # Guarda-corpo da arquibancada inferior
        add_sloped_railing(
            f"Pav_Low_EndRail_{side}",
            (sx, pav_y_front, low_base_z),
            (sx, low_y_end, low_top_z),
            mat_steel_dark,
            height=1.05,
            collection=col,
        )
        # Guarda-corpo da arquibancada social superior elevada
        add_sloped_railing(
            f"Pav_Up_EndRail_{side}",
            (sx, up_y_start, up_base_z),
            (sx, pav_y_back + 0.35, up_top_z),
            mat_steel_dark,
            height=1.1,
            collection=col,
        )

    # 5D. FACHADA EXTERNA SUL (vermelha 3 andares com pilares de concreto e janelas — 5 vãos)
    num_bays = 5
    add_box("Pavilhao_BackFacade", (pav_cx, pav_y_back, pav_h / 2.0), (pav_len, 0.65, pav_h), mat_red_brasil, collection=col)
    for i in range(num_bays + 1):
        px = pav_cx - pav_len / 2.0 + i * (pav_len / num_bays)
        add_box(f"Pavilhao_Buttress_{i}", (px, pav_y_back - 0.55, pav_h / 2.0), (0.95, 1.35, pav_h + 0.5), mat_concrete, collection=col)
        # Viga da cobertura em balanço sobre a arquibancada social elevada
        add_box(f"Pavilhao_RoofBeam_{i}", (px, (up_y_start + pav_y_back) / 2.0 + 1.2, pav_h + 0.05), (0.60, abs(pav_y_back - up_y_start) + 3.4, 0.55), mat_concrete, collection=col)

    add_box("Pavilhao_ConcreteBand", (pav_cx, pav_y_back - 0.35, 12.2), (pav_len, 0.2, 1.35), mat_concrete, collection=col)
    for floor_z in (4.5, 8.2):
        for bay in range(num_bays):
            bx = pav_cx - pav_len / 2.0 + (bay + 0.5) * (pav_len / num_bays)
            add_box(f"Pavilhao_Win_{floor_z}_{bay}", (bx, pav_y_back - 0.38, floor_z), (5.8, 0.18, 1.65), mat_glass_dark, collection=col)
            add_box(f"Pavilhao_Sill_{floor_z}_{bay}", (bx, pav_y_back - 0.42, floor_z - 0.9), (6.0, 0.25, 0.16), mat_white, collection=col)

    # Cobertura metálica sobre a Arquibancada Social Superior
    roof_depth = abs(pav_y_back - up_y_start) + 3.8
    roof_cy = (up_y_start + pav_y_back) / 2.0 + 1.2
    add_box(
        "Pavilhao_MetalRoof",
        (pav_cx, roof_cy, pav_h + 0.55),
        (pav_len + 1.4, roof_depth, 0.32),
        mat_metal_roof,
        rot_x=math.radians(3.0),
        collection=col,
    )

    # Fileira de 12 refletores brancos na borda frontal da cobertura
    roof_front_y = roof_cy + roof_depth / 2.0 - 0.4
    for i in range(12):
        lx = (pav_cx - pav_len / 2.0 + 2.2) + i * ((pav_len - 4.4) / 11.0)
        add_box(f"Pavilhao_RoofLightHousing_{i}", (lx, roof_front_y, pav_h + 1.35), (1.15, 0.4, 0.95), mat_white, rot_x=math.radians(-18), collection=col)
        add_box(f"Pavilhao_RoofLightGlow_{i}", (lx, roof_front_y + 0.22, pav_h + 1.32), (0.95, 0.08, 0.72), mat_lamp, rot_x=math.radians(-18), collection=col)

    # 5E. RAMPA DE ACESSO EXTERNA AO PAVILHÃO SOCIAL (acompanha o comprimento de 36m do Pavilhão!)
    ramp_x0 = 49.5
    ramp_x1 = 17.5
    ramp_z0 = 0.08
    ramp_z1 = 4.45
    ramp_y_in = pav_y_back - 1.15   # -55.35 (junto aos pilares da fachada)
    ramp_y_out = pav_y_back - 3.65  # -57.85 (2.5m de largura caminhável)
    ramp_cy = (ramp_y_in + ramp_y_out) * 0.5
    ramp_w = abs(ramp_y_in - ramp_y_out)
    ramp_dx = ramp_x0 - ramp_x1
    ramp_dz = ramp_z1 - ramp_z0
    ramp_len = math.hypot(ramp_dx, ramp_dz)
    ramp_pitch = math.atan2(ramp_dz, ramp_dx)

    add_box(
        "Pavilhao_Ramp_Deck",
        ((ramp_x0 + ramp_x1) * 0.5, ramp_cy, (ramp_z0 + ramp_z1) * 0.5 - 0.18),
        (ramp_len, ramp_w, 0.36),
        mat_concrete,
        rot_y=ramp_pitch,
        collection=col,
    )
    add_box("Pavilhao_Ramp_TopLanding", (15.5, ramp_cy, ramp_z1 - 0.18), (4.4, ramp_w + 0.2, 0.36), mat_concrete, collection=col)
    add_box("Pavilhao_Ramp_TopPillar", (13.6, ramp_cy, (ramp_z1 - 0.18) * 0.5), (0.6, ramp_w, ramp_z1 - 0.18), mat_concrete, collection=col)

    for rx in (42.0, 35.0, 28.0, 21.0, 17.5):
        t = (ramp_x0 - rx) / ramp_dx
        rz = ramp_z0 + t * ramp_dz - 0.25
        if rz > 0.3:
            add_box(f"Pavilhao_Ramp_Pillar_{rx}", (rx, ramp_y_out + 0.35, rz * 0.5), (0.45, 0.45, rz), mat_concrete, collection=col)
            add_box(f"Pavilhao_Ramp_Beam_{rx}", (rx, ramp_cy, rz - 0.15), (0.45, ramp_w, 0.35), mat_concrete, collection=col)

    add_sloped_railing("Pavilhao_Ramp_RailOut", (ramp_x0, ramp_y_out + 0.08, ramp_z0), (ramp_x1, ramp_y_out + 0.08, ramp_z1), mat_steel_dark, height=1.1, post_spacing=2.0, collection=col)
    add_sloped_railing("Pavilhao_Ramp_RailIn", (ramp_x0, ramp_y_in - 0.08, ramp_z0), (ramp_x1, ramp_y_in - 0.08, ramp_z1), mat_steel_dark, height=1.1, post_spacing=2.0, collection=col)
    add_sloped_railing("Pavilhao_Ramp_TopRail", (ramp_x1, ramp_y_out + 0.08, ramp_z1), (13.3, ramp_y_out + 0.08, ramp_z1), mat_steel_dark, height=1.1, post_spacing=1.8, collection=col)

    # -----------------------------------------------------------------------
    # 6. ALA SUL-OESTE — PROPORÇÃO EXATA DA FOTO (~42m imediatamente ao lado do Pavilhão de 36m!)
    # -----------------------------------------------------------------------
    sw_len = 42.0
    sw_cx = -6.0  # De x = +15.0 (encostado no Pavilhão Social) até x = -27.0; restante até -52 fica livre!
    sw_steps = 7
    sw_d = 0.72
    sw_h = 0.40
    # Muro frontal vermelho junto ao gramado (conforme foto!)
    add_box("SW_FrontRedWall", (sw_cx, -36.75, 1.15), (sw_len, 0.35, 2.3), mat_red_brasil, collection=col)
    for i in range(sw_steps):
        y_pos = -37.2 - (i + 0.5) * sw_d
        z_top = 0.65 + (i + 1) * sw_h
        add_box(f"SW_Low_Tier_{i:02d}", (sw_cx, y_pos, z_top / 2.0), (sw_len, sw_d + 0.03, z_top), mat_red_brasil, collection=col)
    # 2 escadas amarelas dividindo a ala Sul-Oeste (como na foto!)
    for sx in (sw_cx - 8.5, sw_cx + 8.5):
        for i in range(sw_steps):
            y_pos = -37.2 - (i + 0.5) * sw_d
            z_top = 0.65 + (i + 1) * sw_h + 0.025
            add_box(f"SW_Low_Stair_{sx}_{i:02d}", (sx, y_pos, z_top), (1.8, sw_d * 0.95, 0.05), mat_yellow_stair, collection=col)
    add_sloped_railing(
        "SW_Low_EndRail",
        (sw_cx - sw_len / 2.0 + 0.06, -37.2, 0.65),
        (sw_cx - sw_len / 2.0 + 0.06, -37.2 - sw_steps * sw_d, 0.65 + sw_steps * sw_h),
        mat_steel_dark,
        height=1.05,
        collection=col,
    )

    # Cabines de Imprensa acima da arquibancada (faixa preta inferior + janelas segmentadas brancas/escuras + faixa preta superior)
    # Pequena cabine de topo vermelho no encontro com o Pavilhão Social (visível na foto!)
    add_box("SW_VIP_RedHeader", (11.5, -43.8, 7.6), (7.2, 4.4, 1.15), mat_red_brasil, collection=col)
    add_box("SW_VIP_Body", (11.5, -43.8, 5.7), (7.2, 4.2, 2.7), mat_white, collection=col)
    add_box("SW_VIP_Glass", (11.5, -41.65, 5.85), (6.4, 0.16, 1.55), mat_glass_dark, collection=col)

    # Bloco principal das cabines de imprensa (x = +7.8 até -27.0 -> 34.8m)
    cab_len = 34.8
    cab_cx = -9.6
    add_box("SW_Cabins_BlackBase", (cab_cx, -44.2, 4.65), (cab_len, 4.8, 2.2), mat_black, collection=col)
    add_box("SW_Cabins_WinWall", (cab_cx, -44.2, 6.45), (cab_len, 4.6, 1.5), mat_white, collection=col)
    add_box("SW_Cabins_Windows", (cab_cx, -41.85, 6.45), (cab_len - 1.2, 0.16, 1.15), mat_glass_dark, collection=col)
    # Montantes verticais brancos dividindo as cabines de imprensa (como na foto!)
    for mx in np.arange(cab_cx - cab_len / 2.0 + 2.4, cab_cx + cab_len / 2.0 - 1.0, 2.9):
        add_box("SW_Cabin_Mullion", (float(mx), -41.78, 6.45), (0.28, 0.22, 1.35), mat_white, collection=col)
    # Faixa preta superior sobre as janelas das cabines (bem característica na foto!)
    add_box("SW_Cabins_BlackTop", (cab_cx, -44.2, 7.85), (cab_len + 0.4, 4.9, 1.35), mat_black, collection=col)
    add_box("SouthWest_OuterWall", (sw_cx, -46.8, 4.0), (sw_len, 0.55, 8.0), mat_pink_wall, collection=col)
    add_box("SouthWest_EmptyHalfLowWall", (-39.5, -46.8, 1.5), (25.0, 0.45, 3.0), mat_pink_wall, collection=col)

    # Cobertura branca longa unificada dos bancos de reservas junto ao muro vermelho (como na foto!)
    add_box("Dugout_Unified_Back", (1.0, -36.55, 1.15), (18.5, 0.2, 2.2), mat_black, collection=col)
    add_box("Dugout_Unified_Roof", (1.0, -35.85, 2.3), (19.0, 1.65, 0.18), mat_white, collection=col)
    add_box("Dugout_Unified_Bench", (1.0, -36.05, 0.55), (17.8, 0.55, 0.16), mat_red_brasil, collection=col)

    # -----------------------------------------------------------------------
    # 7. TORRES DE REFLETORES (2 mastros tubulares Norte + 1 treliça ao lado da Ala Sul-Oeste)
    # -----------------------------------------------------------------------
    build_floodlight_mast("Floodlight_NorthWest", -12.0, 56.5, 29.0, 0.0, mat_pole_red, mat_steel_dark, mat_lamp, lattice=False, collection=col)
    build_floodlight_mast("Floodlight_NorthEast", 26.0, 56.5, 29.0, 0.0, mat_pole_red, mat_steel_dark, mat_lamp, lattice=False, collection=col)
    # Torre treliçada posicionada imediatamente ao lado da Ala Sul-Oeste (x = -30.5) com lâmpadas voltadas para o gramado (+Y / centro)
    build_floodlight_mast("Floodlight_SouthWest", -30.5, -41.5, 30.0, math.radians(162), mat_steel_dark, mat_steel_dark, mat_lamp, lattice=True, collection=col)

    # -----------------------------------------------------------------------
    # 8. ENTORNO URBANO DE PELOTAS (Solo, Avenida Norte, Prédio Moderno Oeste, Casas & Árvores)
    # -----------------------------------------------------------------------
    # Wide outer ground plane slightly below pitch (-0.15m)
    add_box("Outer_Ground", (0.0, 0.0, -0.35), (420.0, 360.0, 0.4), mat_ground_outer, collection=col)
    # Avenue behind North Stand & Street in front of South Entrance
    add_box("Avenue_North", (0.0, 74.0, -0.10), (360.0, 14.0, 0.12), mat_asphalt, collection=col)
    add_box("Street_South", (0.0, -64.0, -0.10), (360.0, 12.0, 0.12), mat_asphalt, collection=col)

    # Dois prédios gêmeos modernos lado a lado atrás da Arquibancada Oeste (conforme foto!)
    mat_apt_dark = make_material("Mat_Apt_Charcoal", (0.14, 0.17, 0.21), roughness=0.58)
    # Embasamento/garagem compartilhado conectando os dois prédios na base
    add_box("West_Apt_SharedPodium", (-87.0, -14.5, 2.2), (18.0, 44.0, 4.4), mat_concrete, collection=col)

    for b_idx, by in enumerate((-26.5, -2.5)):
        # Corpo principal branco (laterais e fundo) + fachada frontal grafite voltada para o estádio
        add_box(f"West_Apt_{b_idx}_Core", (-87.0, by, 14.5), (16.0, 17.5, 21.0), mat_white, collection=col)
        add_box(f"West_Apt_{b_idx}_FrontDark", (-78.95, by, 14.5), (0.35, 15.8, 19.6), mat_apt_dark, collection=col)
        # Cobertura/ático grafite no topo (bem característico na foto!)
        add_box(f"West_Apt_{b_idx}_Penthouse", (-88.5, by, 26.8), (11.0, 14.5, 3.8), mat_apt_dark, collection=col)
        # 5 pavimentos de sacadas brancas com guarda-corpo de vidro voltados para o campo
        for fz in np.arange(6.4, 23.0, 3.3):
            add_box(f"West_Apt_{b_idx}_Glass_{fz:.1f}", (-78.75, by, float(fz)), (0.2, 15.2, 1.9), mat_glass_dark, collection=col)
            add_box(f"West_Apt_{b_idx}_Balcony_{fz:.1f}", (-78.2, by, float(fz) - 1.05), (1.35, 16.2, 0.28), mat_white, collection=col)
            add_box(f"West_Apt_{b_idx}_Rail_{fz:.1f}", (-77.58, by, float(fz) - 0.5), (0.08, 16.0, 0.82), mat_glass_dark, collection=col)

    # Low-poly surrounding Pelotas neighborhood houses & trees for horizon depth
    rng = np.random.default_rng(123)
    house_spots = [
        # East neighborhood
        (88, 22, 12, 10, 6), (92, -8, 14, 11, 7), (86, -32, 11, 9, 5.5),
        # South neighborhood
        (45, -78, 14, 10, 6), (15, -80, 16, 11, 6.5), (-18, -79, 13, 10, 5.5), (-48, -78, 15, 11, 7),
        # North across avenue
        (-55, 92, 14, 10, 6), (-22, 94, 12, 9, 5.5), (12, 92, 15, 10, 6.5), (48, 94, 13, 10, 6),
    ]
    for idx, (hx, hy, hw, hd, hh) in enumerate(house_spots):
        h_mat = mat_building_cream if idx % 3 != 0 else mat_white
        add_box(f"House_{idx}", (hx, hy, hh / 2.0), (hw, hd, hh), h_mat, collection=col)
        add_box(f"HouseRoof_{idx}", (hx, hy, hh + 0.35), (hw + 0.6, hd + 0.6, 0.7), mat_roof_terracotta, collection=col)

    tree_spots = [
        (-62, 62), (-42, 62), (-18, 62), (16, 63), (44, 62), (68, 56),
        (80, 38), (82, 8), (82, -20), (-76, 36), (-78, 12),
    ]
    for idx, (tx, ty) in enumerate(tree_spots):
        th = float(rng.uniform(5.5, 9.0))
        tr = float(rng.uniform(2.6, 4.2))
        add_cylinder(f"Tree_Trunk_{idx}", (tx, ty, th * 0.35), 0.35, th * 0.7, mat_trunk, 6, collection=col)
        mesh = bpy.data.meshes.new(f"Tree_Canopy_{idx}")
        obj = bpy.data.objects.new(f"Tree_Canopy_{idx}", mesh)
        col.objects.link(obj)
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=tr)
        bm.to_mesh(mesh)
        bm.free()
        obj.location = Vector((tx, ty, th * 0.78))
        obj.data.materials.append(mat_foliage)

    # Save .blend project and export clean .glb
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_BLEND)
    print(f"[Save] Saved Blender file: {OUTPUT_BLEND}")

    bpy.ops.export_scene.gltf(
        filepath=OUTPUT_GLB,
        export_format="GLB",
        export_apply=True,
        export_normals=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )
    size_mb = os.path.getsize(OUTPUT_GLB) / (1024 * 1024)
    print(f"[Export] Exported Blender-modeled stadium GLB: {OUTPUT_GLB} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
