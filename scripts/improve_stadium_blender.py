import math
import os
import bpy
import bmesh
import numpy as np

ROOT_DIR = r"C:\Users\User\Desktop\bentofreitas"
INPUT_GLB = os.path.join(ROOT_DIR, "Meshy_AI_Red_Horizon_Stadium_20260407_texture.glb")
OUTPUT_GLB = os.path.join(ROOT_DIR, "Meshy_AI_Red_Horizon_Stadium_improved.glb")
OUTPUT_BLEND = os.path.join(ROOT_DIR, "Meshy_AI_Red_Horizon_Stadium_improved.blend")


def enhance_albedo_image(img, sharpen_amount=0.55, contrast=1.06, saturation=1.08):
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    arr = px.reshape((h, w, 4))
    rgb = arr[:, :, :3]

    # 3x3 Gaussian blur via shifted slices (fast vectorized numpy)
    p = np.pad(rgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blur = (
        p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:]
        + 2.0 * p[1:-1, :-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) / 16.0

    # Unsharp mask for crisper lines and architectural details
    rgb = rgb + (rgb - blur) * sharpen_amount

    # Subtle contrast around mid-tone
    rgb = (rgb - 0.5) * contrast + 0.5

    # Subtle saturation boost (Rec.709 luminance)
    luma = (0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2])[:, :, None]
    rgb = luma + (rgb - luma) * saturation

    arr[:, :, :3] = np.clip(rgb, 0.0, 1.0)
    img.pixels.foreach_set(arr.ravel())
    img.pack()
    print(f"[Texture] Enhanced albedo '{img.name}' ({w}x{h})")


def enhance_orm_image(img):
    """Reduce plastic AI glossiness by gently raising minimum roughness (green channel)."""
    w, h = img.size
    px = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    arr = px.reshape((h, w, 4))

    # glTF MetallicRoughness: G = Roughness, B = Metallic
    rough = arr[:, :, 1]
    arr[:, :, 1] = np.clip(rough * 1.10 + 0.10, 0.28, 0.98)

    img.pixels.foreach_set(arr.ravel())
    img.pack()
    print(f"[Texture] Refined roughness map '{img.name}' ({w}x{h})")


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=INPUT_GLB)

    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    if not mesh_objs:
        raise RuntimeError("No mesh objects found in GLB!")

    for obj in mesh_objs:
        me = obj.data
        bm = bmesh.new()
        bm.from_mesh(me)

        before_verts = len(bm.verts)
        before_non_man = sum(1 for e in bm.edges if not e.is_manifold)

        # 1. Weld duplicate split vertices while preserving UV loop coordinates
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0002)

        # 2. Clean degenerate geometry (zero-length edges / zero-area faces)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=0.00005)

        # 3. Level the grass pitch interior to eliminate wavy walking bumps
        pitch_verts = [
            v for v in bm.verts
            if -0.184 < v.co.z < -0.174 and abs(v.co.x) < 0.42 and abs(v.co.y) < 0.28
        ]
        if pitch_verts:
            zs = sorted(v.co.z for v in pitch_verts)
            median_z = zs[len(zs) // 2]
            for v in pitch_verts:
                v.co.z = median_z
            print(f"[Mesh] Flattened {len(pitch_verts)} pitch vertices to Z={median_z:.5f}")

        # 4. Recalculate consistent outward normals
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)

        # 5. Smooth shading on faces + sharp edges on architectural angles (> 36 deg)
        angle_threshold = math.radians(36.0)
        for f in bm.faces:
            f.smooth = True
        sharp_count = 0
        for e in bm.edges:
            if len(e.link_faces) == 2:
                angle = e.calc_face_angle(0.0)
                if angle > angle_threshold:
                    e.smooth = False
                    sharp_count += 1
                else:
                    e.smooth = True
            else:
                e.smooth = False

        after_verts = len(bm.verts)
        after_non_man = sum(1 for e in bm.edges if not e.is_manifold)

        bm.to_mesh(me)
        bm.free()
        me.update()

        print(
            f"[Mesh] '{obj.name}': verts {before_verts} -> {after_verts}, "
            f"non-manifold edges {before_non_man} -> {after_non_man}, "
            f"sharp edges marked: {sharp_count}"
        )

        # 6. Apply Weighted Normal modifier for clean architectural shading
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        wn = obj.modifiers.new(name="WeightedNormal", type="WEIGHTED_NORMAL")
        wn.mode = "FACE_AREA_WITH_ANGLE"
        wn.weight = 50
        wn.keep_sharp = True
        bpy.ops.object.modifier_apply(modifier=wn.name)

    # 7. Enhance PBR textures and normal strength
    for mat in bpy.data.materials:
        if not mat.node_tree:
            continue
        for node in mat.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image:
                img = node.image
                if img.colorspace_settings.name == "sRGB":
                    enhance_albedo_image(img)
                elif "normal" not in img.name.lower():
                    enhance_orm_image(img)
            elif node.type == "NORMAL_MAP":
                node.inputs["Strength"].default_value = 1.35
                print(f"[Material] Set Normal Map strength to 1.35 on '{mat.name}'")

    # 8. Save editable .blend and export improved .glb
    bpy.ops.wm.save_as_mainfile(filepath=OUTPUT_BLEND)
    print(f"[Save] Saved Blender project: {OUTPUT_BLEND}")

    bpy.ops.export_scene.gltf(
        filepath=OUTPUT_GLB,
        export_format="GLB",
        export_apply=True,
        export_normals=True,
        export_tangents=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )
    size_mb = os.path.getsize(OUTPUT_GLB) / (1024 * 1024)
    print(f"[Export] Exported improved GLB: {OUTPUT_GLB} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
