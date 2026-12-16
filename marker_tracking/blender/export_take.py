"""Run inside Blender: render frames and depth, write camera.json and ground_truth.csv.

    blender -b <knee_bend scene .blend> --python marker_tracking/blender/export_take.py -- --spec <spec.json> --out <take>
        [--frames 0:46] [--samples 16]

Input
    the .blend from viz/blender/blender_import_knee.py (objects 'Skin' and 'Bones', frame n = SKEL pose n)
    spec.json from scripts_kneetrack/prepare_skel_take.py: camera (OpenCV intrinsics, T_world_cam in SKEL world),
        tattoos (id, image, 4x4 pose in SKEL world per frame), tracker name, marker size, fps

Output: a take folder in the format marker_tracking/io.py reads
    camera.json, world.json (T_world_cam, world = SKEL world), markers.json,
    color/000000.png (8-bit, EEVEE), depth/000000.png (16-bit, depth_m = value * depth_scale_m, 0 = no depth),
    ground_truth.csv (true tattoo centre per frame: camera frame xyz and pixel), take_scene.blend (for viewing)

Depth: a second render pass with every material replaced by an emission of the camera's view Z depth
(Cycles, 1 sample, tiny pixel filter: one exact depth per pixel centre), saved as float EXR, then
converted here to 16-bit PNG. Depth is perfect: no sensor noise is added at this stage.
Blender coordinates: z up, Blender (x, y, z) = SKEL (x, -z, y). Blender cameras look along -z with +y up;
an OpenCV camera looks along +z with +y down: T_blender_cam = T_cv @ diag(1, -1, -1, 1).
"""

import argparse
import csv
import json
import os
import struct
import sys
import zlib

import bpy
import numpy as np
from bpy_extras import anim_utils

SKEL_TO_BLENDER = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]])
CV_TO_BLENDER_CAM = np.diag([1.0, -1.0, -1.0, 1.0])
SENSOR_MM = 36.0


def read_arguments():
    p = argparse.ArgumentParser()
    p.add_argument('--spec', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--frames', default=None, help='a:b, default all')
    p.add_argument('--samples', type=int, default=16, help='EEVEE samples for the colour pass')
    return p.parse_args(sys.argv[sys.argv.index('--') + 1 :])


# ---------------------------------------------------------------- scene


def to_blender(T_world):
    return SKEL_TO_BLENDER @ np.asarray(T_world, dtype=float)


def matrix(M):
    from mathutils import Matrix

    return Matrix([list(r) for r in M])


def prepare_scene(scene):
    """Opaque skin, no bones in the render, frame n = pose n."""
    if 'Bones' in bpy.data.objects:
        bpy.data.objects['Bones'].hide_render = True
    for mat in bpy.data.objects['Skin'].data.materials:
        bsdf = mat.node_tree.nodes.get('Principled BSDF')
        if bsdf:
            bsdf.inputs['Alpha'].default_value = 1.0
            bsdf.inputs['Roughness'].default_value = 0.55
        mat.surface_render_method = 'DITHERED'


def add_camera(scene, spec):
    cam = bpy.data.objects.new('TakeCam', bpy.data.cameras.new('TakeCam'))
    scene.collection.objects.link(cam)
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.sensor_width = SENSOR_MM
    cam.data.lens = spec['fx'] * SENSOR_MM / spec['width']
    cam.data.clip_start, cam.data.clip_end = 0.05, 10.0
    cam.matrix_world = matrix(to_blender(spec['T_world_cam']) @ CV_TO_BLENDER_CAM)
    scene.camera = cam
    light = bpy.data.objects.new('CamLight', bpy.data.lights.new('CamLight', 'AREA'))
    light.data.energy, light.data.size = 15, 0.6
    light.matrix_world = cam.matrix_world
    scene.collection.objects.link(light)
    scene.render.resolution_x, scene.render.resolution_y = spec['width'], spec['height']
    scene.render.resolution_percentage = 100
    return cam


def tattoo_material(name, image_path):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes['Principled BSDF']
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = bpy.data.images.load(image_path)
    tex.interpolation = 'Closest'
    nt.links.new(tex.outputs['Color'], bsdf.inputs['Base Color'])
    bsdf.inputs['Roughness'].default_value = 0.8
    return mat


def add_tattoos(scene, spec, frames):
    """One textured square per tattoo, keyed to its pose in every frame (constant interpolation)."""
    h = spec['tile_m'] / 2
    objs = []
    for t in spec['tattoos']:
        mesh = bpy.data.meshes.new(f'tattoo_{t["id"]}')
        mesh.from_pydata([(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0)], [], [(0, 1, 2, 3)])
        uv = mesh.uv_layers.new()
        for loop, co in zip(uv.data, [(0, 0), (1, 0), (1, 1), (0, 1)], strict=True):
            loop.uv = co
        mesh.materials.append(tattoo_material(f'tattoo_{t["id"]}', t['image']))
        obj = bpy.data.objects.new(f'tattoo_{t["id"]}', mesh)
        obj.rotation_mode = 'QUATERNION'
        scene.collection.objects.link(obj)
        for f in frames:
            obj.matrix_world = matrix(to_blender(np.reshape(t['poses_world'][f], (4, 4))))
            obj.keyframe_insert('location', frame=f)
            obj.keyframe_insert('rotation_quaternion', frame=f)
        anim = obj.animation_data
        for fc in anim_utils.action_get_channelbag_for_slot(anim.action, anim.action_slot).fcurves:
            for k in fc.keyframe_points:
                k.interpolation = 'CONSTANT'
        objs.append(obj)
    return objs


def depth_material():
    mat = bpy.data.materials.new('ViewZDepth')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    cd = nt.nodes.new('ShaderNodeCameraData')
    em = nt.nodes.new('ShaderNodeEmission')
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(cd.outputs['View Z Depth'], em.inputs['Color'])
    nt.links.new(em.outputs['Emission'], out.inputs['Surface'])
    return mat


# ---------------------------------------------------------------- output


def write_png16(path, depth_u16):
    """16-bit greyscale PNG writer (no PIL/OpenCV inside Blender)."""
    h, w = depth_u16.shape
    raw = b''.join(b'\x00' + depth_u16[r].astype('>u2').tobytes() for r in range(h))

    def chunk(kind, data):
        c = kind + data
        return struct.pack('>I', len(data)) + c + struct.pack('>I', zlib.crc32(c) & 0xFFFFFFFF)

    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 16, 0, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b'')
    with open(path, 'wb') as f:
        f.write(png)


def exr_to_depth_png(exr_path, png_path, width, height, scale):
    img = bpy.data.images.load(exr_path)
    img.colorspace_settings.name = 'Non-Color'
    px = np.empty(width * height * 4, dtype=np.float32)
    img.pixels.foreach_get(px)
    bpy.data.images.remove(img)
    z = px.reshape(height, width, 4)[::-1, :, 0]  # Blender rows are bottom-up
    write_png16(png_path, np.clip(np.round(z / scale), 0, 65535).astype(np.uint16))
    os.remove(exr_path)
    return z


def render(scene, path):
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def write_json(path, obj):
    with open(path, 'w') as fh:
        json.dump(obj, fh, indent=2)


def main():
    a = read_arguments()
    with open(a.spec) as fh:
        spec = json.load(fh)
    out = os.path.abspath(a.out)
    for d in ('color', 'depth'):
        os.makedirs(os.path.join(out, d), exist_ok=True)
    scene = bpy.context.scene
    n = spec['n_frames']
    lo, hi = (int(x) for x in a.frames.split(':')) if a.frames else (0, n)
    frames = list(range(lo, hi))

    prepare_scene(scene)
    add_camera(scene, spec)
    add_tattoos(scene, spec, list(range(n)))
    scene.frame_start, scene.frame_end = 0, n - 1
    scene.render.fps = int(round(spec['fps']))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(out, 'take_scene.blend'), copy=True)

    # colour pass (keeps the scene's own view transform and lights)
    scene.render.engine = 'BLENDER_EEVEE'
    scene.eevee.taa_render_samples = a.samples
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '8'
    for f in frames:
        scene.frame_set(f)
        render(scene, os.path.join(out, 'color', f'{f:06d}.png'))

    # depth pass
    scene.view_layers[0].material_override = depth_material()
    world = scene.world.node_tree.nodes.get('Background') if scene.world else None
    if world:
        world.inputs['Strength'].default_value = 0.0  # background = no depth
    scene.render.engine = 'CYCLES'
    scene.cycles.samples, scene.cycles.use_denoising, scene.cycles.device = 1, False, 'CPU'
    scene.render.filter_size = 0.01
    scene.view_settings.view_transform = 'Raw'
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_depth = '32'
    for f in frames:
        scene.frame_set(f)
        exr = os.path.join(out, 'depth', f'{f:06d}.exr')
        render(scene, exr)
        exr_to_depth_png(
            exr, os.path.join(out, 'depth', f'{f:06d}.png'), spec['width'], spec['height'], spec['depth_scale_m']
        )

    # description files
    camera = {
        'format_version': 1,
        'width': spec['width'],
        'height': spec['height'],
        'fps': spec['fps'],
        'fx': spec['fx'],
        'fy': spec['fy'],
        'cx': spec['cx'],
        'cy': spec['cy'],
        'depth_scale_m': spec['depth_scale_m'],
        'dist_coeffs': [0, 0, 0, 0, 0],
        'source': 'blender',
    }
    write_json(os.path.join(out, 'camera.json'), camera)
    write_json(
        os.path.join(out, 'world.json'), {'T_world_cam': spec['T_world_cam'], 'source': 'blender: ' + spec['world']}
    )
    write_json(
        os.path.join(out, 'markers.json'),
        {'tracker': spec['tracker'], 'ids': [t['id'] for t in spec['tattoos']], 'size_m': spec['size_m']},
    )
    T_C_W = np.linalg.inv(np.asarray(spec['T_world_cam']))
    with open(os.path.join(out, 'ground_truth.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['frame', 'time_s', 'marker_id', 'x_cam_m', 'y_cam_m', 'z_cam_m', 'u_px', 'v_px', 'view_cos'])
        for f in frames:
            for t in spec['tattoos']:
                P = np.reshape(t['poses_world'][f], (4, 4))
                c = T_C_W[:3, :3] @ P[:3, 3] + T_C_W[:3, 3]
                nrm = T_C_W[:3, :3] @ P[:3, 2]
                u, v = spec['fx'] * c[0] / c[2] + spec['cx'], spec['fy'] * c[1] / c[2] + spec['cy']
                w.writerow(
                    [
                        f,
                        f'{f / spec["fps"]:.6f}',
                        t['id'],
                        *(f'{x:.6f}' for x in c),
                        f'{u:.3f}',
                        f'{v:.3f}',
                        f'{-nrm @ (c / np.linalg.norm(c)):.4f}',
                    ]
                )
    print(f'take written to {out}: {len(frames)} frames')


main()
