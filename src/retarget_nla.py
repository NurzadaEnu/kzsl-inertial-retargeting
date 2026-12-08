"""
Retargets Rokoko HumanIK FBX clips to the Character Creator avatar Armature.001
(world-delta transfer, REST-pose alignment, contact correction, penetration resolution),
lays the clips out on NLA tracks with blended transitions, adds gloss-based mouth
articulation and blinking, and optionally renders a video.

Run:
  blender -b rokoko.blend --python retarget_nla.py -- \
      --fbx /path/a_hik.fbx /path/b_hik.fbx \
      --out rokoko_retarget2.blend \
      --video armature001_nla.mp4

Arguments after "--":
  --fbx     FBX clips in playback order
  --out     output .blend (default rokoko_retarget2.blend)
  --video   if given, render an mp4 (720p, 32 samples, only --target visible)
  --target  target armature (default Armature.001)
  --trans   transition length in frames (default 45)
  --fpl     frames per letter for mouth articulation (default 5)
  --no-lipsync  do not animate the mouth and blinking
  --stages  transfer stages: WD, WD+A, WD+A+C or WD+A+C+N (default WD+A+C+N)

The mouth follows the letters of the gloss (Kazakh alphabet) with shape keys Mouth_A/E/I/O/U.
"""
import argparse
import os
import sys

import bpy

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kzsl_pipeline import Pipeline  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
p = argparse.ArgumentParser()
p.add_argument("--fbx", nargs="+", required=True)
p.add_argument("--out", default="rokoko_retarget2.blend")
p.add_argument("--video")
p.add_argument("--target", default="Armature.001")
p.add_argument("--trans", type=int, default=45)
p.add_argument("--fpl", type=int, default=5)
p.add_argument("--no-lipsync", action="store_true")
p.add_argument("--stages", default="WD+A+C+N", choices=["WD", "WD+A", "WD+A+C", "WD+A+C+N"])
args = p.parse_args(argv)

scene = bpy.context.scene
tgt = bpy.data.objects[args.target]

pipe = Pipeline(tgt)


def bake_action(name, frames):
    act = bpy.data.actions.new(name)
    act.use_fake_user = True
    tgt.animation_data_create().action = act
    for pb in tgt.pose.bones:
        pb.rotation_mode = "QUATERNION"
    for i, fr in enumerate(frames):
        for n, (q, loc) in fr.items():
            pb = tgt.pose.bones[n]
            pb.rotation_quaternion = q
            pb.keyframe_insert("rotation_quaternion", frame=i + 1, group=n)
            if n == "Hips":
                pb.location = loc
                pb.keyframe_insert("location", frame=i + 1, group=n)
    for fc in act.fcurves:
        for k in fc.keyframe_points:
            k.interpolation = "LINEAR"
    tgt.animation_data.action = None
    return act


# 1) retarget each clip into its own action
actions = []
for path in args.fbx:
    clip = [pipe.local_pose(M) for M in pipe.transfer(path, stages=args.stages)]
    name = os.path.basename(path).replace("_hik.fbx", "").replace(".fbx", "")
    actions.append(bake_action(name, clip))
    print(f"{name}: {len(clip)} frames ({args.stages})")

# 2) NLA: one track per clip, the next one enters on top with Blend In
ad = tgt.animation_data
for t in list(ad.nla_tracks):
    ad.nla_tracks.remove(t)
start = 1
strips = []
for i, act in enumerate(actions):
    track = ad.nla_tracks.new()
    track.name = act.name
    strip = track.strips.new(act.name, start, act)
    if i == 0:
        strip.extrapolation = "HOLD"
    else:
        strip.blend_in = args.trans
        strip.extrapolation = "HOLD_FORWARD"
    strips.append(strip)
    start = int(strip.frame_end) + 1
scene.frame_start = 1
scene.frame_end = start - 1

# 2.5) mouth by letters and blinking (shape keys on the target meshes)
VISEME = {}
for chars, v in (("аәя", "A"), ("еэ", "E"), ("иіый", "I"), ("оөё", "O"), ("уұүю", "U")):
    for ch in chars:
        VISEME[ch] = v
SHAPE_FALLBACK = {"E": "I", "U": "O"}  # the teeth have no Mouth_E and Mouth_U
OPEN = 0.8  # maximum opening; 1.0 looks too wide


def key_values(kbs, frame, values):
    for kb, v in values.items():
        kbs[kb].value = v
        kbs[kb].keyframe_insert("value", frame=frame)


def lipsync():
    meshes = [o for o in bpy.data.objects
              if o.type == "MESH" and o.parent == tgt and o.data.shape_keys
              and "Mouth_A" in o.data.shape_keys.key_blocks]
    for mesh in meshes:
        keys = mesh.data.shape_keys
        kbs = keys.key_blocks
        keys.animation_data_create().action = bpy.data.actions.new(f"lipsync_{mesh.name}")

        def shape_of(v):
            return v if v in {k[6:] for k in kbs.keys() if k.startswith("Mouth_")} else SHAPE_FALLBACK.get(v)

        names = {kbs[f"Mouth_{v}"].name if f"Mouth_{v}" in kbs else None for v in "AEIOU"} - {None}
        zero = {n: 0.0 for n in names}
        for strip in strips:
            text = [c for c in strip.name.lower() if c.isalpha()]
            fpl = args.fpl
            begin = int(strip.frame_start) + (args.trans if strip.blend_in else 0)
            room = int(strip.frame_end) - begin - fpl
            fpl = max(2, min(fpl, room // max(1, len(text))))
            key_values(kbs, begin, zero)
            for i, ch in enumerate(text):
                vals = dict(zero)
                v = VISEME.get(ch)
                if v:
                    shape = shape_of(v)
                    if shape:
                        vals[f"Mouth_{shape}"] = OPEN
                key_values(kbs, begin + int((i + 0.5) * fpl), vals)
            key_values(kbs, begin + len(text) * fpl, zero)
        if "Eye_Blink" in kbs:  # blink every 3 s, 0.1 s long
            f = 90
            while f < scene.frame_end:
                for df, v in ((-3, 0.0), (0, 1.0), (3, 0.0)):
                    kbs["Eye_Blink"].value = v
                    kbs["Eye_Blink"].keyframe_insert("value", frame=f + df)
                f += 180
        for fc in keys.animation_data.action.fcurves:
            for k in fc.keyframe_points:
                k.interpolation = "LINEAR"
    print("lipsync:", [m.name for m in meshes])


if not args.no_lipsync:
    lipsync()

# 3) save
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(args.out))
print("saved", args.out, "frames", scene.frame_end)

# 4) render (settings apply to this run only and are not saved in the .blend)
if args.video:
    for o in bpy.data.objects:
        if o.type in ("ARMATURE", "MESH") and o.name != tgt.name:
            root = o if o.type == "ARMATURE" else o.parent
            if root is None or root.name != tgt.name:
                o.hide_render = True
    bpy.data.objects["Camera"].location.x = tgt.location.x
    r = scene.render
    r.resolution_x, r.resolution_y, r.resolution_percentage = 1280, 720, 100
    scene.eevee.taa_render_samples = 32
    r.image_settings.file_format = "FFMPEG"
    r.ffmpeg.format, r.ffmpeg.codec = "MPEG4", "H264"
    r.ffmpeg.constant_rate_factor, r.ffmpeg.ffmpeg_preset = "HIGH", "GOOD"
    r.ffmpeg.audio_codec = "NONE"
    r.filepath = os.path.abspath(args.video)
    bpy.ops.render.render(animation=True)
    print("video", args.video)
