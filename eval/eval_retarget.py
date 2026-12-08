"""
Technical evaluation of world-delta transfer, edge trimming and NLA transitions (paper, Section 5.1).
Run: blender -b scene.blend --python eval_retarget.py -- --fbx <dataset> --sample 100 --out results/eval51

The transfer functions are the same as in retarget_nla.py; the script additionally
stores the expected world orientations (Eq. (5)) and, after baking, compares them
with the actual avatar pose.

  --fbx     FBX files and/or folders (folders are searched recursively)
  --sample  number of clips (spread evenly over folders, seed 0); 0 = all
  --target  target armature (default Armature.001)
  --trans   transition length, frames (default 45, as in retarget_nla.py)
  --out     output prefix (default eval)

Output: <out>_clips.csv, <out>_junctions.csv and a console summary.
The input .blend is neither saved nor modified.
"""
import argparse, csv, math, os, random, statistics, sys, time
from collections import defaultdict

import bpy
from mathutils import Matrix

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
p = argparse.ArgumentParser()
p.add_argument("--fbx", nargs="+", required=True)
p.add_argument("--sample", type=int, default=100)
p.add_argument("--target", default="Armature.001")
p.add_argument("--trans", type=int, default=45)
p.add_argument("--out", default="eval")
args = p.parse_args(argv)

scene = bpy.context.scene
tgt = bpy.data.objects[args.target]

# ---- same as in retarget_nla.py ------ ---------------------------------------
BONE_MAP = {b.name: b.name for b in tgt.data.bones}
BONE_MAP.update({"Spine1": "Spine2", "Spine2": "Spine3"})
JUMP = 2.0


def rot(m):
    return m.to_3x3().normalized().to_quaternion()


def import_armature(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    return next(o for o in new if o.type == "ARMATURE"), new


def step(c, i):
    return sum(c[i][n][0].rotation_difference(c[i + 1][n][0]).angle for n in c[i])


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
# -----------------------------------------------------------------------------


def retarget(src, f0, f1):
    """Same computation as in retarget_nla.py; also returns the expected world
    orientations Qt (Eq. (5)) and the hips position (Eq. (6))."""
    sb = src.data.bones
    order = list(tgt.data.bones)
    rest = {b.name: tgt.matrix_world @ b.matrix_local for b in order}
    srest = {n: src.matrix_world @ sb[n].matrix_local for n in sb.keys()}
    scene.frame_set(f0)
    h0 = (src.matrix_world @ src.pose.bones["Hips"].matrix).translation.copy()
    k = rest["Hips"].translation.z / srest["Hips"].translation.z
    frames, expected = [], []
    for f in range(f0, f1 + 1):
        scene.frame_set(f)
        M, out, exp = {}, {}, {}
        for b in order:
            n = b.name
            s = BONE_MAP.get(n)
            if s in sb:
                Qs = rot(src.matrix_world @ src.pose.bones[s].matrix)
                Qt = (Qs @ rot(srest[s]).inverted()) @ rot(rest[n])
                if n == "Hips":
                    hp = (src.matrix_world @ src.pose.bones["Hips"].matrix).translation
                    head = rest[n].translation + (hp - h0) * k
                elif b.parent:
                    head = (M[b.parent.name] @ (rest[b.parent.name].inverted() @ rest[n])).translation
                else:
                    head = rest[n].translation
                Mb = Matrix.Translation(head) @ Qt.to_matrix().to_4x4()
                exp[n] = (Qt.copy(), head.copy())
            elif b.parent:
                Mb = M[b.parent.name] @ (rest[b.parent.name].inverted() @ rest[n])
            else:
                Mb = rest[n]
            M[n] = Mb
            if b.parent:
                L = rest[b.parent.name].inverted() @ rest[n]
                B = L.inverted() @ M[b.parent.name].inverted() @ Mb
            else:
                B = rest[n].inverted() @ Mb
            out[n] = (B.to_quaternion(), B.to_translation())
        frames.append(out)
        expected.append(exp)
    return frames, expected, k


FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def is_finger(n):
    return any(f in n for f in FINGERS)


def deg(x):
    return math.degrees(x)


def pctl(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))] if v else float("nan")


def world_rots(names):
    return {n: rot(tgt.matrix_world @ tgt.pose.bones[n].matrix) for n in names}


def collect(paths):
    files = []
    for pth in paths:
        if os.path.isdir(pth):
            for dp, _, fs in os.walk(pth):
                files += [os.path.join(dp, f) for f in fs if f.lower().endswith(".fbx")]
        elif pth.lower().endswith(".fbx"):
            files.append(pth)
    files.sort()
    if args.sample and len(files) > args.sample:
        by = defaultdict(list)
        for f in files:
            by[os.path.basename(os.path.dirname(f))].append(f)
        rnd = random.Random(0)
        for v in by.values():
            rnd.shuffle(v)
        picked, keys = [], sorted(by)
        while len(picked) < args.sample:
            for kk in keys:
                if by[kk] and len(picked) < args.sample:
                    picked.append(by[kk].pop())
        files = sorted(picked)
    return files


files = collect(args.fbx)
print(f"Clips to evaluate: {len(files)}")
ad = tgt.animation_data_create()
for t in list(ad.nla_tracks):
    ad.nla_tracks.remove(t)
ad.action = None

rows, actions, mapped = [], [], None
for idx, path in enumerate(files, 1):
    name = os.path.basename(path).replace("_hik.fbx", "").replace(".fbx", "")
    folder = os.path.basename(os.path.dirname(path))
    try:
        t0 = time.perf_counter()
        src, new = import_armature(path)
        t_imp = time.perf_counter() - t0
        a = src.animation_data.action
        n_src = int(a.frame_range[1]) - int(a.frame_range[0]) + 1
        t1 = time.perf_counter()
        clip, exp, k = retarget(src, int(a.frame_range[0]) + 1, int(a.frame_range[1]))
        t_ret = time.perf_counter() - t1
        n_before = len(clip)
        head = tail = 0
        while len(clip) > 2 and step(clip, 0) > JUMP:
            clip.pop(0); exp.pop(0); head += 1
        while len(clip) > 2 and step(clip, len(clip) - 2) > JUMP:
            clip.pop(); exp.pop(); tail += 1
        deltas = [step(clip, i) for i in range(len(clip) - 1)]
        t2 = time.perf_counter()
        act = bake_action(name, clip)
        t_bake = time.perf_counter() - t2
        for o in new:
            bpy.data.objects.remove(o, do_unlink=True)
        # check: baked avatar pose against Eqs. (5)-(6)
        mapped = mapped or sorted(exp[0].keys())
        ad.action = act
        eb, ef, eh = [], [], []
        for i, e in enumerate(exp):
            scene.frame_set(i + 1)
            for n, (q_exp, h_exp) in e.items():
                pb = tgt.pose.bones[n]
                q = rot(tgt.matrix_world @ pb.matrix)
                (ef if is_finger(n) else eb).append(deg(q.rotation_difference(q_exp).angle))
                if n == "Hips":
                    eh.append(((tgt.matrix_world @ pb.matrix).translation - h_exp).length)
        ad.action = None
        actions.append(act)
        rows.append(dict(
            folder=folder, gloss=name, frames_src=n_src, frames_after_skip=n_before,
            trim_head=head, trim_tail=tail, frames_out=len(clip), k=round(k, 5),
            err_body_mean_deg=round(statistics.mean(eb), 5), err_body_max_deg=round(max(eb), 5),
            err_finger_mean_deg=round(statistics.mean(ef), 5) if ef else "",
            err_finger_max_deg=round(max(ef), 5) if ef else "",
            hips_err_max_m=round(max(eh), 6) if eh else "",
            delta_mean_deg=round(deg(statistics.mean(deltas)), 3) if deltas else "",
            delta_p95_deg=round(deg(pctl(deltas, 0.95)), 3) if deltas else "",
            delta_max_deg=round(deg(max(deltas)), 3) if deltas else "",
            t_import_s=round(t_imp, 3), t_retarget_s=round(t_ret, 3), t_bake_s=round(t_bake, 3)))
        print(f"[{idx}/{len(files)}] {folder}/{name}: {len(clip)} frames, trimmed {head}+{tail}")
    except Exception as ex:
        print(f"[{idx}/{len(files)}] ERROR {path}: {ex}")

# ---- junctions: same NLA layout as in retarget_nla.py ------------------------
start, strips = 1, []
for i, act in enumerate(actions):
    tr = ad.nla_tracks.new(); tr.name = act.name
    st = tr.strips.new(act.name, start, act)
    if i == 0:
        st.extrapolation = "HOLD"
    else:
        st.blend_in = args.trans
        st.extrapolation = "HOLD_FORWARD"
    strips.append(st)
    start = int(st.frame_end) + 1


def max_delta(f_from, f_to):
    prev, best = None, 0.0
    for f in range(f_from, f_to + 1):
        scene.frame_set(f)
        cur = world_rots(mapped)
        if prev:
            best = max(best, sum(cur[n].rotation_difference(prev[n]).angle for n in mapped))
        prev = cur
    return deg(best)


junctions = []
if mapped and len(strips) > 1:
    for i in range(1, len(strips)):
        b = int(strips[i].frame_start)
        lo, hi = b - 3, b + args.trans + 3
        with_tr = max_delta(lo, hi)
        strips[i].blend_in = 0
        without_tr = max_delta(lo, hi)
        strips[i].blend_in = args.trans
        junctions.append(dict(prev=strips[i - 1].name, next=strips[i].name,
                              max_delta_with_transition_deg=round(with_tr, 3),
                              max_delta_without_transition_deg=round(without_tr, 3)))

# ---- output-------------------------------------------------------------------
if rows:
    with open(args.out + "_clips.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
if junctions:
    with open(args.out + "_junctions.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(junctions[0])); w.writeheader(); w.writerows(junctions)


def s(key, f=statistics.mean):
    v = [r[key] for r in rows if r[key] != ""]
    return f(v) if v else float("nan")


print("=" * 64)
print(f"Clips processed: {len(rows)} of {len(files)}; mapped bones: {len(mapped or [])}")
if rows:
    print(f"Transfer error, body:    mean {s('err_body_mean_deg'):.4f}°, max {s('err_body_max_deg', max):.4f}°")
    print(f"Transfer error, fingers: mean {s('err_finger_mean_deg'):.4f}°, max {s('err_finger_max_deg', max):.4f}°")
    print(f"Hips position error: max {s('hips_err_max_m', max):.6f} m")
    trimmed = sum(1 for r in rows if r['trim_head'] or r['trim_tail'])
    print(f"Trimming: {trimmed} clips ({100 * trimmed / len(rows):.1f}%), "
          f"on average {s('trim_head'):.2f} frames at the start and {s('trim_tail'):.2f} at the end")
    print(f"Within-clip pose jump δ: mean {s('delta_mean_deg'):.2f}°, "
          f"95th percentile (median over clips) {s('delta_p95_deg', statistics.median):.2f}°")
    print(f"Time per clip: import {s('t_import_s'):.2f} s, retargeting {s('t_retarget_s'):.2f} s, "
          f"baking {s('t_bake_s'):.2f} s")
if junctions:
    w_ = [j['max_delta_with_transition_deg'] for j in junctions]
    wo = [j['max_delta_without_transition_deg'] for j in junctions]
    print(f"Junctions ({len(junctions)}): max jump without transition, median {statistics.median(wo):.1f}°, "
          f"with a {args.trans}-frame transition, median {statistics.median(w_):.1f}°")
print(f"Saved: {args.out}_clips.csv, {args.out}_junctions.csv")
