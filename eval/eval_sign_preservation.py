"""
Sign-preservation evaluation (paper, Section 5.2): pose, contact and surface measures for the
transfer variants WD, WD+A, WD+A+C and WD+A+C+N on a sample of clips.

Run (Blender 4.5 LTS):
  blender -b rokoko.blend --python eval_sign_preservation.py -- \
      --fbx <dataset folder or files> --list eval_100_clips_list.txt --out results/eval

Writes <out>_clips.csv (one row per clip and variant) and prints the summary of Tables 9-11.
"""
import argparse, csv, math, os, statistics, sys, time, unicodedata
from collections import defaultdict

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from kzsl_pipeline import Pipeline, FINGERS, SIDES, TAU_HF, COLLAR_R  # noqa: E402

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
p = argparse.ArgumentParser()
p.add_argument("--fbx", nargs="+", required=True)
p.add_argument("--list", default="", help="text file with folder/file.fbx lines; default: all clips")
p.add_argument("--target", default="Armature.001")
p.add_argument("--body", default="CC_Base_Body.001")
p.add_argument("--cloth", default="Tunic")
p.add_argument("--every", type=int, default=5, help="surface check on every n-th frame")
p.add_argument("--out", default="eval")
args = p.parse_args(argv)

scene = bpy.context.scene
tgt = bpy.data.objects[args.target]
body, cloth = bpy.data.objects[args.body], bpy.data.objects[args.cloth]
P = Pipeline(tgt, args.body, args.cloth)
VARIANTS = ["WD", "WD+A", "WD+A+C", "WD+A+C+N"]
PINCH, FACE, HANDS = 0.20, TAU_HF, 0.15      # contact thresholds (hand length / arm length / arm length)
DEPTH = 0.003                                 # penetration counted above 3 mm
NEAR = 0.02                                   # "within 2 cm of the skin"


# ------------------------------------------------------------------ pose measures (Table 8)
SEGMENTS = list(P.SEG_OF.items())


def angle(u, v):
    if u.length < 1e-9 or v.length < 1e-9:
        return float("nan")
    return math.degrees(u.angle(v))


def head_ref(Pt, ref):
    return 0.5 * (Pt["LeftArm"] + Pt["RightArm"]) + O_HEAD * ref["mean_arm"]


def features(Pt, ref):
    f = {}
    for a, c in SEGMENTS:
        f[("dir", a)] = (Pt[c] - Pt[a]).normalized()
    F = head_ref(Pt, ref)
    for sd in SIDES:
        hand = Pt[f"{sd}Hand"]
        f[("wrist_rel_shoulder", sd)] = (hand - Pt[f"{sd}Arm"]) / ref[f"{sd}_arm"]
        tips = {fn: Pt[f"{sd}Hand{fn}3_end"] for fn in FINGERS}
        f[("tip_head", sd)] = min((t - F).length for t in tips.values()) / ref[f"{sd}_arm"]
        for fn in FINGERS:
            chain = [f"{sd}Hand", f"{sd}Hand{fn}1", f"{sd}Hand{fn}2", f"{sd}Hand{fn}3", f"{sd}Hand{fn}3_end"]
            for i in range(3):
                f[("flex", sd, fn, i)] = angle(Pt[chain[i + 1]] - Pt[chain[i]], Pt[chain[i + 2]] - Pt[chain[i + 1]])
        for fn in FINGERS[1:]:
            f[("pinch", sd, fn)] = (tips["Thumb"] - tips[fn]).length / ref[f"{sd}_hand"]
    lt = [Pt[f"LeftHand{fn}3_end"] for fn in FINGERS] + [Pt["LeftHand"]]
    rt = [Pt[f"RightHand{fn}3_end"] for fn in FINGERS] + [Pt["RightHand"]]
    f[("hand_hand",)] = min((a - b).length for a in lt for b in rt) / ref["mean_arm"]
    f[("wrist_traj", "Left")] = Pt["LeftHand"] / ref["mean_arm"]
    f[("wrist_traj", "Right")] = Pt["RightHand"] / ref["mean_arm"]
    return f


def compare(fs, fa, acc):
    for key, vs in fs.items():
        va, kind = fa[key], key[0]
        if kind == "dir":
            g = P.group(key[1])
            if g in ("arms", "fingers"):
                acc["dir_" + g].append(angle(vs, va))
        elif kind == "wrist_rel_shoulder":
            acc["wrist_vs_shoulder"].append((vs - va).length)
        elif kind == "tip_head":
            acc["tip_head"].append(abs(vs - va))
            acc["c_face"].append((vs < FACE, va < FACE))
        elif kind == "flex":
            acc["finger_flexion"].append(abs(vs - va))
        elif kind == "pinch":
            acc["pinch_dist"].append(abs(vs - va))
            acc["c_pinch"].append((vs < PINCH, va < PINCH))
        elif kind == "hand_hand":
            acc["hand_hand"].append(abs(vs - va))
            acc["c_hands"].append((vs < HANDS, va < HANDS))


def jerk(traj):
    x = np.array([v[:] for v in traj])
    return float(np.mean(np.linalg.norm(np.diff(x, 3, axis=0), axis=1))) if len(x) > 3 else float("nan")


# ------------------------------------------------------------------ surface measures (Section 5.2.5)
def dominant(o):
    names = {g.index: g.name for g in o.vertex_groups}
    return [names.get(max(v.groups, key=lambda g: g.weight).group) if v.groups else None for v in o.data.vertices]


DB, DC = dominant(body), dominant(cloth)
HAND_V = {sd: [i for i, d in enumerate(DB) if d and d.startswith(f"{sd}Hand")] for sd in SIDES}
HEAD_F = [f.index for f in body.data.polygons if all(DB[v] in ("Head", "Neck") for v in f.vertices)]
HAND_F = {sd: [f.index for f in body.data.polygons if all((DB[v] or "").startswith(f"{sd}Hand") for v in f.vertices)] for sd in SIDES}
_neck = tgt.matrix_world @ tgt.data.bones["Neck"].head_local
_cw = cloth.matrix_world
TORSO_F = [f.index for f in cloth.data.polygons                      # upper-body clothing without the collar opening
           if all(DC[v] in ("Spine", "Spine1", "Spine2") for v in f.vertices)
           and all((_cw @ cloth.data.vertices[v].co - _neck).length >= COLLAR_R for v in f.vertices)]
RAYS = [Vector(d).normalized() for d in ((1, 0.1, 0.2), (-0.2, 1, 0.1), (0.1, -0.3, 1), (-1, -0.2, 0.3), (0.3, 0.2, -1))]


def set_pose(M):
    for n, (q, loc) in P.local_pose(M).items():
        pb = tgt.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        pb.rotation_quaternion = q
        if n == "Hips":
            pb.location = loc
    bpy.context.view_layer.update()


def deformed(o):
    dg = bpy.context.evaluated_depsgraph_get()
    oe = o.evaluated_get(dg)
    me = oe.to_mesh()
    W = oe.matrix_world
    V = [W @ v.co for v in me.vertices]
    oe.to_mesh_clear()
    return V


def tree(V, mesh, faces):
    polys = [tuple(mesh.polygons[i].vertices) for i in faces]
    return BVHTree.FromPolygons(V, polys)


def inside_parity(t, q):
    votes = 0
    for d in RAYS:
        o, hits = q.copy(), 0
        for _ in range(32):
            loc, _, _, _ = t.ray_cast(o, d)
            if loc is None:
                break
            hits += 1
            o = loc + d * 1e-5
        votes += hits % 2
    return votes >= 3


def surface_check(M):
    set_pose(M)
    VB, VC = deformed(body), deformed(cloth)
    t_head = tree(VB, body.data, HEAD_F)
    t_hand = {sd: tree(VB, body.data, HAND_F[sd]) for sd in SIDES}
    # torso faces with normals oriented away from the torso axis
    hip, neck = (tgt.matrix_world @ tgt.pose.bones["Hips"].head), (tgt.matrix_world @ tgt.pose.bones["Neck"].head)
    u = (neck - hip).normalized()
    polys = []
    for i in TORSO_F:
        vs = list(cloth.data.polygons[i].vertices)
        c = sum((VC[v] for v in vs), Vector()) / len(vs)
        nrm = (VC[vs[1]] - VC[vs[0]]).cross(VC[vs[2]] - VC[vs[0]])
        out = c - (hip + u * (c - hip).dot(u))
        polys.append(tuple(vs) if nrm.dot(out) >= 0 else tuple(reversed(vs)))
    t_torso = BVHTree.FromPolygons(VC, polys)
    res = {"head": 0.0, "torso": 0.0, "hand": 0.0, "clear_head": float("inf")}
    hc = tgt.matrix_world @ tgt.pose.bones["Head"].head
    for sd in SIDES:
        other = "Right" if sd == "Left" else "Left"
        for vi in HAND_V[sd]:
            q = VB[vi]
            # head and neck skin: ray parity, majority of five rays
            near = t_head.find_nearest(q, 0.25)
            if near[0] is not None:
                if (q - hc).length < 0.25 and inside_parity(t_head, q):
                    res["head"] = max(res["head"], near[3])
                else:
                    res["clear_head"] = min(res["clear_head"], near[3])
            # other hand: ray parity
            nh = t_hand[other].find_nearest(q, 0.05)
            if nh[0] is not None and inside_parity(t_hand[other], q):
                res["hand"] = max(res["hand"], nh[3])
            # torso clothing: behind the nearest face within 5 cm
            nt = t_torso.find_nearest(q, 0.05)
            if nt[0] is not None:
                s = (q - nt[0]).dot(nt[1])
                if s < 0:
                    res["torso"] = max(res["torso"], -s)
    return res


# ------------------------------------------------------------------ clips
def collect():
    files = []
    for pth in args.fbx:
        if os.path.isdir(pth):
            for dp, _, fs in os.walk(pth):
                files += [os.path.join(dp, f) for f in fs if f.lower().endswith(".fbx")]
        else:
            files.append(pth)
    if args.list:
        want = {unicodedata.normalize("NFC", l.strip()) for l in open(args.list, encoding="utf-8") if l.strip()}
        files = [f for f in files if unicodedata.normalize("NFC", "/".join(f.split(os.sep)[-2:])) in want]
    return sorted(files)


def summarize(acc):
    row = {}
    for k, v in acc.items():
        if k.startswith("c_"):
            row[k + "_tp"] = sum(1 for s, a in v if s and a)
            row[k + "_fp"] = sum(1 for s, a in v if a and not s)
            row[k + "_fn"] = sum(1 for s, a in v if s and not a)
        else:
            v = [x for x in v if x == x]
            row[k] = statistics.mean(v) if v else float("nan")
    return row


files = collect()
print(f"Clips: {len(files)}")
rows = []
for idx, path in enumerate(files, 1):
    name = os.path.basename(path).replace("_hik.fbx", "").replace(".fbx", "")
    t0 = time.perf_counter()
    out = P.transfer(path, keep_all=True)
    t_all = time.perf_counter() - t0
    PS, (ref_s, ref_a) = out["_source_points"], out["_refs"]
    O_HEAD = out["_o_head"]               # head reference offset (Section 3.4)
    for var in VARIANTS:
        clip = out[var]
        acc = defaultdict(list)
        for Ps, M in zip(PS, clip):
            Pa = {n: M[n].translation.copy() for n in M}
            compare(features(Ps, ref_s), features(Pa, ref_a), acc)
        row = dict(clip=name, variant=var, frames=len(clip), t_clip_s=round(t_all, 2))
        row.update(summarize(acc))
        row["jerk_ratio"] = statistics.mean(
            jerk([M[f"{sd}Hand"].translation / ref_a["mean_arm"] for M in clip]) /
            jerk([Ps[f"{sd}Hand"] / ref_s["mean_arm"] for Ps in PS]) for sd in SIDES)
        # surface
        chk = list(range(0, len(clip), args.every))
        pen = defaultdict(int); depth = defaultdict(list); near_head = 0; near_pen = 0; near_touch = 0; clear = []
        for i in chk:
            r = surface_check(clip[i])
            anyp = False
            for k in ("head", "torso", "hand"):
                if r[k] > DEPTH:
                    pen[k] += 1; depth[k].append(r[k]); anyp = True
            pen["any"] += anyp
            F = head_ref(PS[i], ref_s)
            if any(min((PS[i][f"{sd}Hand{fn}3_end"] - F).length for fn in FINGERS) / ref_s[f"{sd}_arm"] < FACE for sd in SIDES):
                near_head += 1
                if r["head"] > DEPTH:
                    near_pen += 1
                else:
                    clear.append(r["clear_head"])
                    near_touch += r["clear_head"] <= NEAR
        row["checked"] = len(chk)
        for k in ("head", "torso", "hand", "any"):
            row["pen_" + k] = pen[k]
            if k != "any":
                row["depth_" + k] = statistics.median(depth[k]) if depth[k] else ""
        row.update(near_head=near_head, near_head_pen=near_pen, near_head_touch2cm=near_touch,
                   clear_head_median=statistics.median(clear) if clear else "")
        rows.append(row)
    print(f"[{idx}/{len(files)}] {name}: {len(out['WD'])} frames, {t_all:.1f} s; "
          f"penetration any WD {rows[-4]['pen_any']}/{rows[-4]['checked']}, full {rows[-1]['pen_any']}/{rows[-1]['checked']}", flush=True)
    keys = sorted({k for r in rows for k in r})
    with open(args.out + "_clips.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)

# ------------------------------------------------------------------ summary
print("=" * 72)
for var in VARIANTS:
    R = [r for r in rows if r["variant"] == var]
    f1 = {}
    for c in ("c_pinch", "c_hands", "c_face"):
        tp, fp, fn = (sum(r.get(f"{c}_{x}", 0) for r in R) for x in ("tp", "fp", "fn"))
        pr = tp / (tp + fp) if tp + fp else float("nan"); rc = tp / (tp + fn) if tp + fn else float("nan")
        f1[c] = 2 * pr * rc / (pr + rc) if pr + rc else float("nan")
    chk = sum(r["checked"] for r in R)
    print(f"{var:9s} pen any {100 * sum(r['pen_any'] for r in R) / chk:5.1f}%  head {100 * sum(r['pen_head'] for r in R) / chk:4.1f}%"
          f"  torso {100 * sum(r['pen_torso'] for r in R) / chk:4.1f}%  hand {100 * sum(r['pen_hand'] for r in R) / chk:4.1f}%"
          f" | F1 pinch {f1['c_pinch']:.2f} hands {f1['c_hands']:.2f} head {f1['c_face']:.2f}"
          f" | wrist {statistics.median(r['wrist_vs_shoulder'] for r in R):.3f} hand-hand {statistics.median(r['hand_hand'] for r in R):.3f}")
print("saved", args.out + "_clips.csv")
