#!/usr/bin/env python3
"""
Statistics of the FBX dataset (Rokoko Studio, HumanIK) without Blender (paper, Section 4).

Run:
    python3 fbx_dataset_stats.py /path/to/dataset

Output (in the current folder):
    fbx_files.csv    one row per file
    fbx_folders.csv  summary per folder (section)
    + a console summary
"""
import os, sys, csv, struct, zlib, statistics
from collections import Counter, defaultdict

KTIME = 46186158000  # FBX ticks per second
TIMEMODE_FPS = {1: 120, 2: 100, 3: 60, 4: 50, 5: 48, 6: 30, 7: 30, 8: 29.97, 9: 29.97,
                10: 25, 11: 24, 12: 1000, 13: 23.976, 15: 96, 16: 72, 17: 59.94, 18: 119.88}

# HumanIK names from BONE_MAP of retarget_nla.py (52 bones)
BONE_MAP_SRC = ["Hips", "Spine", "Spine1", "Spine2", "Neck", "Head"]
for side in ("Left", "Right"):
    BONE_MAP_SRC += [side + b for b in ("Shoulder", "Arm", "ForeArm", "Hand")]
    for f in ("Thumb", "Index", "Middle", "Ring", "Pinky"):
        BONE_MAP_SRC += [f"{side}Hand{f}{i}" for i in (1, 2, 3)]
    BONE_MAP_SRC += [side + b for b in ("UpLeg", "Leg", "Foot", "ToeBase")]
assert len(BONE_MAP_SRC) == 52


def parse_fbx(path):
    d = open(path, "rb").read()
    if d[:20] != b"Kaydara FBX Binary  ":
        raise ValueError("not a binary FBX (ASCII FBX is not supported)")
    ver = struct.unpack("<I", d[23:27])[0]
    big = ver >= 7500

    def node(o):
        if big:
            end, n_prop, _ = struct.unpack("<QQQ", d[o:o + 24]); o += 24
        else:
            end, n_prop, _ = struct.unpack("<III", d[o:o + 12]); o += 12
        nl = d[o]; o += 1
        if end == 0:
            return None, o
        name = d[o:o + nl].decode("latin1"); o += nl
        props = []
        for _ in range(n_prop):
            t = chr(d[o]); o += 1
            if t == "Y": v = struct.unpack("<h", d[o:o + 2])[0]; o += 2
            elif t == "C": v = d[o] != 0; o += 1
            elif t == "I": v = struct.unpack("<i", d[o:o + 4])[0]; o += 4
            elif t == "F": v = struct.unpack("<f", d[o:o + 4])[0]; o += 4
            elif t == "D": v = struct.unpack("<d", d[o:o + 8])[0]; o += 8
            elif t == "L": v = struct.unpack("<q", d[o:o + 8])[0]; o += 8
            elif t in "SR":
                ln = struct.unpack("<I", d[o:o + 4])[0]; o += 4
                v = d[o:o + ln]; o += ln
                if t == "S": v = v.decode("utf8", "replace")
            elif t in "fdlib":
                n, enc, cl = struct.unpack("<III", d[o:o + 12]); o += 12
                raw = d[o:o + cl]; o += cl
                if t == "d" and name == "KeyTime":
                    pass
                if enc: raw = zlib.decompress(raw)
                fmt = {"f": "f", "d": "d", "l": "q", "i": "i", "b": "?"}[t]
                v = struct.unpack("<%d%s" % (n, fmt), raw) if name in ("KeyTime",) else n
            else:
                raise ValueError("unknown property type " + t)
            props.append(v)
        kids = []
        while o < end:
            c, o = node(o)
            if c is None:
                break
            kids.append(c)
        return {"name": name, "props": props, "ch": kids}, end

    o, top = 27, {}
    while o < len(d) - 200:
        n, o = node(o)
        if n is None:
            break
        top[n["name"]] = n
    return ver, top


def sub(n, name):
    return [c for c in n["ch"] if c["name"] == name]


def analyse(path):
    ver, top = parse_fbx(path)
    gs = {p["props"][0]: p["props"][4:] for p in sub(sub(top["GlobalSettings"], "Properties70")[0], "P")}
    mode = gs.get("TimeMode", [None])[0]
    fps = gs.get("CustomFrameRate", [None])[0] if mode == 14 else TIMEMODE_FPS.get(mode)
    # duration from the Take
    dur = None
    for t in sub(top.get("Takes", {"ch": []}), "Take"):
        lt = sub(t, "LocalTime")
        if lt:
            a, b = lt[0]["props"][:2]
            dur = (b - a) / KTIME
    # number of keys on the longest curve
    nkeys = 0
    for c in sub(top["Objects"], "AnimationCurve"):
        kt = sub(c, "KeyTime")
        if kt:
            nkeys = max(nkeys, len(kt[0]["props"][0]))
    bones = [m["props"][1].split("\x00")[0] for m in sub(top["Objects"], "Model") if m["props"][2] == "LimbNode"]
    meshes = sum(1 for m in sub(top["Objects"], "Model") if m["props"][2] == "Mesh")
    bs = set(bones)
    mapped = [b for b in BONE_MAP_SRC if b in bs]
    missing = [b for b in BONE_MAP_SRC if b not in bs]
    unused = sorted(bs - set(BONE_MAP_SRC))
    frames = round(dur * fps) + 1 if (dur is not None and fps) else nkeys
    return dict(version=ver, fps=fps, frames=frames, keys=nkeys, duration_s=round(dur, 3) if dur else None,
                bones=len(bones), meshes=meshes, mapped=len(mapped),
                missing=";".join(missing), unused=";".join(unused),
                up_axis=gs.get("UpAxis", [None])[0], unit_cm=gs.get("UnitScaleFactor", [None])[0])


def main(root):
    rows, errors = [], []
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            if not f.lower().endswith(".fbx"):
                continue
            p = os.path.join(dp, f)
            rel = os.path.relpath(dp, root)
            folder = rel.split(os.sep)[0] if rel != "." else "(root)"
            gloss = os.path.splitext(f)[0]
            if gloss.lower().endswith("_hik"):
                gloss = gloss[:-4]
            try:
                r = analyse(p)
            except Exception as e:
                errors.append((p, str(e))); continue
            r.update(folder=folder, gloss=gloss, file=os.path.relpath(p, root), size_mb=round(os.path.getsize(p) / 2**20, 3))
            rows.append(r)
    if not rows:
        print("No FBX files found."); return
    cols = ["folder", "gloss", "file", "fps", "frames", "duration_s", "keys", "bones", "mapped", "missing", "unused",
            "meshes", "up_axis", "unit_cm", "version", "size_mb"]
    with open("fbx_files.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)
    by = defaultdict(list)
    for r in rows:
        by[r["folder"]].append(r)
    with open("fbx_folders.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh); w.writerow(["folder", "files", "unique_glosses", "frames_min", "frames_max", "frames_median", "total_min"])
        for k in sorted(by):
            fr = [r["frames"] for r in by[k]]
            w.writerow([k, len(by[k]), len({r["gloss"] for r in by[k]}), min(fr), max(fr), statistics.median(fr),
                        round(sum(r["duration_s"] or 0 for r in by[k]) / 60, 2)])
    fr = [r["frames"] for r in rows]
    print("=" * 60)
    print(f"FBX files: {len(rows)}   folders: {len(by)}   unique glosses: {len({(r['folder'], r['gloss']) for r in rows})}")
    print(f"Frame rate: {dict(Counter(r['fps'] for r in rows))}")
    print(f"Frames: min {min(fr)}  max {max(fr)}  median {statistics.median(fr)}")
    print(f"Total duration: {sum(r['duration_s'] or 0 for r in rows) / 60:.1f} min")
    print(f"Bones in skeleton: {dict(Counter(r['bones'] for r in rows))}")
    print(f"BONE_MAP pairs found: {dict(Counter(r['mapped'] for r in rows))}")
    print(f"Unused bones (variants): {dict(Counter(r['unused'] for r in rows))}")
    print(f"Size: {sum(r['size_mb'] for r in rows):.1f} MB")
    if errors:
        print(f"Read errors: {len(errors)}"); [print("  ", p, e) for p, e in errors[:10]]
    print("Saved: fbx_files.csv, fbx_folders.csv")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit(1)
    main(sys.argv[1])
