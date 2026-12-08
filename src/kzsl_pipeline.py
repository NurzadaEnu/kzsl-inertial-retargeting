"""
Retargeting of Rokoko (HumanIK) inertial capture to a Character Creator avatar in Blender.

Stages (paper, Sections 3.2-3.5):
  WD  world-delta transfer of bone rotations relative to the REST poses   (eq. 3-4)
  A   REST-pose alignment of arm, finger and leg segments                 (eq. 7-8)
  C   contact correction: hand-hand and hand-near-head wrist targets,
      Gaussian smoothing, analytical two-bone IK                          (eq. 9-10)
  N   penetration resolution against head skin, torso clothing and the
      other hand, clearance 4 mm, damped iterations and smoothed rounds   (eq. 11)

Use from a script running inside Blender 4.5 LTS (blender -b scene.blend --python ...):
    P = Pipeline(bpy.data.objects["Armature.001"], body="CC_Base_Body.001", cloth="Tunic")
    clip = P.transfer(fbx_path, stages="WD+A+C+N")      # list of world bone matrices per frame
    pose = [P.local_pose(M) for M in clip]               # pose-basis (quat, loc) per bone, ready to key
"""
import math

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")
SIDES = ("Left", "Right")

# trimming of T-pose / glitch frames at clip edges (sum of bone rotation changes between frames, rad)
JUMP = 2.0
# contact correction (Section 3.4)
TAU_HH, TAU_HF = 0.15, 0.35     # contact thresholds, arm lengths
T_SOFT = 0.03                   # soft weighting of the closest finger, arm lengths
SIGMA_C = 4.0                   # smoothing of wrist offsets, frames
# penetration resolution (Section 3.5)
DELTA = 0.004                   # clearance, m
RADIUS = 0.08                   # search radius for the closest obstacle point, m
OTHER_HAND = 0.6                # share of a hand-hand correction taken by each hand
ITERS, ROUNDS = 6, 6
DAMP = 0.7                      # damping of the per-frame iterations
SIGMA_N = 8.0                   # smoothing of wrist offsets, frames
COLLAR_R = 0.12                 # clothing closer than this to the neck joint is the collar opening, m


def rot(m):
    return m.to_3x3().normalized().to_quaternion()


def npm(m):
    return np.array(m, dtype=np.float64)


def smoothstep_weight(d, lo, hi):
    """1 below lo, 0 above hi, smooth in between (eq. 9)."""
    if d <= lo:
        return 1.0
    if d >= hi:
        return 0.0
    x = (hi - d) / (hi - lo)
    return x * x * (3 - 2 * x)


def two_bone_ik(S, E, W, T, a, b):
    """Shoulder S, elbow E, wrist W; new elbow and wrist for target T, keeping the elbow plane."""
    d = T - S
    L = min(d.length, a + b - 1e-6)
    L = max(L, abs(a - b) + 1e-6)
    u = d.normalized()
    pole = (E - S) - u * (E - S).dot(u)
    if pole.length < 1e-9:
        pole = (W - S).orthogonal()
    pole.normalize()
    x = (a * a - b * b + L * L) / (2 * L)
    h = math.sqrt(max(a * a - x * x, 0.0))
    return S + u * x + pole * h, S + u * L


def import_armature(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.fbx(filepath=path)
    new = [o for o in bpy.data.objects if o not in before]
    return next(o for o in new if o.type == "ARMATURE"), new


class Pipeline:
    def __init__(self, tgt, body="CC_Base_Body.001", cloth="Tunic"):
        self.tgt = tgt
        self.scene = bpy.context.scene
        TB = tgt.data.bones
        self.order = list(TB)                       # parents before children
        self.rest = {b.name: tgt.matrix_world @ b.matrix_local for b in self.order}
        self.Lrel = {b.name: self.rest[b.parent.name].inverted() @ self.rest[b.name] for b in self.order if b.parent}
        # avatar bone -> source bone: same HumanIK names; the capture has four spine bones, the avatar three
        self.BONE_MAP = {b.name: b.name for b in TB}
        self.BONE_MAP.update({"Spine1": "Spine2", "Spine2": "Spine3"})
        # avatar end bones -> FBX end empties
        self.END_MAP = {"Head_end": "HeadEnd"}
        for sd in SIDES:
            for f in FINGERS:
                self.END_MAP[f"{sd}Hand{f}3_end"] = f"{sd}Hand{f}4"
            self.END_MAP[f"{sd}ToeBase_end"] = f"{sd}ToeBaseEnd"
        self.SEG_OF = {}
        for b in self.order:
            c = self._primary_child(b)
            if c is not None and self._src_name(b.name) and self._src_name(c.name):
                self.SEG_OF[b.name] = c.name
        self.HAND_DESC = {sd: [d.name for d in TB[f"{sd}Hand"].children_recursive] for sd in SIDES}
        self.surf = None
        if body and cloth and body in bpy.data.objects and cloth in bpy.data.objects:
            self.surf = Surfaces(self, bpy.data.objects[body], bpy.data.objects[cloth])

    # ---------------------------------------------------------------- skeleton helpers
    def _src_name(self, n):
        return self.END_MAP.get(n, self.BONE_MAP.get(n))

    @staticmethod
    def _primary_child(b):
        n = b.name
        kids = {c.name: c for c in b.children}
        pref = []
        if n == "Hips":
            pref = ["Spine"]
        elif n.endswith("Hand"):
            pref = [n + "Middle1"]
        elif n.startswith("Spine"):
            pref = [k for k in kids if k.startswith("Spine")] + ["Neck"]
        for k in pref:
            if k in kids:
                return kids[k]
        return b.children[0] if len(b.children) == 1 else None

    @staticmethod
    def group(n):
        if any(f in n for f in FINGERS):
            return "fingers"
        if any(k in n for k in ("Shoulder", "Arm", "Hand")):
            return "arms"
        if any(k in n for k in ("Leg", "Foot", "Toe")):
            return "legs"
        return "trunk_head"

    def source_points(self, src, empties):
        """World positions of source joints, keyed by avatar joint names."""
        P = {}
        for b in self.order:
            s = self._src_name(b.name)
            if s is None:
                continue
            if s in src.pose.bones:
                P[b.name] = (src.matrix_world @ src.pose.bones[s].matrix).translation.copy()
            elif s in empties:
                P[b.name] = empties[s].matrix_world.translation.copy()
        return P

    @staticmethod
    def refs(P):
        r = {}
        for sd in SIDES:
            r[f"{sd}_arm"] = (P[f"{sd}ForeArm"] - P[f"{sd}Arm"]).length + (P[f"{sd}Hand"] - P[f"{sd}ForeArm"]).length
            r[f"{sd}_hand"] = (P[f"{sd}HandMiddle3_end"] - P[f"{sd}Hand"]).length
        r["shoulders"] = (P["LeftArm"] - P["RightArm"]).length
        r["mean_arm"] = 0.5 * (r["Left_arm"] + r["Right_arm"])
        return r

    # ---------------------------------------------------------------- stage WD (+A)
    def fk(self, src, srest, h0, k, C=None):
        """World matrices of avatar bones in the current frame: world-delta transfer, optionally with REST alignment C."""
        sb = src.data.bones
        rest, M = self.rest, {}
        for b in self.order:
            n = b.name
            s = self.BONE_MAP.get(n)
            if s in sb:
                Qs = rot(src.matrix_world @ src.pose.bones[s].matrix)
                Gr = rot(rest[n]) if C is None else C[n] @ rot(rest[n])
                Qt = (Qs @ rot(srest[s]).inverted()) @ Gr
                if n == "Hips":
                    hp = (src.matrix_world @ src.pose.bones["Hips"].matrix).translation
                    head = rest[n].translation + (hp - h0) * k
                elif b.parent:
                    head = (M[b.parent.name] @ self.Lrel[n]).translation
                else:
                    head = rest[n].translation
                M[n] = Matrix.Translation(head) @ Qt.to_matrix().to_4x4()
            elif b.parent:
                M[n] = M[b.parent.name] @ self.Lrel[n]
            else:
                M[n] = rest[n]
        return M

    def local_pose(self, M):
        """Pose basis of every avatar bone (quaternion, translation) for world matrices M."""
        out = {}
        for b in self.order:
            n = b.name
            if b.parent:
                B = self.Lrel[n].inverted() @ M[b.parent.name].inverted() @ M[n]
            else:
                B = self.rest[n].inverted() @ M[n]
            out[n] = (B.to_quaternion(), B.to_translation())
        return out

    def rest_alignment(self, P_src_rest):
        """REST-pose corrections C_j (eq. 7) for arm, finger and leg segments."""
        P_av = {n: self.rest[n].translation.copy() for n in self.rest}
        C = {}
        for b in self.order:
            n = b.name
            if n in self.SEG_OF and self.group(n) in ("arms", "fingers", "legs"):
                c = self.SEG_OF[n]
                C[n] = (P_av[c] - P_av[n]).rotation_difference(P_src_rest[c] - P_src_rest[n])
            else:
                C[n] = Quaternion()
        return C

    # ---------------------------------------------------------------- stage C
    def apply_ik(self, M, sd, target):
        A, F, H = f"{sd}Arm", f"{sd}ForeArm", f"{sd}Hand"
        S, E, W = M[A].translation.copy(), M[F].translation.copy(), M[H].translation.copy()
        if (target - W).length < 1e-9:
            return M
        a, b = (E - S).length, (W - E).length
        E2, W2 = two_bone_ik(S, E, W, target, a, b)
        qa = (E - S).rotation_difference(E2 - S)
        M[A] = Matrix.Translation(S) @ (qa @ rot(M[A])).to_matrix().to_4x4()
        qf = (qa @ (W - E)).rotation_difference(W2 - E2)
        M[F] = Matrix.Translation(E2) @ ((qf @ qa) @ rot(M[F])).to_matrix().to_4x4()
        shift = W2 - W
        for n in [H] + self.HAND_DESC[sd]:           # hand orientation and fingers unchanged
            m = M[n].copy(); m.translation = m.translation + shift; M[n] = m
        return M

    def wrist_offsets(self, Ma, Ps, ref_s, ref_a, o_head):
        """Raw wrist offsets of contact correction for one frame (eq. 9-10)."""
        P = {n: Ma[n].translation for n in Ma}
        Ls, La = ref_s["mean_arm"], ref_a["mean_arm"]
        s_hand = 0.5 * (ref_a["Left_hand"] / ref_s["Left_hand"] + ref_a["Right_hand"] / ref_s["Right_hand"])
        s_b = La / Ls
        target = {sd: P[f"{sd}Hand"].copy() for sd in SIDES}
        # hand-hand: keep the avatar midpoint, take the source wrist vector at hand scale
        lt = [Ps[f"LeftHand{f}3_end"] for f in FINGERS] + [Ps["LeftHand"]]
        rt = [Ps[f"RightHand{f}3_end"] for f in FINGERS] + [Ps["RightHand"]]
        dhh = min((x - y).length for x in lt for y in rt) / Ls
        w_hh = smoothstep_weight(dhh, TAU_HH, 2 * TAU_HH)
        if w_hh > 0:
            mid = 0.5 * (target["Left"] + target["Right"])
            d_src = Ps["LeftHand"] - Ps["RightHand"]
            target["Left"] = target["Left"].lerp(mid + d_src * (s_hand / 2), w_hh)
            target["Right"] = target["Right"].lerp(mid - d_src * (s_hand / 2), w_hh)
        # hand near the head: fingertips relative to the shoulder midpoint, scaled by body size
        Ms = 0.5 * (Ps["LeftArm"] + Ps["RightArm"])
        Mav = 0.5 * (P["LeftArm"] + P["RightArm"])
        Fs = Ms + o_head * Ls
        for sd in SIDES:
            d = {f: (Ps[f"{sd}Hand{f}3_end"] - Fs).length / ref_s[f"{sd}_arm"] for f in FINGERS}
            dmin = min(d.values())
            w_f = smoothstep_weight(dmin, TAU_HF, 2 * TAU_HF)
            if w_f <= 0:
                continue
            acc, wsum = Vector(), 0.0
            for f in FINGERS:
                wt = math.exp(-(d[f] - dmin) / T_SOFT)
                want = Mav + (Ps[f"{sd}Hand{f}3_end"] - Ms) * s_b
                cur = P[f"{sd}Hand{f}3_end"] + (target[sd] - P[f"{sd}Hand"])
                acc += (want - cur) * wt
                wsum += wt
            target[sd] = target[sd] + (acc / wsum) * w_f
        return {sd: target[sd] - P[f"{sd}Hand"] for sd in SIDES}

    def contact_correct(self, frames_Ma, frames_Ps, ref_s, ref_a, o_head):
        offs = [self.wrist_offsets(Ma, Ps, ref_s, ref_a, o_head) for Ma, Ps in zip(frames_Ma, frames_Ps)]
        sm = {sd: gaussian_filter1d(np.array([o[sd][:] for o in offs]), SIGMA_C, axis=0, mode="nearest") for sd in SIDES}
        out = []
        for i, Ma in enumerate(frames_Ma):
            M = dict(Ma)
            for sd in SIDES:
                M = self.apply_ik(M, sd, M[f"{sd}Hand"].translation + Vector(sm[sd][i]))
            out.append(M)
        return out

    # ---------------------------------------------------------------- stage N
    def frame_shifts(self, M):
        S = self.surf
        shift, resid = {}, 0.0
        H = {sd: S.hand_world(M, sd) for sd in SIDES}
        OB = S.obstacles(M)
        for sd in SIDES:
            P = H[sd][0]
            tot = np.zeros(3)
            for OP, ON, tree in OB.values():
                v, n, _ = violation(P, tree, OP, ON)
                if v > 0:
                    tot += v * n
                    resid = max(resid, v)
            other = "Right" if sd == "Left" else "Left"
            OP, ON = H[other]
            v, n, _ = violation(P, cKDTree(OP), OP, ON)
            if v > 0:
                tot += OTHER_HAND * v * n
                resid = max(resid, v)
            shift[sd] = tot
        return shift, resid

    def solve_frame(self, M0):
        M, best = dict(M0), (None, None)
        for it in range(ITERS + 1):
            sh, r = self.frame_shifts(M)
            if best[0] is None or r < best[0]:
                best = (r, dict(M))
            if r <= 0 or it == ITERS:
                break
            for sd in SIDES:
                if np.any(sh[sd]):
                    M = self.apply_ik(M, sd, M[f"{sd}Hand"].translation + Vector(DAMP * sh[sd]))
        Mb = best[1]
        return {sd: np.array((Mb[f"{sd}Hand"].translation - M0[f"{sd}Hand"].translation)[:]) for sd in SIDES}, best[0]

    def resolve_penetration(self, frames_Mc):
        n = len(frames_Mc)
        acc = {sd: np.zeros((n, 3)) for sd in SIDES}
        cur = list(frames_Mc)
        for _ in range(ROUNDS):
            offs = {sd: np.zeros((n, 3)) for sd in SIDES}
            any_v = False
            for i, M in enumerate(cur):
                o, res = self.solve_frame(M)
                any_v |= res > 0
                for sd in SIDES:
                    offs[sd][i] = o[sd]
            if not any_v:
                break
            for sd in SIDES:
                acc[sd] += gaussian_filter1d(offs[sd], SIGMA_N, axis=0, mode="nearest")
            cur = []
            for i, M in enumerate(frames_Mc):
                M = dict(M)
                for sd in SIDES:
                    M = self.apply_ik(M, sd, M[f"{sd}Hand"].translation + Vector(acc[sd][i]))
                cur.append(M)
        return cur

    def penetration(self, M):
        """Deepest penetration (m) of each hand into the head, the torso clothing and the other hand."""
        S = self.surf
        out = {}
        H = {sd: S.hand_world(M, sd) for sd in SIDES}
        OB = S.obstacles(M)
        for sd in SIDES:
            P = H[sd][0]
            for key, (OP, ON, tree) in OB.items():
                out[(sd, key)] = violation(P, tree, OP, ON)[2]
            other = "Right" if sd == "Left" else "Left"
            out[(sd, "hand")] = violation(P, cKDTree(H[other][0]), *H[other])[2]
        return out

    # ---------------------------------------------------------------- whole clip
    def transfer(self, path, stages="WD+A+C+N", keep_all=False):
        """Import an FBX clip, transfer it and return world bone matrices per frame (trimmed).

        stages: "WD", "WD+A", "WD+A+C" or "WD+A+C+N". With keep_all=True a dict of all variants is returned.
        """
        scene = self.scene
        src, new = import_armature(path)
        try:
            empties = {o.name.split(".")[0]: o for o in new if o.type == "EMPTY"}
            a = src.animation_data.action
            f0, f1 = int(a.frame_range[0]) + 1, int(a.frame_range[1])   # file frame 1 is the T-pose
            sb = src.data.bones
            srest = {n: src.matrix_world @ sb[n].matrix_local for n in sb.keys()}
            scene.frame_set(f0)
            h0 = (src.matrix_world @ src.pose.bones["Hips"].matrix).translation.copy()
            k = self.rest["Hips"].translation.z / srest["Hips"].translation.z
            scene.frame_set(int(a.frame_range[0]))
            P_src_rest = self.source_points(src, empties)
            ref_s = self.refs(P_src_rest)
            ref_a = self.refs({n: self.rest[n].translation.copy() for n in self.rest})
            C = self.rest_alignment(P_src_rest)
            o_head = (P_src_rest["Head"] - 0.5 * (P_src_rest["LeftArm"] + P_src_rest["RightArm"])) / ref_s["mean_arm"]
            Mo, Ma, PS = [], [], []
            for f in range(f0, f1 + 1):
                scene.frame_set(f)
                Mo.append(self.fk(src, srest, h0, k))
                Ma.append(self.fk(src, srest, h0, k, C))
                PS.append(self.source_points(src, empties))
        finally:
            for o in new:
                bpy.data.objects.remove(o, do_unlink=True)
        # trim T-pose and glitch frames at the edges (on the world-delta result)
        lq = [{n: q for n, (q, _) in self.local_pose(M).items()} for M in Mo]
        step = lambda i: sum(lq[i][n].rotation_difference(lq[i + 1][n]).angle for n in lq[i])
        lo, hi = 0, len(Mo)
        while hi - lo > 2 and step(lo) > JUMP:
            lo += 1
        while hi - lo > 2 and step(hi - 2) > JUMP:
            hi -= 1
        Mo, Ma, PS = Mo[lo:hi], Ma[lo:hi], PS[lo:hi]
        out = {"WD": Mo, "WD+A": Ma}
        if "C" in stages or keep_all:
            out["WD+A+C"] = self.contact_correct(Ma, PS, ref_s, ref_a, o_head)
        if ("N" in stages or keep_all) and self.surf is not None:
            out["WD+A+C+N"] = self.resolve_penetration(out["WD+A+C"])
        out["_source_points"] = PS
        out["_refs"] = (ref_s, ref_a)
        out["_o_head"] = o_head
        return out if keep_all else out[stages]


def violation(Q, tree, OP, ON):
    """Largest clearance violation (eq. 11), the obstacle normal there and the deepest penetration, for points Q."""
    d, idx = tree.query(Q, distance_upper_bound=RADIUS)
    ok = np.isfinite(d)
    if not ok.any():
        return 0.0, None, 0.0
    q, c, n = Q[ok], OP[idx[ok]], ON[idx[ok]]
    s = ((q - c) * n).sum(1)                 # signed distance along the obstacle normal
    v = DELTA - s
    k = int(np.argmax(v))
    return float(v[k]), n[k], float(max(0.0, -s.min()))


class Skinned:
    """Surface samples deformed by linear blend skinning, as the avatar's armature modifier deforms them."""

    def __init__(self, rest, obj, idx):
        names = {g.index: g.name for g in obj.vertex_groups}
        W = npm(obj.matrix_world)
        self.rest = rest
        self.co = np.array([W @ np.r_[obj.data.vertices[i].co[:], 1.0] for i in idx])[:, :3]
        nrm = np.array([W[:3, :3] @ np.array(obj.data.vertices[i].normal[:]) for i in idx])
        self.nrm = nrm / (np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12)
        infl = []
        for i in idx:
            g = [(names[x.group], x.weight) for x in obj.data.vertices[i].groups if names.get(x.group) in rest and x.weight > 0]
            tot = sum(w for _, w in g) or 1.0
            infl.append([(b, w / tot) for b, w in g])
        self.bones = sorted({b for g in infl for b, _ in g})
        bi = {b: k for k, b in enumerate(self.bones)}
        K = max(len(g) for g in infl)
        self.ix = np.zeros((len(idx), K), int)
        self.w = np.zeros((len(idx), K))
        for r, g in enumerate(infl):
            for c, (b, w) in enumerate(g):
                self.ix[r, c], self.w[r, c] = bi[b], w
        self.rest_inv = np.array([np.linalg.inv(npm(rest[b])) for b in self.bones])

    def pose(self, M):
        T = np.array([npm(M[b]) for b in self.bones]) @ self.rest_inv          # (B, 4, 4) skinning matrices
        A = np.einsum("nk,nkij->nij", self.w, T[self.ix])                       # blended matrix per point
        P = np.einsum("nij,nj->ni", A[:, :3, :3], self.co) + A[:, :3, 3]
        N = np.einsum("nij,nj->ni", A[:, :3, :3], self.nrm)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
        return P, N


class Surfaces:
    """Surface samples of the avatar: hands, head skin and torso clothing (Section 3.5)."""

    def __init__(self, P, body, cloth):
        self.rest = P.rest

        def dom(o):
            names = {g.index: g.name for g in o.vertex_groups}
            return [names.get(max(v.groups, key=lambda g: g.weight).group) if v.groups else None for v in o.data.vertices]

        db, dc = dom(body), dom(cloth)
        # hands: every second skin vertex dominated by a hand or finger bone
        self.hands = {sd: Skinned(self.rest, body, [i for i, d in enumerate(db) if d and d.startswith(f"{sd}Hand") and i % 2 == 0])
                      for sd in SIDES}
        # head skin
        self.head = Skinned(self.rest, body, [i for i, d in enumerate(db) if d == "Head"])
        # torso clothing: vertices dominated by a spine bone, without the collar opening; the garment is
        # double-layered (coincident vertices with opposite normals), so one point is kept per position
        Wc = npm(cloth.matrix_world)
        co_c = np.array([Wc @ np.r_[v.co[:], 1.0] for v in cloth.data.vertices])[:, :3]
        neck = npm(self.rest["Neck"])[:3, 3]
        ci = [i for i, d in enumerate(dc) if d in ("Spine", "Spine1", "Spine2") and np.linalg.norm(co_c[i] - neck) >= COLLAR_R]
        _, first = np.unique(np.round(co_c[ci] / 1e-4).astype(np.int64), axis=0, return_index=True)
        self.cloth = Skinned(self.rest, cloth, [ci[k] for k in sorted(first)])
        self.cloth_axis = ("Hips", "Neck")

    def obstacles(self, M):
        """World points and normals of head skin and torso clothing (normals away from the torso axis)."""
        hp, hn = self.head.pose(M)
        cp, cn = self.cloth.pose(M)
        a, b = npm(M["Hips"])[:3, 3], npm(M["Neck"])[:3, 3]
        u = (b - a) / np.linalg.norm(b - a)
        out = cp - (a + np.outer((cp - a) @ u, u))
        cn = cn.copy()
        cn[(cn * out).sum(1) < 0] *= -1
        return {"head": (hp, hn, cKDTree(hp)), "torso": (cp, cn, cKDTree(cp))}

    def hand_world(self, M, sd):
        return self.hands[sd].pose(M)
