# Model-based object locator for perception steering (eval/run_percept_steering.py --detector owlv2 / --depth da2).
# Same locate() contract as the colour locator of the driver; nothing is trained.
#   detector  color   threshold on the object's known colour, largest connected component, median pixel
#             owlv2   OWLv2 (google/owlv2-base-patch16-ensemble) box from a text prompt, refined to the object's
#                     silhouette by box-prompted SAM (facebook/sam-vit-base)
#   depth     plane   ray through the detection intersected with the object's resting height on the table
#             da2     Depth-Anything-V2 metric depth at the detection, rescaled with the table plane as anchor
#   cameras   wrist   tcp pose x calibrated mount (assets/wrist_camera/wrist_cameras.json)
#             third   fixed third-view camera (pose and intrinsics from the sensor parameters)
#   The last estimate of a target is kept while it is out of view.
#     loc = ObjectLocator('widowxai_wristcam', 'StackCube-v1', detector='owlv2', depth='plane')
#     est = loc.locate(obs, 'cubeA')      # {'pos': xyz or None, 'source': 'wrist'|'third'|'memory'|'none', ...}
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CALIB = REPO / 'assets/wrist_camera/wrist_cameras.json'

# steerable targets per task: colour rule, half size (m; height above the table of the centre), shape, prompt
TARGETS = {
    'PlaceSphere-v1': {'sphere': dict(color='blue', half=0.02, shape='sphere', prompt='a small blue ball')},
    'StackCube-v1': {'cubeA': dict(color='red', half=0.02, shape='cube', prompt='a small red cube'),
                     'cubeB': dict(color='green', half=0.02, shape='cube', prompt='a small green cube')},
    'PickCube-v1': {'cube': dict(color='red', half=0.02, shape='cube', prompt='a small red cube')},
    'PushCube-v1': {'cube': dict(color='blue', half=0.02, shape='cube', prompt='a small blue cube')},
    'PullCube-v1': {'cube': dict(color='blue', half=0.02, shape='cube', prompt='a small blue cube')},
    'LiftPegUpright-v1': {'peg': dict(color='redblue', half=0.025, shape='peg', prompt='a red and blue peg')},
}
# how the gripper interacts with the target: 'grasp' = tcp over the object centre while the gripper is open
# (then over the place target while closed); 'push' = tcp at the contact point behind the object w.r.t. the
# push direction `dir` (world xy), gripper state ignored, and once in contact only the lateral offset is servoed
INTERACTIONS = {
    'PlaceSphere-v1': dict(grasp='sphere', place=None, mode='grasp'),
    'StackCube-v1': dict(grasp='cubeA', place='cubeB', mode='grasp'),
    'PickCube-v1': dict(grasp='cube', place=None, mode='grasp'),
    'LiftPegUpright-v1': dict(grasp='peg', place=None, mode='line'),   # servo across the peg axis only
    'PushCube-v1': dict(grasp='cube', place=None, mode='push', dir=(1.0, 0.0), standoff=0.01),
    'PullCube-v1': dict(grasp='cube', place=None, mode='push', dir=(-1.0, 0.0), standoff=0.01),
}
TABLE_Z = 0.0          # table surface in the world frame (objects rest at z = half size)
MIN_PIXELS = 12        # smaller detections are ignored (noise)


def interaction_point(task: str, target: str, obj_pos: np.ndarray) -> np.ndarray:
    """Where the tcp should go for this target: the object centre, or for push tasks the contact point
    behind the object (half size + standoff against the push direction)."""
    spec = INTERACTIONS[task]
    p = np.asarray(obj_pos, float).copy()
    if spec['mode'] == 'push' and target == spec['grasp']:
        d = np.asarray(spec['dir'], float)
        d = d / np.linalg.norm(d)
        p[:2] -= d * (TARGETS[task][target]['half'] + spec['standoff'])
    return p


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def color_mask(rgb: np.ndarray, color: str) -> np.ndarray:
    r, g, b = [rgb[..., i].astype(np.int32) for i in range(3)]
    if color == 'red':
        return (r > 90) & (r > 2 * g) & (r > 2 * b)
    if color == 'green':
        return (g > 80) & (g > 1.6 * r) & (g > 1.6 * b)
    if color == 'blue':
        return (b > 60) & (b > 1.8 * r) & (b > 1.3 * g)
    if color == 'redblue':      # two-colour peg: both halves
        return color_mask(rgb, 'red') | color_mask(rgb, 'blue')
    raise ValueError(color)


def largest_component(mask: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n <= 1:
        return mask
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    return lab == (1 + int(np.argmax(sizes)))


class Camera:
    """Pinhole camera (OpenCV convention: x right, y down, z forward) with pose T_wc (camera -> world)."""

    def __init__(self, K: np.ndarray, T_wc: np.ndarray):
        self.K = np.asarray(K, float).reshape(3, 3)
        self.Kinv = np.linalg.inv(self.K)
        T = np.asarray(T_wc, float).reshape(4, 4)
        self.R, self.o = T[:3, :3], T[:3, 3]

    def ray(self, u: float, v: float) -> np.ndarray:
        """World direction of the pixel ray, scaled so that its camera z component is 1."""
        return self.R @ (self.Kinv @ np.array([u, v, 1.0]))

    def rays(self, h: int, w: int) -> np.ndarray:
        v, u = np.mgrid[0:h, 0:w]
        pix = np.stack([u + 0.5, v + 0.5, np.ones_like(u, dtype=float)], -1).reshape(-1, 3)
        return (pix @ self.Kinv.T @ self.R.T).reshape(h, w, 3)

    def plane_hit(self, d: np.ndarray, z: float) -> Optional[float]:
        """lam with o + lam*d on the plane z; None when the ray does not go down to it."""
        if d[2] > -1e-6:
            return None
        lam = (z - self.o[2]) / d[2]
        return float(lam) if lam > 0 else None


class ObjectLocator:
    def __init__(self, robot_uid: str, task: str, detector: str = 'color', depth: str = 'plane',
                 cams=('wrist', 'third'), device: str = 'cuda:0', owl_threshold: float = 0.08, calib=CALIB,
                 cube_model: str = 'topface', sam: bool = True):
        if detector not in ('color', 'owlv2') or depth not in ('plane', 'da2'):
            raise ValueError(f'detector {detector} / depth {depth}')
        self.robot = robot_uid.split('_')[0]
        self.task, self.detector, self.depth, self.cams, self.device = task, detector, depth, tuple(cams), device
        self.cube_model, self.use_sam, self.last_face = cube_model, sam, None
        self._sam = self._sam_proc = None
        self.targets = TARGETS[task]
        c = json.load(open(calib))[self.robot]
        self.K_wrist = np.asarray(c['intrinsic_cv'], float)
        self.T_tcp_cam = np.asarray(c['T_tcp_cam_cv'], float)
        self.owl_threshold = owl_threshold
        self._owl = self._owl_proc = self._da = self._da_proc = None
        self.memory: Dict[str, np.ndarray] = {}
        self.calls = 0
        self._depth_cache: Dict[str, np.ndarray] = {}

    def reset(self):
        self.memory.clear()
        self._depth_cache.clear()

    # ----- views ---------------------------------------------------------------------------
    def views(self, obs):
        tcp = np.asarray(obs['extra']['tcp_pose'], float).reshape(-1)
        T_wt = np.eye(4)
        T_wt[:3, :3] = quat_wxyz_to_matrix(tcp[3:7])
        T_wt[:3, 3] = tcp[:3]
        out = []
        for name in self.cams:
            if name == 'wrist':
                rgb = np.asarray(obs['sensor_data']['hand_camera']['rgb'], np.uint8)
                if rgb.ndim == 4:
                    rgb = rgb[0]
                out.append((name, rgb, Camera(self.K_wrist, T_wt @ self.T_tcp_cam)))
            else:
                rgb = np.asarray(obs['sensor_data']['third_view_camera']['rgb'], np.uint8)
                if rgb.ndim == 4:
                    rgb = rgb[0]
                sp = obs['sensor_param']['third_view_camera']
                E = np.asarray(sp['extrinsic_cv'], float).reshape(-1)
                E = E.reshape(3, 4) if E.size == 12 else E.reshape(4, 4)[:3]
                T_cw = np.vstack([E, [0, 0, 0, 1]])
                K = np.asarray(sp['intrinsic_cv'], float).reshape(-1)[-9:]
                out.append((name, rgb, Camera(K, np.linalg.inv(T_cw))))
        return out

    # ----- detection -----------------------------------------------------------------------
    def _detect(self, rgb: np.ndarray, spec: dict):
        """-> (u, v, mask, score) of the target in this image or None."""
        if self.detector == 'color':
            mask = color_mask(rgb, spec['color'])
            if mask.sum() < MIN_PIXELS:
                return None
            mask = largest_component(mask)
            if mask.sum() < MIN_PIXELS:
                return None
            vs, us = np.nonzero(mask)
            return float(np.median(us)) + 0.5, float(np.median(vs)) + 0.5, mask, 1.0
        import torch
        if self._owl is None:
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
            self._owl_proc = Owlv2Processor.from_pretrained('google/owlv2-base-patch16-ensemble')
            self._owl = Owlv2ForObjectDetection.from_pretrained('google/owlv2-base-patch16-ensemble').eval().to(self.device)
        h, w = rgb.shape[:2]
        inputs = self._owl_proc(text=[[spec['prompt']]], images=rgb, return_tensors='pt').to(self.device)
        with torch.no_grad():
            out = self._owl(**inputs)
        side = max(h, w)   # OWLv2 pads to a square; boxes are relative to the padded image
        res = self._owl_proc.post_process_object_detection(out, threshold=self.owl_threshold,
                                                           target_sizes=torch.tensor([[side, side]]))[0]
        if len(res['scores']) == 0:
            return None
        i = int(torch.argmax(res['scores']))
        x0, y0, x1, y1 = [float(v) for v in res['boxes'][i]]
        x0, x1 = np.clip([x0, x1], 0, w)
        y0, y1 = np.clip([y0, y1], 0, h)
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        mask = np.zeros((h, w), bool)
        mask[int(y0):int(np.ceil(y1)), int(x0):int(np.ceil(x1))] = True
        score = float(res['scores'][i])
        if self.use_sam:
            # box-prompted SAM (facebook/sam-vit-base) turns the box into the object's silhouette
            try:
                if self._sam is None:
                    from transformers import SamModel, SamProcessor
                    self._sam_proc = SamProcessor.from_pretrained('facebook/sam-vit-base')
                    self._sam = SamModel.from_pretrained('facebook/sam-vit-base').eval().to(self.device)
                inp = self._sam_proc(images=rgb, input_boxes=[[[x0, y0, x1, y1]]], return_tensors='pt').to(self.device)
                with torch.no_grad():
                    so = self._sam(**inp, multimask_output=False)
                m = self._sam_proc.image_processor.post_process_masks(so.pred_masks.cpu(), inp['original_sizes'].cpu(),
                                                                     inp['reshaped_input_sizes'].cpu())[0][0, 0].numpy()
                m = m & mask
                if m.sum() >= MIN_PIXELS:
                    mask = largest_component(m)
                    vs, us = np.nonzero(mask)
                    return float(np.median(us)) + 0.5, float(np.median(vs)) + 0.5, mask, score
            except torch.cuda.OutOfMemoryError:
                # a shared GPU is full: fail the worker so the driver retries the pair, instead of silently
                # finishing it with boxes, which changes the result
                raise
            except Exception as e:   # weights missing etc.: keep the box
                self.use_sam = False
                print(f'object_locator: SAM unavailable ({e}); using boxes', flush=True)
        return 0.5 * (x0 + x1), 0.5 * (y0 + y1), mask, score

    # ----- depth ---------------------------------------------------------------------------
    def _depth_map(self, name: str, rgb: np.ndarray) -> np.ndarray:
        key = f'{name}:{self.calls}'
        if key in self._depth_cache:
            return self._depth_cache[key]
        import torch
        if self._da is None:
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            m = 'depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf'
            self._da_proc = AutoImageProcessor.from_pretrained(m)
            self._da = AutoModelForDepthEstimation.from_pretrained(m).eval().to(self.device)
        inputs = self._da_proc(images=rgb, return_tensors='pt').to(self.device)
        with torch.no_grad():
            d = self._da(**inputs).predicted_depth
        d = torch.nn.functional.interpolate(d[None], size=rgb.shape[:2], mode='bilinear', align_corners=False)[0, 0]
        d = d.float().cpu().numpy()
        self._depth_cache = {key: d}
        return d

    def _lift(self, name: str, rgb: np.ndarray, cam: Camera, det, spec: dict):
        """Detection (u, v, mask) -> world position of the object centre, plus diagnostics."""
        u, v, mask, _ = det
        half, shape = spec['half'], spec['shape']
        d = cam.ray(u, v)
        n = d / np.linalg.norm(d)
        if self.depth == 'plane':
            if shape == 'sphere':
                # a sphere's silhouette is centred on its centre, which rests at z = radius
                lam = cam.plane_hit(d, half)
                return (None, {}) if lam is None else (cam.o + lam * d, dict(z_hit=half))
            # cube resting on the table (centre at z = half, top face at z = 2*half)
            vs, us = np.nonzero(mask)
            if shape == 'cube' and self.cube_model == 'topface':
                # the top face is the brightest, uniformly lit part of the silhouette (lit from above); its
                # centroid ray meets the plane z = 2*half at the cube centre's xy
                b = rgb[mask].astype(np.int32).sum(1)
                p5, p95 = np.percentile(b, [5, 95])
                face = np.zeros_like(mask)
                face[vs, us] = b >= p95 - 0.12 * (p95 - p5)
                face = largest_component(face)
                if face.sum() >= 8:
                    fv, fu = np.nonzero(face)
                    d_f = cam.ray(float(np.median(fu)) + 0.5, float(np.median(fv)) + 0.5)
                    lam = cam.plane_hit(d_f, 2 * half)
                    self.last_face = face
                    if lam is not None:
                        p = cam.o + lam * d_f
                        p[2] = half            # centre height
                        return p, dict(z_hit=2 * half, model='topface', n_face=int(face.sum()))
            if shape == 'cube' and self.cube_model == 'corners' and abs(n[2]) < 0.8:
                # oblique view: lowest silhouette pixel = nearest bottom corner (z = 0), highest = farthest top
                # corner (z = 2*half); antipodal corners, midpoint = centre
                i_lo, i_hi = int(np.argmax(vs)), int(np.argmin(vs))
                d_lo = cam.ray(us[i_lo] + 0.5, vs[i_lo] + 0.5)
                d_hi = cam.ray(us[i_hi] + 0.5, vs[i_hi] + 0.5)
                lam_lo, lam_hi = cam.plane_hit(d_lo, TABLE_Z), cam.plane_hit(d_hi, 2 * half)
                if lam_lo is not None and lam_hi is not None:
                    return 0.5 * ((cam.o + lam_lo * d_lo) + (cam.o + lam_hi * d_hi)), dict(model='corners')
            # fallback: silhouette centroid between the top face (steep view) and the centre (side view)
            z_hit = half + half * abs(n[2])
            lam = cam.plane_hit(d, z_hit)
            if lam is None:
                return None, {}
            centre = cam.o + lam * d
            if shape != 'peg':
                return centre, dict(z_hit=z_hit, model='centroid')
            # elongated object: also its long axis (world xy) = principal axis of the silhouette projected on
            # the plane z = z_hit; the steering servoes only across this axis (mode 'line')
            sel = np.random.default_rng(0).choice(len(us), size=min(400, len(us)), replace=False)
            pix = np.stack([us[sel] + 0.5, vs[sel] + 0.5, np.ones(len(sel))], -1)
            D = pix @ cam.Kinv.T @ cam.R.T
            ok = D[:, 2] < -1e-6
            lam_s = (z_hit - cam.o[2]) / np.where(ok, D[:, 2], -1.0)
            pts = (cam.o[None, :2] + lam_s[:, None] * D[:, :2])[ok & (lam_s > 0)]
            axis = None
            if len(pts) >= 10:
                P = pts - pts.mean(0)
                w, V = np.linalg.eigh(P.T @ P)
                axis = V[:, int(np.argmax(w))]
            return centre, dict(z_hit=z_hit, model='peg', axis=None if axis is None else axis.round(4).tolist())
        D = self._depth_map(name, rgb)
        h, w = D.shape
        rays = cam.rays(h, w)
        rz = rays[..., 2]
        with np.errstate(divide='ignore', invalid='ignore'):
            lam_plane = (TABLE_Z - cam.o[2]) / rz
        table = (rz < -1e-3) & (lam_plane > 0.03) & (lam_plane < 1.5) & ~mask & np.isfinite(lam_plane)
        if table.sum() < 50:
            return None, {}
        scale = float(np.median(lam_plane[table]) / max(np.median(D[table]), 1e-6))
        # object depth: median over the central part of the mask (the near surface)
        vs, us = np.nonzero(mask)
        core = (np.abs(us - u) <= max(2, 0.35 * (us.max() - us.min() + 1))) & (np.abs(vs - v) <= max(2, 0.35 * (vs.max() - vs.min() + 1)))
        z_cam = scale * float(np.median(D[vs[core], us[core]]))
        surface = cam.o + z_cam * d
        return surface + half * n, dict(scale=scale, z_cam=z_cam)

    # ----- api -----------------------------------------------------------------------------
    def locate(self, obs, target: str, near: float = 0.10) -> dict:
        """Estimate of the target's centre: the wrist camera when the object is within `near` of the tcp and well
        inside its image (the precise, close-up view), otherwise the fixed third-view camera, otherwise the
        wrist estimate, otherwise the memory of the last estimate."""
        self.calls += 1
        spec = self.targets[target]
        tcp = np.asarray(obs['extra']['tcp_pose'], float).reshape(-1)[:3]
        cands = {}
        for name, rgb, cam in self.views(obs):
            det = self._detect(rgb, spec)
            if det is None:
                continue
            pos, extra = self._lift(name, rgb, cam, det, spec)
            if pos is None:
                continue
            m = det[2]
            border = bool(m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any())   # object cut by the image edge
            cands[name] = dict(pos=pos, source=name, px=(round(det[0], 1), round(det[1], 1)), n_px=int(m.sum()),
                               score=round(det[3], 3), border=border, **extra)
        pick = None
        w = cands.get('wrist')
        if w is not None and w['n_px'] >= 40 and np.linalg.norm((w['pos'] - tcp)[:2]) < near \
                and not (w['border'] and spec['shape'] != 'peg' and 'third' in cands):
            pick = w
        elif 'third' in cands:
            pick = cands['third']
        elif 'wrist' in cands:
            pick = cands['wrist']
        if pick is not None:
            self.memory[target] = pick['pos']
            return pick
        if target in self.memory:
            return dict(pos=self.memory[target], source='memory')
        return dict(pos=None, source='none')


def gripper_holding(state_now: float, state_open: float, closed_cmd: bool, lo: float = 0.12, hi: float = 0.85) -> bool:
    """Grasp flag without privileged information: the policy has commanded the gripper closed and the measured
    normalised opening settled strictly between open and fully closed (something is between the fingers)."""
    if not closed_cmd:
        return False
    closed = 1.0 - round(state_open)
    span = abs(closed - state_open)
    if span < 1e-3:
        return False
    frac = abs(state_now - state_open) / span
    return lo < frac < hi
