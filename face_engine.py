"""
face_engine.py — Complete InsightFace `buffalo_l` Neural Pipeline via ONNX Runtime
                 (RetinaFace / SCRFD-10G `det_10g.onnx` + 512-D ArcFace ResNet-50 `w600k_r50.onnx`)

Uses the official InsightFace `buffalo_l` models directly via ONNX Runtime
(zero C++ build tools needed on Windows, automatic CUDA / DirectML / CPU support):
  - Face Detector : InsightFace RetinaFace / SCRFD-10G (`det_10g.onnx`, 5-point landmarks)
  - Face Embedder : InsightFace ArcFace ResNet-50 (`w600k_r50.onnx`, 512-D L2-normalized)

Advanced Features:
  - Standard InsightFace 112x112 5-point similarity alignment
  - Anatomical face geometry filter + frontal straight-pose scoring (yaw + roll)
  - Small-face ROI bicubic upscaling & landmark refinement (< 112px faces)
  - Quality scoring (frontal pose + detection confidence + face size + Laplacian sharpness)
  - TRUE batched ONNX inference (`embed_aligned_batch`) for super-fast indexing & TTA
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import os
import threading
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

log = logging.getLogger("entface.engine")

RETINAFACE_FILENAME = "det_10g.onnx"
ARCFACE_FILENAME = "w600k_r50.onnx"
EMBEDDING_DIM = 512

RETINAFACE_URLS = [
    "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/det_10g.onnx",
    "https://huggingface.co/lithiumice/insightface/resolve/main/models/buffalo_l/det_10g.onnx",
]
ARCFACE_URLS = [
    "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
    "https://huggingface.co/lithiumice/insightface/resolve/main/models/buffalo_l/w600k_r50.onnx",
]

# Standard InsightFace / ArcFace 112x112 5-point reference landmarks
_ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],  # left eye
        [73.5318, 51.5014],  # right eye
        [56.0252, 71.7366],  # nose tip
        [41.5493, 92.3655],  # left mouth corner
        [70.7299, 92.2041],  # right mouth corner
    ],
    dtype=np.float32,
)

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_INIT_LOCK = threading.Lock()
_SHARED_ARC_SESSION: ort.InferenceSession | None = None
_SHARED_ARC_INPUT: str = ""
_SHARED_ARC_PROVIDER: str = "CPUExecutionProvider"
_SHARED_DET_SESSION: ort.InferenceSession | None = None
_SHARED_DET_INPUT: str = ""
_ANCHOR_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


@dataclass
class DetectedFace:
    bbox: np.ndarray
    normed_embedding: np.ndarray
    det_score: float = 1.0
    sharpness: float = 100.0
    frontal_score: float = 1.0
    quality: float = 1.0


def _download_model(urls: list[str], dest: Path, min_bytes: int = 10_000) -> Path:
    if dest.exists() and dest.stat().st_size > min_bytes:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    last_err: Exception | None = None
    for url in urls:
        try:
            log.info("Downloading %s from %s ...", dest.name, url)
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=240) as resp:
                data = resp.read()
            if len(data) < min_bytes:
                raise RuntimeError(f"Downloaded file too small ({len(data)} bytes)")
            tmp.write_bytes(data)
            os.replace(tmp, dest)
            log.info("Saved %s (%.2f MB)", dest.name, len(data) / 1024 / 1024)
            return dest
        except Exception as exc:
            last_err = exc
            tmp.unlink(missing_ok=True)
    raise RuntimeError(f"Failed to download {dest.name}: {last_err}")


def _make_ort_session(model_path: Path) -> tuple[ort.InferenceSession, str, str]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = max(1, os.cpu_count() or 4)
    opts.inter_op_num_threads = 2
    opts.log_severity_level = 3

    avail = ort.get_available_providers()
    preferred = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider") if p in avail]
    if not preferred:
        preferred = ["CPUExecutionProvider"]

    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=preferred)
    return sess, sess.get_inputs()[0].name, sess.get_providers()[0]


def _get_shared_retinaface_session(models_dir: Path) -> tuple[ort.InferenceSession, str]:
    global _SHARED_DET_SESSION, _SHARED_DET_INPUT
    if _SHARED_DET_SESSION is not None:
        return _SHARED_DET_SESSION, _SHARED_DET_INPUT
    with _INIT_LOCK:
        if _SHARED_DET_SESSION is not None:
            return _SHARED_DET_SESSION, _SHARED_DET_INPUT
        det_path = _download_model(RETINAFACE_URLS, models_dir / RETINAFACE_FILENAME, min_bytes=5_000_000)
        sess, inp_name, provider = _make_ort_session(det_path)
        _SHARED_DET_SESSION = sess
        _SHARED_DET_INPUT = inp_name
        log.info("Loaded InsightFace RetinaFace/SCRFD-10G (%s) on %s", RETINAFACE_FILENAME, provider)
        return _SHARED_DET_SESSION, _SHARED_DET_INPUT


def _get_shared_arcface_session(models_dir: Path) -> tuple[ort.InferenceSession, str, str]:
    global _SHARED_ARC_SESSION, _SHARED_ARC_INPUT, _SHARED_ARC_PROVIDER
    if _SHARED_ARC_SESSION is not None:
        return _SHARED_ARC_SESSION, _SHARED_ARC_INPUT, _SHARED_ARC_PROVIDER
    with _INIT_LOCK:
        if _SHARED_ARC_SESSION is not None:
            return _SHARED_ARC_SESSION, _SHARED_ARC_INPUT, _SHARED_ARC_PROVIDER
        arc_path = _download_model(ARCFACE_URLS, models_dir / ARCFACE_FILENAME, min_bytes=50_000_000)
        sess, inp_name, provider = _make_ort_session(arc_path)
        _SHARED_ARC_SESSION = sess
        _SHARED_ARC_INPUT = inp_name
        _SHARED_ARC_PROVIDER = provider
        log.info("Loaded InsightFace 512-D ArcFace ResNet-50 (%s) on %s", ARCFACE_FILENAME, provider)
        return _SHARED_ARC_SESSION, _SHARED_ARC_INPUT, _SHARED_ARC_PROVIDER


def _l2_normalize_batch(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def _nms(dets: np.ndarray, thresh: float = 0.4) -> list[int]:
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1.0) * (y2 - y1 + 1.0)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1.0)
        h = np.maximum(0.0, yy2 - yy1 + 1.0)
        inter = w * h
        ovr = inter / np.maximum(1e-6, areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


def _get_anchor_centers(height: int, width: int, stride: int, num_anchors: int = 2) -> np.ndarray:
    key = (height, width, stride)
    cached = _ANCHOR_CACHE.get(key)
    if cached is not None:
        return cached
    centers = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
    centers = (centers * stride).reshape((-1, 2))
    if num_anchors > 1:
        centers = np.stack([centers] * num_anchors, axis=1).reshape((-1, 2))
    _ANCHOR_CACHE[key] = centers
    return centers


def _detect_retinaface(
    session: ort.InferenceSession,
    input_name: str,
    bgr: np.ndarray,
    input_size: int = 640,
    score_threshold: float = 0.50,
    nms_threshold: float = 0.40,
) -> np.ndarray:
    """
    Runs InsightFace RetinaFace/SCRFD-10G (`det_10g.onnx`) on a BGR image.
    Returns an (N, 15) float32 array:
      [x, y, w, h, le_x, le_y, re_x, re_y, n_x, n_y, lm_x, lm_y, rm_x, rm_y, score]
    """
    h, w = bgr.shape[:2]
    if h < 16 or w < 16:
        return np.empty((0, 15), dtype=np.float32)

    im_ratio = float(h) / float(w)
    if im_ratio > 1.0:
        new_h = input_size
        new_w = max(1, int(new_h / im_ratio))
    else:
        new_w = input_size
        new_h = max(1, int(new_w * im_ratio))
    det_scale = float(new_h) / float(h)

    resized = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    det_img = np.zeros((input_size, input_size, 3), dtype=np.uint8)
    det_img[:new_h, :new_w, :] = resized

    blob = cv2.dnn.blobFromImage(
        det_img, 1.0 / 128.0, (input_size, input_size), (127.5, 127.5, 127.5), swapRB=True
    )
    net_outs = session.run(None, {input_name: blob})

    fmc = 3
    strides = (8, 16, 32)
    scores_list: list[np.ndarray] = []
    bboxes_list: list[np.ndarray] = []
    kpss_list: list[np.ndarray] = []

    for idx, stride in enumerate(strides):
        scores = net_outs[idx].reshape(-1)
        bbox_preds = net_outs[idx + fmc].reshape(-1, 4) * stride
        kps_preds = net_outs[idx + fmc * 2].reshape(-1, 10) * stride

        fh, fw = input_size // stride, input_size // stride
        anchors = _get_anchor_centers(fh, fw, stride, num_anchors=2)

        pos_inds = np.where(scores >= score_threshold)[0]
        if pos_inds.size == 0:
            continue

        pos_anchors = anchors[pos_inds]
        pos_bbox = bbox_preds[pos_inds]
        x1 = pos_anchors[:, 0] - pos_bbox[:, 0]
        y1 = pos_anchors[:, 1] - pos_bbox[:, 1]
        x2 = pos_anchors[:, 0] + pos_bbox[:, 2]
        y2 = pos_anchors[:, 1] + pos_bbox[:, 3]
        bboxes = np.stack([x1, y1, x2, y2], axis=-1)

        pos_kps = kps_preds[pos_inds]
        kps = np.empty_like(pos_kps)
        for k in range(0, 10, 2):
            kps[:, k] = pos_anchors[:, 0] + pos_kps[:, k]
            kps[:, k + 1] = pos_anchors[:, 1] + pos_kps[:, k + 1]

        scores_list.append(scores[pos_inds])
        bboxes_list.append(bboxes)
        kpss_list.append(kps)

    if not scores_list:
        return np.empty((0, 15), dtype=np.float32)

    all_scores = np.concatenate(scores_list, axis=0)
    all_bboxes = np.concatenate(bboxes_list, axis=0) / det_scale
    all_kps = np.concatenate(kpss_list, axis=0) / det_scale

    pre_det = np.hstack((all_bboxes, all_scores[:, None])).astype(np.float32)
    keep = _nms(pre_det, thresh=nms_threshold)
    if not keep:
        return np.empty((0, 15), dtype=np.float32)

    rows = np.empty((len(keep), 15), dtype=np.float32)
    for out_i, k_idx in enumerate(keep):
        x1, y1, x2, y2 = all_bboxes[k_idx]
        rows[out_i, 0] = x1
        rows[out_i, 1] = y1
        rows[out_i, 2] = max(1.0, x2 - x1)
        rows[out_i, 3] = max(1.0, y2 - y1)
        rows[out_i, 4:14] = all_kps[k_idx]
        rows[out_i, 14] = all_scores[k_idx]
    return rows


def _valid_face_geometry(row: np.ndarray) -> bool:
    """Reject anatomically impossible false-positive detections before embedding."""
    fw, fh = float(row[2]), float(row[3])
    if fw <= 0 or fh <= 0:
        return False
    aspect = fh / fw
    if aspect < 0.55 or aspect > 2.4:
        return False
    le_x, le_y = float(row[4]), float(row[5])
    re_x, re_y = float(row[6]), float(row[7])
    nose_y = float(row[9])
    ml_y, mr_y = float(row[11]), float(row[13])

    eye_dist = float(np.hypot(re_x - le_x, re_y - le_y))
    if eye_dist < fw * 0.12 or eye_dist > fw * 0.85:
        return False
    eye_y = 0.5 * (le_y + re_y)
    mouth_y = 0.5 * (ml_y + mr_y)
    if mouth_y <= eye_y + fh * 0.08:
        return False
    if nose_y < eye_y - fh * 0.10 or nose_y > mouth_y + fh * 0.10:
        return False
    return True


def _align_face_112(bgr: np.ndarray, row: np.ndarray) -> np.ndarray | None:
    """Warp BGR image to standard 112x112 ArcFace aligned crop using 5 landmarks."""
    if not _valid_face_geometry(row):
        return None
    pts = np.array(
        [
            [row[4], row[5]],
            [row[6], row[7]],
            [row[8], row[9]],
            [row[10], row[11]],
            [row[12], row[13]],
        ],
        dtype=np.float32,
    )
    M, _ = cv2.estimateAffinePartial2D(pts, _ARCFACE_DST, method=cv2.RANSAC, ransacReprojThreshold=100.0)
    if M is None:
        return None
    return cv2.warpAffine(bgr, M, (112, 112), flags=cv2.INTER_CUBIC, borderValue=0.0)


def _frontal_pose_score(row: np.ndarray) -> float:
    """
    Computes how straight/frontal a face is in [0.0, 1.0] from 5 landmarks.
    1.0 = straight-on upright frontal face; <0.40 = steep side profile or heavy tilt.
    """
    le_x, le_y = float(row[4]), float(row[5])
    re_x, re_y = float(row[6]), float(row[7])
    nose_x = float(row[8])
    ml_x, mr_x = float(row[10]), float(row[12])

    eye_dx = re_x - le_x
    eye_dy = re_y - le_y
    eye_dist = float(np.hypot(eye_dx, eye_dy))
    if eye_dist < 1.0:
        return 0.0

    eye_mid_x = 0.5 * (le_x + re_x)
    mouth_mid_x = 0.5 * (ml_x + mr_x)
    yaw_eye = abs(nose_x - eye_mid_x) / eye_dist
    yaw_mouth = abs(nose_x - mouth_mid_x) / eye_dist
    yaw_err = 0.65 * yaw_eye + 0.35 * yaw_mouth
    yaw_score = max(0.0, 1.0 - (yaw_err / 0.55))

    roll_deg = abs(float(np.degrees(np.arctan2(eye_dy, abs(eye_dx) + 1e-6))))
    roll_score = max(0.0, 1.0 - (roll_deg / 35.0))

    return float(0.75 * yaw_score + 0.25 * roll_score)


def _face_sharpness(bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
    x, y, w, h = box
    h_img, w_img = bgr.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(w_img, x + w), min(h_img, y + h)
    if x1 - x0 < 12 or y1 - y0 < 12:
        return 0.0
    crop = bgr[y0:y1, x0:x1]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (96, 96), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class FaceEngine:
    """InsightFace RetinaFace/SCRFD-10G (`det_10g.onnx`) + batched 512-D ArcFace ResNet-50 (`w600k_r50.onnx`)."""

    backend_name = "arcface_r50"

    def __init__(
        self,
        models_dir: Path = Path("data/models"),
        score_threshold: float = 0.50,
        nms_threshold: float = 0.40,
        max_side: int = 1920,
    ):
        self.models_dir = Path(models_dir)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.max_side = max_side
        self._det_session: ort.InferenceSession | None = None
        self._det_input: str = ""
        self._session: ort.InferenceSession | None = None
        self._input_name: str = ""
        self._provider: str = "CPUExecutionProvider"

    def ensure_loaded(self) -> None:
        if self._det_session is None:
            self._det_session, self._det_input = _get_shared_retinaface_session(self.models_dir)
        if self._session is None:
            self._session, self._input_name, self._provider = _get_shared_arcface_session(self.models_dir)

    def _resize_for_detection(self, bgr: np.ndarray, max_side: int | None = None) -> tuple[np.ndarray, float]:
        limit = max_side or self.max_side
        h, w = bgr.shape[:2]
        longest = max(h, w)
        if longest <= limit:
            return bgr, 1.0
        scale = limit / float(longest)
        resized = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return resized, scale

    def _refine_small_face_112(
        self,
        bgr: np.ndarray,
        box: tuple[int, int, int, int],
    ) -> np.ndarray | None:
        assert self._det_session is not None
        fx, fy, fw, fh = box
        h_img, w_img = bgr.shape[:2]
        pad_x, pad_y = int(fw * 0.65), int(fh * 0.65)
        x0, y0 = max(0, fx - pad_x), max(0, fy - pad_y)
        x1, y1 = min(w_img, fx + fw + pad_x), min(h_img, fy + fh + pad_y)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return None
        roi = bgr[y0:y1, x0:x1]
        up_scale = min(3.5, 200.0 / float(max(1, min(fw, fh))))
        if up_scale <= 1.25:
            return None
        up_w, up_h = int(roi.shape[1] * up_scale), int(roi.shape[0] * up_scale)
        up_roi = cv2.resize(roi, (up_w, up_h), interpolation=cv2.INTER_CUBIC)
        sub_faces = _detect_retinaface(
            self._det_session,
            self._det_input,
            up_roi,
            input_size=640,
            score_threshold=0.45,
            nms_threshold=self.nms_threshold,
        )
        if len(sub_faces) == 0:
            return None
        cx, cy = up_w * 0.5, up_h * 0.5
        best_row = min(
            sub_faces,
            key=lambda r: (
                float(np.hypot((r[0] + r[2] * 0.5) - cx, (r[1] + r[3] * 0.5) - cy)) / max(1.0, up_w)
                - float(r[14]) * 0.5
            ),
        )
        if float(best_row[14]) < 0.50:
            return None
        return _align_face_112(up_roi, best_row)

    def align_largest_face_112(self, bgr: np.ndarray) -> np.ndarray | None:
        """Thread-safe RetinaFace alignment of the largest valid face in a portrait (for bulk DB indexing)."""
        if bgr is None or bgr.size == 0:
            return None
        self.ensure_loaded()
        assert self._det_session is not None
        img, _scale = self._resize_for_detection(bgr, max_side=640)
        faces = _detect_retinaface(
            self._det_session,
            self._det_input,
            img,
            input_size=640,
            score_threshold=0.45,
            nms_threshold=self.nms_threshold,
        )
        if len(faces) == 0:
            return None
        best_row = max(faces, key=lambda r: float(r[2]) * float(r[3]) * float(r[14]))
        return _align_face_112(img, best_row)

    def embed_aligned_batch(
        self,
        aligned_bgr_list: list[np.ndarray],
        use_flip_tta: bool = False,
        batch_size: int = 32,
    ) -> np.ndarray:
        """
        TRUE batched 512-D ArcFace ONNX inference.
        Processes `batch_size` faces per forward pass for 5x-10x faster embedding.
        """
        if not aligned_bgr_list:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        self.ensure_loaded()
        assert self._session is not None

        n = len(aligned_bgr_list)
        rgb_stack = np.stack(
            [cv2.cvtColor(crop, cv2.COLOR_BGR2RGB) for crop in aligned_bgr_list],
            axis=0,
        ).astype(np.float32)
        normed = (rgb_stack - 127.5) * (1.0 / 127.5)

        if use_flip_tta:
            flipped = normed[:, :, ::-1, :]
            combined = np.concatenate([normed, flipped], axis=0)
            nchw = np.ascontiguousarray(np.transpose(combined, (0, 3, 1, 2)))
            outs: list[np.ndarray] = []
            for start in range(0, len(nchw), batch_size):
                chunk = nchw[start : start + batch_size]
                outs.append(self._session.run(None, {self._input_name: chunk})[0])
            all_emb = _l2_normalize_batch(np.concatenate(outs, axis=0))
            return _l2_normalize_batch(all_emb[:n] + all_emb[n:])

        nchw = np.ascontiguousarray(np.transpose(normed, (0, 3, 1, 2)))
        outs = []
        for start in range(0, n, batch_size):
            chunk = nchw[start : start + batch_size]
            outs.append(self._session.run(None, {self._input_name: chunk})[0])
        return _l2_normalize_batch(np.concatenate(outs, axis=0))

    def get(
        self,
        bgr_image: np.ndarray,
        min_face_size: int = 24,
        min_sharpness: float = 12.0,
        min_frontal: float = 0.0,
        max_faces: int = 12,
        use_flip_tta: bool = True,
    ) -> list[DetectedFace]:
        """Detect faces with InsightFace RetinaFace (det_10g.onnx), filter straight/clean faces, and embed with 512-D ArcFace."""
        if bgr_image is None or bgr_image.size == 0:
            return []
        self.ensure_loaded()
        assert self._det_session is not None
        img, scale = self._resize_for_detection(bgr_image)
        h, w = img.shape[:2]
        if h < 20 or w < 20:
            return []

        faces = _detect_retinaface(
            self._det_session,
            self._det_input,
            img,
            input_size=640,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
        )
        if len(faces) == 0:
            return []

        aligned_crops: list[np.ndarray] = []
        meta: list[tuple[np.ndarray, float, float, float, float]] = []

        for row in faces:
            fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            det_score = float(row[14])
            if fw < min_face_size or fh < min_face_size:
                continue
            frontal = _frontal_pose_score(row)
            if frontal < min_frontal:
                continue
            box = (int(fx), int(fy), int(fw), int(fh))
            sharpness = _face_sharpness(img, box)
            if sharpness < min_sharpness and det_score < 0.88:
                continue

            aligned = None
            if min(fw, fh) < 112.0:
                aligned = self._refine_small_face_112(img, box)
            if aligned is None:
                aligned = _align_face_112(img, row)
            if aligned is None:
                continue

            sharp_norm = min(1.0, sharpness / 150.0)
            size_norm = min(1.0, min(fw, fh) / 112.0)
            quality = 0.35 * frontal + 0.30 * det_score + 0.20 * size_norm + 0.15 * sharp_norm
            orig_bbox = np.array(
                [fx / scale, fy / scale, (fx + fw) / scale, (fy + fh) / scale],
                dtype=np.float32,
            )
            aligned_crops.append(aligned)
            meta.append((orig_bbox, det_score, sharpness, frontal, quality))

        if not aligned_crops:
            return []

        embeddings = self.embed_aligned_batch(aligned_crops, use_flip_tta=use_flip_tta, batch_size=32)
        results = [
            DetectedFace(
                bbox=bbox,
                normed_embedding=emb,
                det_score=det_score,
                sharpness=sharpness,
                frontal_score=frontal,
                quality=quality,
            )
            for (bbox, det_score, sharpness, frontal, quality), emb in zip(meta, embeddings)
        ]
        results.sort(key=lambda f: (f.quality, f.frontal_score, f.det_score), reverse=True)
        return results[:max_faces]

    def detect_straight_faces_no_embed(
        self,
        bgr_image: np.ndarray,
        min_face_size: int = 40,
        min_sharpness: float = 30.0,
        min_frontal: float = 0.56,
        max_faces: int = 10,
    ) -> list[tuple[np.ndarray, np.ndarray, float, float, float, float]]:
        """
        Fast Stage-1 detector for videos: runs RetinaFace and returns aligned 112x112 straight
        clean frontal face crops WITHOUT running ArcFace yet (so Stage 2 can batch-embed all frames at once).
        Returns list of (aligned_112, orig_bbox, det_score, sharpness, frontal, quality).
        """
        if bgr_image is None or bgr_image.size == 0:
            return []
        self.ensure_loaded()
        assert self._det_session is not None
        img, scale = self._resize_for_detection(bgr_image)
        h, w = img.shape[:2]
        if h < 20 or w < 20:
            return []

        faces = _detect_retinaface(
            self._det_session,
            self._det_input,
            img,
            input_size=640,
            score_threshold=self.score_threshold,
            nms_threshold=self.nms_threshold,
        )
        if len(faces) == 0:
            return []

        items: list[tuple[np.ndarray, np.ndarray, float, float, float, float]] = []
        for row in faces:
            fx, fy, fw, fh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            det_score = float(row[14])
            if fw < min_face_size or fh < min_face_size:
                continue
            frontal = _frontal_pose_score(row)
            if frontal < min_frontal:
                continue
            box = (int(fx), int(fy), int(fw), int(fh))
            sharpness = _face_sharpness(img, box)
            if sharpness < min_sharpness and det_score < 0.88:
                continue

            aligned = None
            if min(fw, fh) < 112.0:
                aligned = self._refine_small_face_112(img, box)
            if aligned is None:
                aligned = _align_face_112(img, row)
            if aligned is None:
                continue

            sharp_norm = min(1.0, sharpness / 150.0)
            size_norm = min(1.0, min(fw, fh) / 112.0)
            quality = 0.35 * frontal + 0.30 * det_score + 0.20 * size_norm + 0.15 * sharp_norm
            orig_bbox = np.array(
                [fx / scale, fy / scale, (fx + fw) / scale, (fy + fh) / scale],
                dtype=np.float32,
            )
            items.append((aligned, orig_bbox, det_score, sharpness, frontal, quality))

        items.sort(key=lambda x: (x[5], x[4], x[2]), reverse=True)
        return items[:max_faces]
