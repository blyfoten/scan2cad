"""Realistic Optical Distortion, Lens Flare, Perspective Skew, and Noise Generator for CAD Ground Truth Images."""

from __future__ import annotations
import math
import random
from typing import Dict, Any, Tuple, Optional
import numpy as np
import cv2


class DistortionConfig:
    """Configuration parameters for synthetic scanning and photographic distortions."""

    def __init__(
        self,
        rotation_deg_range: Tuple[float, float] = (-4.0, 4.0),
        perspective_jitter: float = 0.04,  # Corner displacement as fraction of image size
        lens_distortion_k1: float = 0.08,  # Radial barrel distortion
        lens_flare: bool = True,
        vignetting: bool = True,
        noise_level: float = 12.0,  # Gaussian noise standard deviation
        paper_texture: bool = True,
        compression_quality_range: Tuple[int, int] = (65, 85),
    ):
        self.rotation_deg_range = rotation_deg_range
        self.perspective_jitter = perspective_jitter
        self.lens_distortion_k1 = lens_distortion_k1
        self.lens_flare = lens_flare
        self.vignetting = vignetting
        self.noise_level = noise_level
        self.paper_texture = paper_texture
        self.compression_quality_range = compression_quality_range


class SyntheticDistortionEngine:
    """Transforms clean ground truth CAD renders into challenging, realistic scanned/photographed blueprint images."""

    def __init__(self, config: Optional[DistortionConfig] = None):
        self.config = config or DistortionConfig()

    def apply_all_distortions(
        self,
        clean_img: np.ndarray,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Applies a full suite of realistic photographic, optical, and scanning distortions."""
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        img = clean_img.copy()
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        h, w = img.shape[:2]

        applied_meta: Dict[str, Any] = {}
        # Records the geometry-moving transforms so the same warp can be replayed onto a
        # ground-truth mask, keeping reference and reconstruction in one coordinate frame.
        geometry: Dict[str, Any] = {"size": [int(w), int(h)]}

        # 1. Perspective and Skew Homography Warp (Phone photo at an angle)
        if self.config.perspective_jitter > 0:
            img, homography = self._apply_perspective_warp(img)
            applied_meta["perspective_applied"] = True
            geometry["homography"] = homography.tolist()

        # 2. Slight Optical Rotation
        rot_deg = random.uniform(*self.config.rotation_deg_range)
        if abs(rot_deg) > 0.1:
            img = self._apply_rotation(img, rot_deg)
            applied_meta["rotation_deg"] = round(rot_deg, 2)
            geometry["rotation_deg"] = float(rot_deg)

        # 3. Radial Lens Distortion (Barrel/Pincushion)
        if abs(self.config.lens_distortion_k1) > 0.001:
            img = self._apply_lens_distortion(img, self.config.lens_distortion_k1)
            applied_meta["lens_distortion_k1"] = self.config.lens_distortion_k1
            geometry["lens_distortion_k1"] = float(self.config.lens_distortion_k1)

        applied_meta["geometry"] = geometry

        # 4. Illumination Gradients & Lens Flare / Flash Hotspot
        if self.config.lens_flare or self.config.vignetting:
            img = self._apply_illumination_and_flare(img)
            applied_meta["lighting_effects"] = True

        # 5. Paper Grain & Gaussian Sensor Noise
        if self.config.noise_level > 0:
            img = self._apply_sensor_noise(img, self.config.noise_level)
            applied_meta["noise_level"] = self.config.noise_level

        # 6. JPEG Compression & Blur Artifacts
        quality = random.randint(*self.config.compression_quality_range)
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        _, enc = cv2.imencode(".jpg", img, encode_param)
        img = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        applied_meta["jpeg_quality"] = quality

        return img, applied_meta

    def warp_mask_like(self, mask: np.ndarray, geometry: Dict[str, Any]) -> np.ndarray:
        """Replays the geometry-moving half of a distortion run onto a binary mask.

        Photometric effects (flare, noise, JPEG) are skipped because they do not move pixels.
        Borders fill with 0 rather than paper white: outside the warped sheet there is no wall.
        """
        out = mask.copy()
        h, w = out.shape[:2]

        homography = geometry.get("homography")
        if homography is not None:
            out = cv2.warpPerspective(
                out, np.array(homography, dtype=np.float64), (w, h),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )

        rot_deg = geometry.get("rotation_deg")
        if rot_deg is not None:
            M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), rot_deg, 1.0)
            out = cv2.warpAffine(
                out, M, (w, h),
                flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )

        k1 = geometry.get("lens_distortion_k1")
        if k1 is not None:
            camera_matrix = np.array([[w, 0, w / 2.0], [0, h, h / 2.0], [0, 0, 1.0]], dtype=np.float32)
            dist_coeffs = np.array([k1, k1 * 0.2, 0, 0, 0], dtype=np.float32)
            out = cv2.undistort(out, camera_matrix, dist_coeffs)

        return (out > 127).astype(np.uint8) * 255

    def _apply_perspective_warp(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Applies realistic 3D perspective tilt to simulate a photo taken by a smartphone."""
        h, w = img.shape[:2]
        j = self.config.perspective_jitter

        src_pts = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        
        # Perturb 4 corners
        dx0, dy0 = random.uniform(0, j * w), random.uniform(0, j * h)
        dx1, dy1 = random.uniform(-j * w, 0), random.uniform(0, j * h)
        dx2, dy2 = random.uniform(-j * w, 0), random.uniform(-j * h, 0)
        dx3, dy3 = random.uniform(0, j * w), random.uniform(-j * h, 0)

        dst_pts = np.float32([
            [dx0, dy0],
            [w - 1 + dx1, dy1],
            [w - 1 + dx2, h - 1 + dy2],
            [dx3, h - 1 + dy3],
        ])

        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        warped = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(245, 245, 245))
        return warped, M

    def _apply_rotation(self, img: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotates image around center with white background padding."""
        h, w = img.shape[:2]
        center = (w / 2.0, h / 2.0)
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(245, 245, 245))
        return rotated

    def _apply_lens_distortion(self, img: np.ndarray, k1: float) -> np.ndarray:
        """Applies radial barrel / pincushion camera lens distortion."""
        h, w = img.shape[:2]
        camera_matrix = np.array([
            [w, 0, w / 2.0],
            [0, h, h / 2.0],
            [0, 0, 1.0],
        ], dtype=np.float32)

        dist_coeffs = np.array([k1, k1 * 0.2, 0, 0, 0], dtype=np.float32)
        undistorted = cv2.undistort(img, camera_matrix, dist_coeffs)
        return undistorted

    def _apply_illumination_and_flare(self, img: np.ndarray) -> np.ndarray:
        """Generates realistic camera flash hotspot, lens flare glow, and page vignetting."""
        h, w = img.shape[:2]
        out = img.astype(np.float32)

        # 1. Camera Flash / Lens Flare Hotspot (bright Gaussian radial gradient)
        flare_x = random.randint(int(w * 0.2), int(w * 0.8))
        flare_y = random.randint(int(h * 0.2), int(h * 0.8))
        radius = max(w, h) * 0.65

        y_coords, x_coords = np.ogrid[:h, :w]
        dist_sq = (x_coords - flare_x) ** 2 + (y_coords - flare_y) ** 2
        flare_mask = np.exp(-dist_sq / (2.0 * (radius * 0.35) ** 2))

        # Add warm / cool flare light
        flare_intensity = random.uniform(35.0, 75.0)
        for c in range(3):
            out[:, :, c] += flare_mask * flare_intensity

        # 2. Vignetting (darker edges)
        cx, cy = w / 2.0, h / 2.0
        vignette_dist = np.sqrt((x_coords - cx) ** 2 + (y_coords - cy) ** 2)
        vignette_mask = 1.0 - 0.25 * (vignette_dist / (np.sqrt(cx**2 + cy**2)))
        for c in range(3):
            out[:, :, c] *= np.clip(vignette_mask, 0.65, 1.0)

        return np.clip(out, 0, 255).astype(np.uint8)

    def _apply_sensor_noise(self, img: np.ndarray, std_dev: float) -> np.ndarray:
        """Adds Gaussian camera sensor noise and paper speckle."""
        h, w, c = img.shape
        gauss = np.random.normal(0, std_dev, (h, w, c))
        noisy = img.astype(np.float32) + gauss
        
        # Salt & pepper speckle (0.1% of pixels)
        speckle_mask = np.random.rand(h, w) < 0.0015
        noisy[speckle_mask] = np.random.choice([20, 240], size=speckle_mask.sum())[:, None]

        return np.clip(noisy, 0, 255).astype(np.uint8)
