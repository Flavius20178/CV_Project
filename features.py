import cv2
import numpy as np
from skimage.feature import local_binary_pattern
import config as cfg

class FeatureExtractor:
    
    def __init__(self):
        pass

    def shape_features(self, cnt):
        area = float(cv2.contourArea(cnt))
        peri = float(cv2.arcLength(cnt, True))
        circ = 0.0 if peri < 1e-6 else float(4.0 * np.pi * area / (peri * peri))

        x, y, w, h = cv2.boundingRect(cnt)
        extent = float(area / (float(w * h) + 1e-6))

        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull)) + 1e-6
        solidity = float(area / hull_area)

        return area, circ, extent, solidity, (x, y, w, h)

    def lbp_roughness(self, gray):
        lbp = local_binary_pattern(gray, P=cfg.LBP_P, R=cfg.LBP_R, method="uniform")
        n_bins = cfg.LBP_P + 2
        hist, _ = np.histogram(lbp.ravel(), bins=n_bins, range=(0, n_bins), density=True)
        smooth_mass = float(hist[0] + hist[1])
        return float(1.0 - smooth_mass)

    def fft_high_low_ratio(self, gray):
        g = gray.astype(np.float32) / 255.0
        F = np.fft.fft2(g)
        Fs = np.fft.fftshift(F)
        mag = np.log1p(np.abs(Fs))

        h, w = mag.shape
        cy, cx = h // 2, w // 2
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((Y - cy) ** 2 + (X - cx) ** 2)

        r1 = int(min(h, w) * 0.10)
        r2 = int(min(h, w) * 0.30)

        low = float(mag[dist <= r1].mean())
        high = float(mag[dist > r2].mean())
        return float(high / (low + 1e-6))

    def edge_density(self, gray, obj_mask):
        edges = cv2.Canny(gray, cfg.CANNY_T1, cfg.CANNY_T2)
        m = obj_mask > 0
        if m.sum() < 50:
            return 0.0
        return float(edges[m].sum() / 255.0) / float(m.sum())

    def color_features(self, img_bgr, obj_mask):
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
        mask = obj_mask > 0
        
        if mask.sum() < 10:
            return 0.0, 0.0, 0.0
        
        h_vals = hsv[:, :, 0][mask]
        s_vals = hsv[:, :, 1][mask]
        v_vals = hsv[:, :, 2][mask]
        
        h_mean = float(np.mean(h_vals))
        s_mean = float(np.mean(s_vals))
        v_std = float(np.std(v_vals))
        
        return h_mean, s_mean, v_std

    def extract(self, img_bgr, obj_mask):
        contours, _ = cv2.findContours(obj_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        cnt = max(contours, key=cv2.contourArea)
        area, circ, extent, solidity, bbox = self.shape_features(cnt)
        if area < cfg.MIN_AREA:
            return None

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        g = gray.copy()
        g[obj_mask == 0] = 0
        g = cv2.GaussianBlur(g, (5, 5), 0)

        rough = 0.5
        hf = 0.5
        ed = self.edge_density(g, obj_mask)
        h_mean, s_mean, v_std = self.color_features(img_bgr, obj_mask)

        return {
            "area": area,
            "circ": circ,
            "extent": extent,
            "solidity": solidity,
            "rough": rough,
            "hf": hf,
            "edge_dens": ed,
            "h_mean": h_mean,
            "s_mean": s_mean,
            "v_std": v_std,
            "bbox": bbox,
            "cnt": cnt
        }