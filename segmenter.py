import cv2
import numpy as np
import config as cfg

class Segmenter:
    
    def __init__(self):
        pass

    def grabcut_foreground(self, img_bgr: np.ndarray, use_whole_image: bool = False) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        
        if use_whole_image:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            
            _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            adaptive = cv2.adaptiveThreshold(
                blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY_INV, 21, 5
            )
            
            fg = cv2.bitwise_and(otsu, adaptive)
            
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=1)
            fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
            return fg
        
        mask = np.zeros((h, w), np.uint8)
        margin = int(min(h, w) * cfg.GRABCUT_MARGIN_RATIO)
        rect = (margin, margin, w - 2 * margin, h - 2 * margin)
        bgd = np.zeros((1, 65), np.float64)
        fgd = np.zeros((1, 65), np.float64)
        cv2.grabCut(img_bgr, mask, rect, bgd, fgd, cfg.GRABCUT_ITERS, cv2.GC_INIT_WITH_RECT)
        fg = np.where((mask == 1) | (mask == 3), 255, 0).astype("uint8")
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k, iterations=1)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k, iterations=2)
        return fg

    def watershed_split(self, img_bgr: np.ndarray, fg_mask: np.ndarray):
        h, w = img_bgr.shape[:2]
        total_pixels = h * w
        
        if total_pixels < 50000:
            return self.contour_split(img_bgr, fg_mask)
        
        dist = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
        dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)
        
        _, sure_fg = cv2.threshold(dist_norm, cfg.WS_DIST_THRESHOLD, 1.0, cv2.THRESH_BINARY)
        sure_fg = (sure_fg * 255).astype(np.uint8)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        sure_bg = cv2.dilate(fg_mask, kernel, iterations=cfg.WS_DILATE_ITERS)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        n_labels, markers = cv2.connectedComponents(sure_fg)
        markers = markers + 1
        markers[unknown == 255] = 0
        
        markers = cv2.watershed(img_bgr.copy(), markers)
        
        min_area = max(cfg.MIN_AREA, int(total_pixels * cfg.MIN_AREA_RATIO))
        
        obj_masks = []
        for lab in range(2, n_labels + 2):
            m = (markers == lab).astype(np.uint8) * 255
            if cv2.countNonZero(m) >= min_area:
                m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=1)
                obj_masks.append(m)
        
        return obj_masks, markers

    def contour_split(self, img_bgr: np.ndarray, fg_mask: np.ndarray):
        h, w = img_bgr.shape[:2]
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        
        edges = cv2.Canny(blur, cfg.CANNY_T1, cfg.CANNY_T2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        edges = cv2.dilate(edges, kernel, iterations=1)
        
        separated = fg_mask.copy()
        separated[edges > 0] = 0
        separated = cv2.morphologyEx(separated, cv2.MORPH_OPEN, kernel, iterations=1)
        
        contours, _ = cv2.findContours(separated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        total_pixels = h * w
        min_area = max(cfg.MIN_AREA, int(total_pixels * cfg.MIN_AREA_RATIO))
        
        obj_masks = []
        for cnt in contours:
            if cv2.contourArea(cnt) >= min_area:
                m = np.zeros((h, w), dtype=np.uint8)
                cv2.drawContours(m, [cnt], -1, 255, -1)
                obj_masks.append(m)
        
        return obj_masks, separated
