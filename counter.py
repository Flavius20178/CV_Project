import cv2
import numpy as np

class Counter:
    
    def __init__(self):
        pass

    def summarize(self, labels):
        stones = sum(1 for l in labels if l == "STONE")
        potatoes = sum(1 for l in labels if l == "POTATO")
        total = stones + potatoes
        pct_stones = 0.0 if total == 0 else 100.0 * stones / total
        return potatoes, stones, pct_stones

    def draw_results(self, img_bgr, results):
        out = img_bgr.copy()
        for r in results:
            x, y, w, h = r["bbox"]
            cv2.rectangle(out, (x, y), (x+w, y+h), (255, 255, 0), 2)
            cv2.putText(out, f'{r["label"]} {r["conf"]:.2f}', (x, max(20, y-8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2, cv2.LINE_AA)
        return out