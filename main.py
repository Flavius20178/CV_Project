import argparse
import cv2
import tkinter as tk
from tkinter import messagebox

from segmenter import Segmenter
from features import FeatureExtractor
from classifier import RuleClassifier
from counter import Counter

def main(img_path, show=True, use_popup=True):
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Nu pot citi imaginea.")

    seg = Segmenter()
    fe = FeatureExtractor()
    clf = RuleClassifier()
    cnt = Counter()

    fg = seg.grabcut_foreground(img, use_whole_image=True)
    obj_masks, markers = seg.watershed_split(img, fg)

    results = []
    labels = []

    for m in obj_masks:
        f = fe.extract(img, m)
        if f is None:
            continue
        label, conf, sp, ss = clf.classify(f)
        labels.append(label)
        results.append({
            "label": label,
            "conf": conf,
            "bbox": f["bbox"],
            "dbg": (f["rough"], f["hf"], f["edge_dens"], f["circ"], f["solidity"])
        })

    potatoes, stones, pct_stones = cnt.summarize(labels)
    summary = f"Potatoes: {potatoes} | Stones: {stones} | % Stones: {pct_stones:.1f}%"
    print(summary)

    if show:
        cv2.imshow("Original", img)
        cv2.imshow("Foreground mask (auto)", fg)

        if use_popup:
            root = tk.Tk()
            root.withdraw()
            messagebox.showinfo("Classification Summary", summary)
            root.destroy()

        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--img", required=True)
    ap.add_argument("--no_show", action="store_true")
    ap.add_argument("--no_popup", action="store_true")
    args = ap.parse_args()
    main(args.img, show=(not args.no_show), use_popup=(not args.no_popup))
