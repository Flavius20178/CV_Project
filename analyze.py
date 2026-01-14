import cv2
import numpy as np
from segmenter import Segmenter
from features import FeatureExtractor

def analyze(path, name):
    img = cv2.imread(path)
    seg = Segmenter()
    fe = FeatureExtractor()
    fg = seg.grabcut_foreground(img, use_whole_image=True)
    masks, _ = seg.watershed_split(img, fg)
    feats = [fe.extract(img, m) for m in masks]
    feats = [f for f in feats if f]
    print(f'{name}: {len(feats)} objects')
    if feats:
        print(f'  circ: {min(f["circ"] for f in feats):.3f} - {max(f["circ"] for f in feats):.3f}')
        print(f'  sol:  {min(f["solidity"] for f in feats):.3f} - {max(f["solidity"] for f in feats):.3f}')
        print(f'  ext:  {min(f["extent"] for f in feats):.3f} - {max(f["extent"] for f in feats):.3f}')
        print(f'  hf:   {min(f["hf"] for f in feats):.3f} - {max(f["hf"] for f in feats):.3f}')
        print(f'  edge: {min(f["edge_dens"] for f in feats):.3f} - {max(f["edge_dens"] for f in feats):.3f}')
        print(f'  area: {min(f["area"] for f in feats):.0f} - {max(f["area"] for f in feats):.0f}')

analyze('images/Potatos.jpg', 'Potatos (all potatoes)')
analyze('images/Mix potatos.jpg', 'Mix (potatoes + stones)')
