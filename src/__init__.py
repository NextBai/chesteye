"""VinBigData CXR detection pipeline.

Layout:
  config.py        — central paths & constants (shared)
  data/            — DICOM → normalize → PNG → WBF annotations → RAD-DINO features
  detect/          — any-finding gate → YOLO26 export/train/infer → re-rank → specialist merge
  eval/            — diagnostic probes (feature quality, val-set distortion)
"""
