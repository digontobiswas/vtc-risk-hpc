"""Frame reading shared by make_chunks.py and cache_frames.py.

A source is either a video file or a folder of images (e.g. KITTI raw image_02/data).
Frames are resized to a fixed width, keeping the aspect ratio (640x360 for 16:9 video).
"""
import os

import cv2

IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")


def _resize(bgr, width):
    h, w = bgr.shape[:2]
    height = int(round(h * width / w / 2)) * 2
    return cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)


def iter_frames(source, start=0, end=None, width=640):
    """Yield (frame_index, rgb) for frames start <= i < end (0-based)."""
    if os.path.isdir(source):
        files = sorted(f for f in os.listdir(source) if f.lower().endswith(IMG_EXT))
        for i in range(start, len(files) if end is None else min(end, len(files))):
            bgr = cv2.imread(os.path.join(source, files[i]))
            yield i, cv2.cvtColor(_resize(bgr, width), cv2.COLOR_BGR2RGB)
        return
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(source)
    i = 0
    while end is None or i < end:
        ok, bgr = cap.read()                  # decode sequentially: exact frame indices
        if not ok:
            break
        if i >= start:
            yield i, cv2.cvtColor(_resize(bgr, width), cv2.COLOR_BGR2RGB)
        i += 1
    cap.release()


def count_frames(source):
    if os.path.isdir(source):
        return sum(f.lower().endswith(IMG_EXT) for f in os.listdir(source))
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(source)
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n
