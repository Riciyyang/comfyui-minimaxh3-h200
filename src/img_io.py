"""Windows Unicode-path-safe OpenCV image I/O helpers (supports Chinese paths like F:\\Agent项目\\ComfyUI)."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np


def imread_unicode(path: Union[str, Path], flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    p = Path(path)
    if not p.is_file():
        return None
    buf = np.fromfile(str(p), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, flags)


def imwrite_unicode(path: Union[str, Path], img: np.ndarray) -> bool:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix or ".png"
    ok, encoded = cv2.imencode(ext, img)
    if not ok:
        return False
    encoded.tofile(str(p))
    return True
