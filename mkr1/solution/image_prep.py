"""Підготовка фото до розпізнавання: вирізати чек із кадру й повернути вертикально.

Без обрізання чек займає малу частину кадру, і після зменшення дрібний друк не читається.
"""

from collections import deque

import numpy as np
from PIL import Image, ImageChops, ImageFilter, ImageOps

try:  # фото з iPhone бувають у HEIC
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

MASK_SIDE = 640
INK_CONTRAST = 32  # наскільки піксель темніший за околицю, щоб вважати його друком
MARGIN = 0.03


def regions(mask):
    """Звʼязні області маски: список (площа, left, top, right, bottom)."""
    height, width = mask.shape
    seen = np.zeros_like(mask)
    found = []
    for start_y, start_x in zip(*np.nonzero(mask)):
        if seen[start_y, start_x]:
            continue
        seen[start_y, start_x] = True
        queue = deque([(start_y, start_x)])
        area, left, right, top, bottom = 0, start_x, start_x, start_y, start_y
        while queue:
            y, x = queue.popleft()
            area += 1
            left, right = min(left, x), max(right, x)
            top, bottom = min(top, y), max(bottom, y)
            for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    queue.append((ny, nx))
        found.append((area, int(left), int(top), int(right) + 1, int(bottom) + 1))
    return found


def text_box(mask):
    """Рамка найбільшого блока друку разом із помітними блоками над і під ним."""
    found = regions(mask)
    if not found:
        return None
    area, left, top, right, bottom = max(found)
    tall = bottom - top >= right - left
    box = [left, top, right, bottom]
    for other, *candidate in found:
        # той самий чек: достатньо великий блок на продовженні довгої осі
        low, high = (0, 2) if tall else (1, 3)
        overlaps = candidate[low] < box[high] and candidate[high] > box[low]
        if other >= 0.03 * area and overlaps:
            box = [
                min(box[0], candidate[0]), min(box[1], candidate[1]),
                max(box[2], candidate[2]), max(box[3], candidate[3]),
            ]
    return tuple(box)


def receipt_box(image):
    """Рамка чека на фото за щільністю друку; увесь кадр, якщо друку не знайдено.

    Яскравість паперу не годиться: освітлена тканина буває не темнішою за чек.
    """
    small = image.convert("L")
    small.thumbnail((MASK_SIDE, MASK_SIDE))
    ink = ImageChops.subtract(small.filter(ImageFilter.GaussianBlur(4)), small)
    mask = Image.fromarray((np.asarray(ink) > INK_CONTRAST).astype(np.uint8) * 255)
    box = text_box(np.asarray(mask.filter(ImageFilter.MaxFilter(15))) > 0)
    full = (0, 0, image.width, image.height)
    if box is None or (box[2] - box[0]) * (box[3] - box[1]) < 0.05 * small.width * small.height:
        return full
    scale_x, scale_y = image.width / small.width, image.height / small.height
    pad_x, pad_y = MARGIN * image.width, MARGIN * image.height
    return (
        max(0, int(box[0] * scale_x - pad_x)),
        max(0, int(box[1] * scale_y - pad_y)),
        min(image.width, int(box[2] * scale_x + pad_x)),
        min(image.height, int(box[3] * scale_y + pad_y)),
    )


def cropped(path):
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    return image.crop(receipt_box(image))


def prepare(path, max_pixels, flip=False):
    """Повертає (зображення для моделі, чи лежав чек боком).

    Чек боком повертається проти годинникової стрілки (так я їх зазвичай кладу);
    flip=True — в інший бік, коли перша спроба не пройшла перевірку суми.
    """
    image = cropped(path)
    sideways = image.width > image.height
    if sideways:
        image = image.rotate(270 if flip else 90, expand=True)
    scale = (max_pixels / (image.width * image.height)) ** 0.5
    if scale < 1:
        size = (round(image.width * scale), round(image.height * scale))
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image, sideways
