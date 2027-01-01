"""The play-along screen's pictures (owner, 2026-12-28: the rows covered too much of them): the WHOLE picture, scaled evenly
into the space above the rows -- never stretched, nothing cut off -- over a soft dark copy of itself."""
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

BRIGHTNESS = 0.68               # so white words stay easy to read over it
ZOOM = (1.0, 1.06)              # the slow drift: small, so the whole picture stays in view
_EDGE_FRAC = 0.047              # of the width: how softly the picture melts into the copy behind it


def fit_whole(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    image = image.convert("RGB")
    w, h = size
    scale = min(w / image.width, h / image.height)
    fw, fh = min(w, round(image.width * scale)), min(h, round(image.height * scale))
    front = image.resize((fw, fh), Image.LANCZOS)
    if (fw, fh) == (w, h):
        return front
    cover = max(w / image.width, h / image.height)
    cw, ch = max(w, round(image.width * cover)), max(h, round(image.height * cover))
    # blurred small, then enlarged: the same soft look for a fraction of the work
    back = image.resize((max(1, cw // 8), max(1, ch // 8))).filter(ImageFilter.GaussianBlur(w / 48 / 8)).resize((cw, ch), Image.BICUBIC)
    left, top = (cw - w) // 2, (ch - h) // 2
    back = ImageEnhance.Brightness(back.crop((left, top, left + w, top + h))).enhance(0.6)
    mask, edge = Image.new("L", (fw, fh), 255), max(1, round(w * _EDGE_FRAC))
    d = ImageDraw.Draw(mask)
    for i in range(min(edge, fw // 2, fh // 2)):
        shade = round(255 * i / edge)
        if fw < w:
            d.line([i, 0, i, fh], fill=shade)
            d.line([fw - 1 - i, 0, fw - 1 - i, fh], fill=shade)
        else:
            d.line([0, i, fw, i], fill=shade)
            d.line([0, fh - 1 - i, fw, fh - 1 - i], fill=shade)
    back.paste(front, ((w - fw) // 2, (h - fh) // 2), mask)
    return back
