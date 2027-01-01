import numpy as np
from PIL import Image, ImageDraw

from lyricvideo.picture_fit import fit_whole


def _picture(w, h):
    img = Image.new("RGB", (w, h), (200, 60, 40))
    r = h // 5
    ImageDraw.Draw(img).ellipse([w // 2 - r, h // 2 - r, w // 2 + r, h // 2 + r], fill=(40, 220, 80))
    return img


def _circle(img):
    a = np.asarray(img).astype(int)
    ys, xs = np.nonzero((a[..., 1] > 160) & (a[..., 0] < 100))
    return xs.max() - xs.min(), ys.max() - ys.min(), (xs.max() + xs.min()) / 2, (ys.max() + ys.min()) / 2


def test_the_whole_picture_is_shown_and_never_stretched():
    for source in ((1344, 768), (1536, 640), (768, 1344), (1000, 1000)):
        for size in ((1920, 700), (1920, 890), (1280, 467)):
            out = fit_whole(_picture(*source), size)
            w, h, x, y = _circle(out)
            scale = min(size[0] / source[0], size[1] / source[1])
            assert out.size == size and out.mode == "RGB"
            assert abs(w - h) <= 4                                        # a circle stays a circle
            assert abs(h - 2 * (source[1] // 5) * scale) <= 6             # as big as fits, nothing cut off
            assert abs(x - size[0] / 2) <= 3 and abs(y - size[1] / 2) <= 3


def test_what_is_left_over_is_filled_with_a_soft_copy_not_black():
    out = np.asarray(fit_whole(_picture(1344, 768), (1920, 700))).astype(int)
    assert out[:, 5].min(axis=0)[0] > 40 and out[:, 5].std(axis=0).max() < 12
    assert np.abs(np.diff(out[100, :, 0])).max() < 12                     # no hard edge where the picture begins
