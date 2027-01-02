"""#1229: a phone JPEG stored turned (EXIF Orientation 6 or 8) is turned upright before the vision encoder reads it."""
import builtins
import io
import struct
import unittest
from unittest import mock

from serve.server import PICTURE_FORMATS, Vision

try:
    from PIL import Image, ImageOps
except ImportError:                 # Pillow is optional: the image then goes through as it was
    Image = None
    ImageOps = None


def jpeg(size, orientation=None) -> bytes:
    im = Image.new("RGB", size, (200, 30, 30))
    exif = Image.Exif()
    if orientation is not None:
        exif[0x0112] = orientation
    out = io.BytesIO()
    im.save(out, format="JPEG", exif=exif)
    return out.getvalue()


def asymmetric_rgb(w: int = 32, h: int = 16) -> "Image.Image":
    """Asymmetric RGB image with four high-contrast quadrant colors so all 8 D4 orientations are distinct."""
    im = Image.new("RGB", (w, h))
    px = im.load()
    for y in range(h):
        for x in range(w):
            if y < h // 2 and x < w // 2:
                px[x, y] = (230, 30, 30)     # TL: red
            elif y < h // 2:
                px[x, y] = (30, 220, 30)     # TR: green
            elif x < w // 2:
                px[x, y] = (30, 30, 230)     # BL: blue
            else:
                px[x, y] = (230, 220, 30)    # BR: yellow
    return im


def build_exif_app1(
    orientation: int,
    *,
    little_endian: bool = True,
    with_embedded_thumb: bool = False,
    count: int = 1,
) -> bytes:
    end = "<" if little_endian else ">"
    hdr = b"II" if little_endian else b"MM"
    tiff = hdr + struct.pack(end + "HIH", 42, 8, 1)
    tiff += struct.pack(end + "HHIHH", 0x0112, 3, count, orientation, 0)
    tiff += struct.pack(end + "I", 0)
    payload = b"Exif\x00\x00" + tiff
    if with_embedded_thumb:
        # Embedded JPEG thumbnail inside APP1 carrying its own SOI (FF D8) and EOI (FF D9)
        payload += b"\xff\xd8\xff\xe0\x00\x04\x00\x00\xff\xda\x00\x02\x12\x34\xff\xd9"
    return b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload


def build_mpo_with_headers(frame0: bytes, frame1: bytes, orientation: int, *, with_embedded_thumb: bool = True) -> bytes:
    assert frame0[:2] == b"\xff\xd8" and frame1[:2] == b"\xff\xd8"
    exif_app1 = build_exif_app1(orientation, little_endian=True, with_embedded_thumb=with_embedded_thumb)
    mpf_payload = b"MPF\x00II\x2a\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00"
    mpf_app2 = b"\xff\xe2" + struct.pack(">H", len(mpf_payload) + 2) + mpf_payload
    return frame0[:2] + exif_app1 + mpf_app2 + frame0[2:] + frame1


@unittest.skipIf(Image is None, "Pillow is not installed")
class ExifOrientation(unittest.TestCase):
    def test_a_turned_jpeg_comes_out_upright_as_a_png(self):
        for tag in (6, 8):
            out = Vision.normalize(jpeg((40, 20), tag))
            self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(Image.open(io.BytesIO(out)).size, (20, 40))

    def test_a_jpeg_without_the_tag_or_with_tag_1_passes_through_unchanged(self):
        for tag in (None, 1):
            data = jpeg((40, 20), tag)
            self.assertIs(Vision.normalize(data), data)

    def test_png_passes_through(self):
        out = io.BytesIO()
        Image.new("RGB", (4, 4)).save(out, format="PNG")
        self.assertEqual(Vision.normalize(out.getvalue()), out.getvalue())

    def test_a_broken_jpeg_is_left_as_it_was_sent(self):
        data = b"\xff\xd8\xff" + b"not a jpeg"
        self.assertEqual(Vision.normalize(data), data)


@unittest.skipIf(Image is None, "Pillow is not installed")
class DecoderAllowlist(unittest.TestCase):
    """GHSA-78g4-xqwv-q3g8 (#4220): a crafted JPEG 2000 reached OpenJPEG's heap overflow through Image.open().load(), because
    Pillow picks the decoder by the file's first bytes.  Only the formats the picture reader documents are opened."""

    @staticmethod
    def sample(fmt, **kw) -> bytes:
        out = io.BytesIO()
        Image.new("RGB", (16, 8), (10, 120, 200)).save(out, format=fmt, **kw)
        return out.getvalue()

    def test_a_jpeg_2000_picture_is_refused_before_any_decoder_runs(self):
        try:
            data = self.sample("JPEG2000")
        except (KeyError, OSError, ValueError):
            self.skipTest("this Pillow cannot write JPEG 2000")
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("the JPEG 2000 decoder ran")):
            with self.assertRaises(ValueError) as caught:
                Vision.normalize(data)
        self.assertIn("could not be read", str(caught.exception))

    def test_other_formats_outside_the_list_are_refused_too(self):
        for fmt in ("PPM", "ICO", "TGA"):
            with self.subTest(fmt):
                with self.assertRaises(ValueError):
                    Vision.normalize(self.sample(fmt))

    def test_the_documented_formats_still_become_a_png(self):
        for fmt, kw in (("WEBP", {}), ("TIFF", {}), ("GIF", {}), ("PNG", {})):
            with self.subTest(fmt):
                data = self.sample(fmt, **kw)
                out = Vision.normalize(data)
                self.assertEqual(Image.open(io.BytesIO(out)).size, (16, 8))

    def test_a_phone_mpo_file_is_still_read_and_turned(self):
        a, b = Image.new("RGB", (40, 20), (200, 30, 30)), Image.new("RGB", (40, 20), (30, 200, 30))
        exif = Image.Exif()
        exif[0x0112] = 6
        out = io.BytesIO()
        a.save(out, format="MPO", save_all=True, append_images=[b], exif=exif)
        self.assertEqual(Image.open(io.BytesIO(out.getvalue())).format, "MPO")
        self.assertEqual(Image.open(io.BytesIO(Vision.normalize(out.getvalue()))).size, (20, 40))

    def test_the_exif_probe_and_both_decoders_pass_the_list(self):
        seen = []
        real = Image.open

        def spy(*a, **kw):
            seen.append(kw.get("formats"))
            return real(*a, **kw)

        data = self.sample("WEBP")
        # Non-JPEG with EXIF Orientation=6 so _jpeg_exif_rotated returns None
        # and Vision._exif_rotated exercises its Pillow formats=PICTURE_FORMATS fallback.
        exif = Image.Exif()
        exif[0x0112] = 6
        fallback_img = self.sample("WEBP", exif=exif)
        self.assertIsNone(Vision._jpeg_exif_rotated(fallback_img))
        with mock.patch.object(Image, "open", spy):
            Vision.normalize(data)
            self.assertTrue(Vision._exif_rotated(fallback_img))
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(f and "JPEG2000" not in f and "JPEG" in f for f in seen), seen)

    def test_mpo_all_orientations_1_to_8_match_frame0_exif_transpose(self):
        # Pillow decodes MPO via the JPEG factory (MpoImageFile.adopt); "MPO" is not a PIL.Image.OPEN key.
        self.assertIn("JPEG", PICTURE_FORMATS)
        self.assertNotIn("MPO", PICTURE_FORMATS)
        frame0_img = asymmetric_rgb(32, 16)
        frame1_img = Image.new("RGB", (16, 16), (128, 0, 128))
        for orient in range(1, 9):
            with self.subTest(orient=orient):
                exif = Image.Exif()
                exif[0x0112] = orient
                buf = io.BytesIO()
                frame0_img.save(buf, format="MPO", save_all=True, append_images=[frame1_img], exif=exif, quality=98)
                mpo_bytes = buf.getvalue()
                with Image.open(io.BytesIO(mpo_bytes), formats=PICTURE_FORMATS) as orig:
                    self.assertEqual(orig.format, "MPO")
                    orig.seek(0)
                    orig.load()
                    expected = ImageOps.exif_transpose(orig)
                out = Vision.normalize(mpo_bytes)
                if orient == 1:
                    self.assertIs(out, mpo_bytes)
                else:
                    # Rotated MPO becomes PNG without JPEG EXIF (zero double-rotation downstream)
                    self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
                    with Image.open(io.BytesIO(out)) as got:
                        self.assertEqual(got.size, expected.size)
                        self.assertNotIn(0x0112, got.getexif())
                        w, h = got.size
                        for pt in ((1, 1), (w - 2, 1), (1, h - 2), (w - 2, h - 2)):
                            self.assertEqual(got.getpixel(pt), expected.getpixel(pt))

    def test_mpo_with_embedded_app1_thumbnail_and_mpf_header(self):
        f0_buf = io.BytesIO()
        asymmetric_rgb(40, 24).save(f0_buf, format="JPEG", quality=95)
        f1_buf = io.BytesIO()
        Image.new("RGB", (16, 16), (10, 10, 200)).save(f1_buf, format="JPEG", quality=95)
        mpo_rot = build_mpo_with_headers(f0_buf.getvalue(), f1_buf.getvalue(), orientation=6, with_embedded_thumb=True)
        mpo_id = build_mpo_with_headers(f0_buf.getvalue(), f1_buf.getvalue(), orientation=1, with_embedded_thumb=True)
        # Pure-Python header parsers read Frame 0 size & orientation accurately despite embedded FF D8..FF D9 thumbnail
        self.assertEqual(Vision._image_size_fast(mpo_rot), (40, 24))
        self.assertTrue(Vision._jpeg_exif_rotated(mpo_rot))
        self.assertEqual(Vision._image_size_fast(mpo_id), (40, 24))
        self.assertFalse(Vision._jpeg_exif_rotated(mpo_id))
        out = Vision.normalize(mpo_rot)
        self.assertEqual(out[:8], b"\x89PNG\r\n\x1a\n")
        self.assertEqual(Image.open(io.BytesIO(out)).size, (24, 40))

    def test_invalid_exif_orientation_values_are_not_treated_as_rotated(self):
        f0_buf = io.BytesIO()
        Image.new("RGB", (24, 16), (100, 100, 100)).save(f0_buf, format="JPEG")
        base_jpg = f0_buf.getvalue()
        for bad in (0, 9, 999):
            with self.subTest(bad=bad):
                data = base_jpg[:2] + build_exif_app1(bad, little_endian=True) + base_jpg[2:]
                self.assertFalse(Vision._jpeg_exif_rotated(data))
                self.assertFalse(Vision._exif_rotated(data))
                self.assertIs(Vision.normalize(data), data)
        # EXIF 2.32 requires Count == 1 for Orientation (tag=0x0112, type=3); count=3 uses an external offset, not an inline value.
        bad_count = base_jpg[:2] + build_exif_app1(6, little_endian=True, count=3) + base_jpg[2:]
        self.assertIsNone(Vision._jpeg_exif_rotated(bad_count))
        self.assertFalse(Vision._exif_rotated(bad_count))
        self.assertIs(Vision.normalize(bad_count), bad_count)

    def test_too_big_pillow_fallback_uses_picture_formats_and_rejects_jpeg2000(self):
        seen = []
        real = Image.open

        def spy(*a, **kw):
            seen.append(kw.get("formats"))
            return real(*a, **kw)

        webp_data = self.sample("WEBP")
        self.assertIsNone(Vision._image_size_fast(webp_data))
        with mock.patch.object(Image, "open", spy):
            self.assertTrue(Vision._too_big(webp_data, (8, 8)))
            self.assertFalse(Vision._too_big(webp_data, (32, 32)))
        self.assertEqual(len(seen), 2)
        self.assertTrue(all(f == PICTURE_FORMATS for f in seen), seen)

        try:
            jp2_data = self.sample("JPEG2000")
        except (KeyError, OSError, ValueError):
            self.skipTest("this Pillow cannot write JPEG 2000")
        with mock.patch.object(Image.Image, "load", side_effect=AssertionError("JPEG 2000 decoder ran")):
            self.assertFalse(Vision._too_big(jp2_data, (4, 4)))

    def test_no_pillow_fallback_passes_through_rotated_jpeg_and_mpo_but_rejects_webp(self):
        rot_jpg = jpeg((40, 20), 6)
        f0_buf = io.BytesIO()
        asymmetric_rgb(40, 20).save(f0_buf, format="JPEG")
        f1_buf = io.BytesIO()
        Image.new("RGB", (16, 16), (0, 200, 0)).save(f1_buf, format="JPEG")
        rot_mpo = build_mpo_with_headers(f0_buf.getvalue(), f1_buf.getvalue(), orientation=8, with_embedded_thumb=True)
        webp_data = self.sample("WEBP")

        real_import = builtins.__import__

        def no_pil_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "PIL" or name.startswith("PIL."):
                raise ImportError("No module named 'PIL'")
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch.object(builtins, "__import__", side_effect=no_pil_import):
            self.assertIs(Vision.normalize(rot_jpg), rot_jpg)
            self.assertIs(Vision.normalize(rot_mpo), rot_mpo)
            # When max_size triggers _too_big, Pillow is still required to resize
            with self.assertRaises(ValueError):
                Vision.normalize(rot_jpg, max_size=(16, 16))
            with self.assertRaises(ValueError):
                Vision.normalize(webp_data)


if __name__ == "__main__":
    unittest.main()
