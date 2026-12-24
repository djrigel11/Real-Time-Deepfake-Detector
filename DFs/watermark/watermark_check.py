"""Digital-watermark / provenance verification.

Four independent signals (none is a magic bullet; they are fused with the CNN in src/detect.py):

1. Provenance signature  - a DCT quantisation-index-modulation (QIM) watermark that THIS project can embed
   (`WatermarkChecker.embed`) and later verify. Verification also yields a block-level *tamper map*:
   blocks whose hidden bits no longer match were edited after signing.
2. AI-generator metadata - generator names in EXIF / XMP / PNG text chunks and the IPTC "trainedAlgorithmicMedia" source type
   (only real metadata containers are read, never the compressed pixels; a bare C2PA credential is NOT treated as AI).
3. Known invisible watermarks - decodes the default Stable-Diffusion style watermark
   (needs the optional `invisible-watermark` package).
4. Spectral artefact score - upsampling peaks in the Fourier spectrum typical for GAN/diffusion decoders
   (weak, informational signal only).

Limitations: signature verification needs the original pixel grid (no crop/resize). It proves nothing about
images that were never signed.
"""
from __future__ import annotations
import hashlib
import zlib
from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from utils.config import WATERMARK_KEY

# Markers that identify an AI GENERATOR. Deliberately NOT listed (they caused false "AI-GENERATED" verdicts):
#   "c2pa"   - Content Credentials are also written by real CAMERAS (Leica, Sony, Pixel, Samsung) to prove a photo is authentic;
#              AI use is signalled by the digital-source-type value "trainedAlgorithmicMedia", which IS listed below
#   "openai", "imagen" - ordinary words ("imagen" is Spanish for "image" and appears in plain EXIF descriptions)
AI_MARKERS = [b"stable diffusion", b"stablediffusion", b"midjourney", b"dall-e", b"dall\xc2\xb7e", b"dalle",
              b"adobe firefly", b"sdxl", b"comfyui", b"automatic1111", b"novelai", b"cfg scale", b"sampler:",
              b"trainedalgorithmicmedia", b"compositewithtrainedalgorithmicmedia",
              b"leonardo.ai", b"ideogram", b"flux.1",
              b"google veo", b"veo 2", b"veo 3", b"veo-2", b"veo-3", b"runway gen", b"gen-3 alpha", b"kling ai", b"pika labs",
              b"luma dream machine", b"hailuo", b"openai sora", b"made with sora",
              # Google / Gemini: Content Credentials + XMP written by Gemini, Imagen, Veo and "Nano Banana" outputs.
              # NOT listed: bare "google" (Pixel cameras write C2PA too) and bare "imagen" (Spanish for "image").
              b"made with google ai", b"google ai", b"gemini", b"imagen 3", b"imagen 4", b"imagen-3", b"imagen-4",
              b"nano banana", b"nano-banana", b"synthid", b"compositesynthetic", b"google generative ai"]
SD_PAYLOAD = b"StableDiffusionV1"


@dataclass
class WatermarkReport:
    signature_present: bool = False
    signature_match: float = 0.0       # fraction of payload bits recovered (0.5 == random)
    tamper_ratio: float = 0.0          # fraction of blocks that are part of a spatial cluster of mismatching bits
    ai_metadata: list = field(default_factory=list)
    invisible_wm: str = ""
    visible_wm: str = ""               # visible generator logo found in the picture (e.g. the Gemini sparkle)
    visible_wm_score: float = 0.0
    visible_wm_box: tuple | None = None
    spectral_score: float = 0.0
    spectral_flag: bool = False
    notes: list = field(default_factory=list)
    tamper_map: np.ndarray | None = None

    def to_dict(self):
        d = asdict(self)
        d.pop("tamper_map", None)
        return d

    def summary(self) -> str:
        parts = []
        if self.signature_present:
            parts.append(f"provenance signature found ({self.signature_match:.0%} bits, {self.tamper_ratio:.1%} blocks altered)")
        if self.ai_metadata:
            parts.append("AI-generator metadata: " + ", ".join(self.ai_metadata[:3]))
        if self.invisible_wm:
            parts.append(f"invisible generator watermark '{self.invisible_wm}'")
        if self.visible_wm:
            parts.append(f"visible generator watermark: {self.visible_wm} (match {self.visible_wm_score:.2f})")
        if self.spectral_flag:
            parts.append(f"spectral upsampling peaks (score {self.spectral_score:.2f})")
        if parts:
            return "; ".join(parts)
        return ("no watermark or provenance markers found (Google SynthID is invisible and can only be verified by Google's own "
                "tools, so its absence here proves nothing)")


class WatermarkChecker:
    def __init__(self, key: str = WATERMARK_KEY, delta: float = 30.0, coef=(4, 3)):
        self.delta, self.coef = delta, coef
        digest = hashlib.sha256(key.encode()).digest()[:8]
        self.payload = np.unpackbits(np.frombuffer(digest, dtype=np.uint8))  # 64 bits

    # ------------------------------------------------------------ embed / extract (DCT-QIM)
    def _luma(self, bgr):
        ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        return ycc

    @staticmethod
    def _dct_basis() -> np.ndarray:
        """Orthonormal 8x8 DCT-II matrix (identical to cv2.dct on 8x8 blocks)."""
        k, n = np.arange(8)[:, None], np.arange(8)[None, :]
        D = np.sqrt(2 / 8) * np.cos((2 * n + 1) * k * np.pi / 16)
        D[0] /= np.sqrt(2)
        return D

    @staticmethod
    def _blocks(y: np.ndarray):
        """(H8, W8) luma -> (bh, bw, 8, 8) view of non-overlapping blocks (no Python loops)."""
        bh, bw = y.shape[0] // 8, y.shape[1] // 8
        return y[:bh * 8, :bw * 8].reshape(bh, 8, bw, 8).transpose(0, 2, 1, 3), bh, bw

    def embed(self, bgr: np.ndarray) -> np.ndarray:
        """Return a signed copy of the image (save it losslessly, e.g. PNG). Fully vectorised (was a per-block loop)."""
        ycc = self._luma(bgr)
        y = ycc[:, :, 0].astype(np.float64)
        blocks, bh, bw = self._blocks(y)
        D, d = self._dct_basis(), self.delta
        u, v = self.coef
        basis = np.outer(D[u], D[v])                                   # spatial pattern of coefficient (u, v)
        c = np.einsum("i,abij,j->ab", D[u], blocks, D[v])              # that coefficient for every block
        bits = self.payload[np.arange(bh * bw) % 64].reshape(bh, bw).astype(np.float64)
        c_new = np.round((c - bits * d / 2) / d) * d + bits * d / 2
        blocks = blocks + (c_new - c)[:, :, None, None] * basis        # inverse DCT of a one-coefficient change
        y[:bh * 8, :bw * 8] = blocks.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)
        ycc[:, :, 0] = np.clip(np.round(y), 0, 255)
        return cv2.cvtColor(ycc.astype(np.uint8), cv2.COLOR_YCrCb2BGR)

    def _extract(self, bgr):
        y = self._luma(bgr)[:, :, 0].astype(np.float64)
        blocks, bh, bw = self._blocks(y)
        D, d = self._dct_basis(), self.delta
        u, v = self.coef
        c = np.einsum("i,abij,j->ab", D[u], blocks, D[v]).ravel()
        d0 = np.abs(c - np.round(c / d) * d)
        d1 = np.abs(c - (np.round((c - d / 2) / d) * d + d / 2))
        return (d1 < d0).astype(np.uint8), (bh, bw)

    def verify_signature(self, bgr: np.ndarray):
        bits, (bh, bw) = self._extract(bgr)
        if len(bits) < 128:
            return False, 0.0, 0.0, None
        idx = np.arange(len(bits)) % 64
        votes = np.array([bits[idx == k].mean() for k in range(64)])
        recovered = (votes > 0.5).astype(np.uint8)
        match = float((recovered == self.payload).mean())
        mismatch = (bits != self.payload[idx]).astype(np.float32).reshape(bh, bw)
        raw_rate = float(mismatch.mean())
        # isolated mismatches are codec noise; edits show up as spatial clusters
        neigh = cv2.filter2D(mismatch, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_CONSTANT)
        cluster = float(((mismatch > 0) & (neigh >= 3)).mean())
        present = match >= 0.95 and raw_rate < 0.35
        return present, match, cluster, mismatch

    # ------------------------------------------------------------ other signals
    @staticmethod
    def metadata_blobs(raw: bytes | None) -> list:
        """Only the bytes that really are METADATA (JPEG APPn / COM segments, PNG text chunks, WebP EXIF / XMP chunks).
        The compressed pixel data is never searched: a short marker such as 'sdxl' can occur there by pure chance, and a
        blurry or noisy photo must never become 'AI-generated' because of random bytes."""
        if not raw or len(raw) < 12:
            return []
        out = []
        try:
            if raw[:2] == b"\xff\xd8":                                           # JPEG: walk the marker segments up to the scan
                i = 2
                while i + 4 <= len(raw):
                    if raw[i] != 0xFF:
                        break
                    m = raw[i + 1]
                    if m == 0xFF:
                        i += 1
                        continue
                    if m in (0xD8, 0x01) or 0xD0 <= m <= 0xD7:
                        i += 2
                        continue
                    if m in (0xDA, 0xD9):                                          # start of scan / end of image
                        break
                    n = int.from_bytes(raw[i + 2:i + 4], "big")
                    if n < 2:
                        break
                    if m == 0xFE or 0xE0 <= m <= 0xEF:
                        out.append(raw[i + 4:i + 2 + n])
                    i += 2 + n
            elif raw[:8] == b"\x89PNG\r\n\x1a\n":                                 # PNG: text chunks (tEXt / zTXt / iTXt) and eXIf
                i = 8
                while i + 8 <= len(raw):
                    n, t = int.from_bytes(raw[i:i + 4], "big"), raw[i + 4:i + 8]
                    body = raw[i + 8:i + 8 + n]
                    if t in (b"tEXt", b"eXIf", b"caBX"):                           # caBX = C2PA Content Credentials (JUMBF)
                        out.append(body)
                    elif t == b"zTXt" and b"\x00" in body:
                        out.append(zlib.decompress(body.split(b"\x00", 1)[1][1:], 15, 2_000_000))
                    elif t == b"iTXt":
                        parts = body.split(b"\x00", 1)
                        rest = parts[1] if len(parts) == 2 else b""
                        compressed = rest[:1] == b"\x01"
                        rest = rest[2:]                                            # skip compression flag + method
                        for _ in range(2):                                         # language tag, translated keyword
                            rest = rest.split(b"\x00", 1)[1] if b"\x00" in rest else b""
                        out.append(zlib.decompress(rest, 15, 2_000_000) if compressed else rest)
                    elif t == b"IDAT" or t == b"IEND":
                        if t == b"IEND":
                            break
                    i += 12 + n
            elif raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":                    # WebP: EXIF / XMP chunks
                i = 12
                while i + 8 <= len(raw):
                    t, n = raw[i:i + 4], int.from_bytes(raw[i + 4:i + 8], "little")
                    if t in (b"EXIF", b"XMP ", b"C2PA"):
                        out.append(raw[i + 8:i + 8 + n])
                    i += 8 + n + (n & 1)
        except Exception:                                                          # a damaged container must never break a scan
            pass
        return out

    @staticmethod
    def scan_metadata(raw: bytes | None) -> list:
        blob = b"\n".join(WatermarkChecker.metadata_blobs(raw)).lower()
        if not blob:
            return []
        return sorted({m.decode(errors="ignore") for m in AI_MARKERS if m in blob})

    @staticmethod
    def file_metadata_blobs(path: str, max_total: int = 8_000_000) -> list:
        """Metadata of a VIDEO file (MP4 / MOV / M4V / 3GP, ISO-BMFF): the moov/udta/meta/ilst atoms, XMP and 'uuid' boxes (this is
        where C2PA Content Credentials live). The media data ('mdat') is skipped, never searched. Pure Python, no FFmpeg needed.
        Returns [] for formats it does not understand or for a damaged file."""
        out, total = [], 0
        try:
            with open(path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                f.seek(4)
                if f.read(4) not in (b"ftyp", b"moov", b"free", b"skip", b"wide", b"mdat", b"styp"):
                    return []

                def walk(start, end, depth):
                    nonlocal total
                    pos = start
                    while pos + 8 <= end and total < max_total:
                        f.seek(pos)
                        hdr = f.read(8)
                        if len(hdr) < 8:
                            return
                        sz, typ, hl = int.from_bytes(hdr[:4], "big"), hdr[4:8], 8
                        if sz == 1:
                            sz, hl = int.from_bytes(f.read(8), "big"), 16
                        elif sz == 0:
                            sz = end - pos
                        if sz < hl:
                            return
                        stop = min(pos + sz, end)
                        body_start, body_len = pos + hl, max(0, stop - pos - hl)
                        if typ in (b"moov", b"udta", b"trak"):
                            if depth < 4:
                                walk(body_start, stop, depth + 1)
                        elif typ == b"meta":
                            f.seek(body_start)
                            blob = f.read(min(body_len, 2_000_000))
                            out.append(blob)
                            total += len(blob)
                        elif typ in (b"uuid", b"xml ", b"XMP_", b"ilst", b"cmt ", b"\xa9cmt", b"\xa9nam", b"\xa9too", b"\xa9swr"):
                            f.seek(body_start)
                            blob = f.read(min(body_len, 4_000_000))
                            out.append(blob)
                            total += len(blob)
                        pos += sz

                walk(0, size, 0)
        except Exception:                                   # unreadable / truncated file: no metadata, never an exception
            return out
        return out

    @staticmethod
    def video_c2pa_present(path: str) -> bool:
        blobs = WatermarkChecker.file_metadata_blobs(path)
        return any(b"c2pa" in b.lower() or b"jumb" in b.lower() for b in blobs)

    @staticmethod
    def scan_file_metadata(path: str) -> list:
        blob = b"\n".join(WatermarkChecker.file_metadata_blobs(path)).lower()
        return sorted({m.decode(errors="ignore") for m in AI_MARKERS if m in blob}) if blob else []

    @staticmethod
    def decode_invisible(bgr: np.ndarray) -> str:
        try:
            from imwatermark import WatermarkDecoder
            dec = WatermarkDecoder("bytes", len(SD_PAYLOAD) * 8)
            out = dec.decode(bgr, "dwtDct")
            return SD_PAYLOAD.decode() if out == SD_PAYLOAD else ""
        except Exception:
            return ""

    @staticmethod
    def spectral_artifact_score(bgr: np.ndarray) -> float:
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
        g = (g - g.mean()) * np.outer(np.hanning(256), np.hanning(256))
        mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(g))))
        yy, xx = np.indices(mag.shape)
        r = np.hypot(yy - 128, xx - 128).astype(int)
        prof = np.bincount(r.ravel(), mag.ravel()) / np.maximum(np.bincount(r.ravel()), 1)
        hf = prof[48:128]
        trend = np.polyval(np.polyfit(np.arange(len(hf)), hf, 2), np.arange(len(hf)))
        return float(np.max(hf - trend))

    # ------------------------------------------------------------ visible Gemini sparkle
    @staticmethod
    def _sparkle_template(size: int) -> np.ndarray:
        """Soft four-pointed star (concave sides) as an alpha mask in [0, 1]; the logo Gemini stamps bottom-right."""
        r = (size - 1) / 2.0
        yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
        u, v = np.abs(xx - r) / r, np.abs(yy - r) / r
        f = u ** 0.7 + v ** 0.7                                       # <= 1 inside the star
        return np.clip((1.0 - f) / 0.18, 0.0, 1.0).astype(np.float32)

    @staticmethod
    def detect_gemini_sparkle(bgr: np.ndarray, min_score: float = 0.72):
        """Looks for the visible Gemini sparkle (a translucent white four-point star close to the bottom-right corner; Gemini
        draws ~48 px at a 32 px margin on 1024 px images and 96 px at 64 px on larger ones, i.e. ~4.7 % / ~3.1 % of the
        shorter side). Multi-scale normalised cross-correlation on the corner only, then three sanity checks (position,
        brighter-than-surroundings, symmetry). Returns (found, score, (x, y, w, h)).
        It only works while the logo is still in the picture: cropping it off, or a very bright background, hides it.
        The invisible SynthID watermark is a different thing and cannot be decoded here."""
        try:
            h, w = bgr.shape[:2]
            m = min(h, w)
            if m < 256:
                return False, 0.0, None
            side = int(0.22 * m)
            y0, x0 = h - side, w - side
            gray = cv2.cvtColor(bgr[y0:, x0:], cv2.COLOR_BGR2GRAY).astype(np.float32)
            best = (0.0, None)
            for s in sorted({int(round(m * k)) | 1 for k in np.geomspace(0.028, 0.10, 14)}):
                if s + 4 >= side:
                    continue
                tpl = WatermarkChecker._sparkle_template(s)
                res = cv2.matchTemplate(gray, tpl, cv2.TM_CCOEFF_NORMED)
                _, mx, _, loc = cv2.minMaxLoc(res)
                if mx <= best[0]:
                    continue
                cx, cy = loc[0] + s / 2.0, loc[1] + s / 2.0                    # star centre inside the corner crop
                off_x, off_y = side - cx, side - cy                             # distance of the centre from the right / bottom edge
                if not (0.02 * m <= off_x <= 0.10 * m and 0.02 * m <= off_y <= 0.10 * m):
                    continue
                patch = gray[loc[1]:loc[1] + s, loc[0]:loc[0] + s]
                inside = float(patch[tpl > 0.8].mean()) if (tpl > 0.8).any() else 0.0
                outside = float(patch[tpl < 0.05].mean()) if (tpl < 0.05).any() else 255.0   # patch corners, outside the star
                if inside - outside < 10.0:                                      # the logo is lighter than its surroundings
                    continue
                sym = float(np.corrcoef(patch.ravel(), patch[::-1, ::-1].ravel())[0, 1])
                symh = float(np.corrcoef(patch.ravel(), patch[:, ::-1].ravel())[0, 1])
                if min(sym, symh) < 0.6:                                         # a four-point star is mirror-symmetric
                    continue
                best = (float(mx), (int(x0 + loc[0]), int(y0 + loc[1]), int(s), int(s)))
            return best[0] >= min_score, best[0], best[1]
        except Exception:                                                        # a scan must never fail because of this check
            return False, 0.0, None

    # ------------------------------------------------------------ public API
    def check(self, bgr: np.ndarray, raw: bytes | None = None, check_signature: bool = True, path: str | None = None) -> WatermarkReport:
        """`path`: the original VIDEO file - its container metadata (MP4/MOV atoms, XMP, C2PA boxes) is scanned in place of `raw`."""
        rep = WatermarkReport()
        if check_signature:
            present, match, tamper, tmap = self.verify_signature(bgr)
            rep.signature_present, rep.signature_match, rep.tamper_ratio, rep.tamper_map = present, match, tamper, tmap
        rep.ai_metadata = self.scan_file_metadata(path) if path else self.scan_metadata(raw)
        if path and not rep.ai_metadata and self.video_c2pa_present(path):
            rep.notes.append("C2PA content credentials found; they do not declare AI generation (cameras sign real footage the same way)")
        rep.invisible_wm = self.decode_invisible(bgr)
        if path is None:                                                  # still images only (a video frame is re-encoded)
            ok, sc, box = self.detect_gemini_sparkle(bgr)
            if ok:
                rep.visible_wm, rep.visible_wm_score, rep.visible_wm_box = "Gemini sparkle logo", sc, box
        rep.spectral_score = self.spectral_artifact_score(bgr)
        rep.spectral_flag = rep.spectral_score > 0.6
        if not check_signature:
            rep.notes.append("signature check skipped (lossy video frame)")
        return rep


if __name__ == "__main__":  # python -m watermark.watermark_check embed in.png out.png | verify img
    import sys
    wc = WatermarkChecker()
    if len(sys.argv) >= 4 and sys.argv[1] == "embed":
        cv2.imwrite(sys.argv[3], wc.embed(cv2.imread(sys.argv[2])))
        print("signed ->", sys.argv[3])
    elif len(sys.argv) >= 3 and sys.argv[1] == "verify":
        img = cv2.imread(sys.argv[2])
        print(wc.check(img, open(sys.argv[2], "rb").read()).summary())
    else:
        print(__doc__)
