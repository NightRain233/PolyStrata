"""Moved out of serve/server.py (file split): the resident vision encoder subsystem. `serve.server` imports these
names back, so every caller and test still reaches them as `serve.server.<name>`."""
from __future__ import annotations

import base64
import collections
import contextlib
import errno
import hashlib
import http.client
import ipaddress
import math
import os
import platform
import queue
import re
import socket
import ssl
import stat
import struct
import sys
import threading
import time
import uuid
from http.client import HTTPException
from pathlib import Path
from urllib.parse import urljoin, urlsplit

from serve.server_parts.base import _srv
from serve.server_parts.vision_shm import VisionShmEntry as _VisionShmEntry


IMAGE_URL_MAX = 32 << 20        # an image URL is read up to this (the web app attaches pictures of up to 20 MB)
IMAGE_URL_MAX_REDIRECTS = 5
IMAGE_URL_CONNECT_TIMEOUT = 15.0
IMAGE_URL_READ_TIMEOUT = 30.0
IMAGE_URL_TIMEOUT = 60.0
IMAGE_URL_CHUNK_BYTES = 65536

_NON_PUBLIC_IMAGE_V4 = (
    ipaddress.IPv4Network("0.0.0.0/8"),          # unspecified / "this" network
    ipaddress.IPv4Network("10.0.0.0/8"),         # RFC 1918 private
    ipaddress.IPv4Network("100.64.0.0/10"),      # RFC 6598 CGNAT / shared address space
    ipaddress.IPv4Network("127.0.0.0/8"),        # loopback
    ipaddress.IPv4Network("169.254.0.0/16"),     # link-local / cloud instance metadata (IMDS)
    ipaddress.IPv4Network("172.16.0.0/12"),      # RFC 1918 private
    ipaddress.IPv4Network("192.0.0.0/24"),       # IETF protocol assignments
    ipaddress.IPv4Network("192.0.2.0/24"),       # TEST-NET-1
    ipaddress.IPv4Network("192.168.0.0/16"),     # RFC 1918 private
    ipaddress.IPv4Network("198.18.0.0/15"),      # benchmarking
    ipaddress.IPv4Network("198.51.100.0/24"),    # TEST-NET-2
    ipaddress.IPv4Network("203.0.113.0/24"),     # TEST-NET-3
    ipaddress.IPv4Network("224.0.0.0/4"),        # multicast
    ipaddress.IPv4Network("240.0.0.0/4"),        # reserved / broadcast
)
_NON_PUBLIC_IMAGE_V6 = (
    ipaddress.IPv6Network("::/128"),             # unspecified
    ipaddress.IPv6Network("::1/128"),            # loopback
    ipaddress.IPv6Network("64:ff9b::/96"),       # NAT64 well-known prefix
    ipaddress.IPv6Network("64:ff9b:1::/48"),     # NAT64 local-use prefix
    ipaddress.IPv6Network("100::/64"),           # discard
    ipaddress.IPv6Network("2001:db8::/32"),      # documentation
    ipaddress.IPv6Network("fc00::/7"),           # unique local (ULA)
    ipaddress.IPv6Network("fe80::/10"),          # link-local
    ipaddress.IPv6Network("ff00::/8"),           # multicast
)
_URL_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")


def _is_data_url(source: str) -> bool:
    return isinstance(source, str) and source.lower().startswith("data:")


def _is_http_url(source: str) -> bool:
    return isinstance(source, str) and source.lower().startswith(("http://", "https://"))


def _is_tool_media_ref(source: str) -> bool:
    return isinstance(source, str) and source.startswith("strata-tool-media:")


def _is_vision_shm_url(source: str) -> bool:
    return isinstance(source, str) and source.startswith("vision_shm://")


def _is_public_image_ip(addr) -> bool:
    """True only when `addr` is a globally routable unicast IP (rejects private, loopback, link-local/IMDS,
    CGNAT, multicast, reserved, unspecified, NAT64, Teredo, scoped IPv6, and non-public IPv4-mapped IPv6)."""
    if isinstance(addr, str):
        if "%" in addr:
            return False
        try:
            addr = ipaddress.ip_address(addr)
        except ValueError:
            return False
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            return _is_public_image_ip(addr.ipv4_mapped)
        if addr.sixtofour is not None:
            return _is_public_image_ip(addr.sixtofour)
        if addr.teredo is not None:
            return False
        if any(addr in net for net in _NON_PUBLIC_IMAGE_V6):
            return False
    else:
        if any(addr in net for net in _NON_PUBLIC_IMAGE_V4):
            return False
    return (
        addr.is_global
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def _resolve_public_image_addrs(hostname: str, port: int) -> list[tuple]:
    """Resolve `hostname:port` and verify every returned IP is globally routable before any socket connects.
    IP literals are validated directly without invoking DNS."""
    if "%" in hostname:
        raise ValueError("the image URL points to a non-public address, which is not allowed")
    try:
        literal = ipaddress.ip_address(hostname)
    except ValueError:
        literal = None
    if literal is not None:
        if not _srv()._is_public_image_ip(literal):
            raise ValueError("the image URL points to a non-public address, which is not allowed")
        if isinstance(literal, ipaddress.IPv6Address):
            return [(socket.AF_INET6, socket.SOCK_STREAM, 0, "", (str(literal), port, 0, 0))]
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", (str(literal), port))]
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    except OSError as e:
        raise ValueError(f"the image URL could not be read: {e}") from None
    if not infos:
        raise ValueError("the image URL host could not be resolved")
    out: list[tuple] = []
    seen: set[tuple] = set()
    for info in infos:
        family, socktype, proto, canon, sockaddr = info
        ip = sockaddr[0]
        if not _srv()._is_public_image_ip(ip):
            raise ValueError("the image URL points to a non-public address, which is not allowed")
        key = (family, socktype, proto, sockaddr)
        if key not in seen:
            seen.add(key)
            out.append((family, socktype, proto, canon, sockaddr))
    return out


def _connect_pinned_addrs(addrs: list[tuple], timeout: float) -> socket.socket:
    """Connect directly to one of the pre-validated resolved socket addresses without a second DNS lookup."""
    last_err: OSError | None = None
    for family, socktype, proto, _canon, sockaddr in addrs:
        sock = None
        try:
            sock = socket.socket(family, socktype, proto)
            sock.settimeout(timeout)
            sock.connect(sockaddr)
            return sock
        except OSError as e:
            last_err = e
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
    raise last_err or OSError("could not connect to image URL host")


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host: str, port: int, addrs: list[tuple], timeout: float):
        super().__init__(host, port=port, timeout=timeout)
        self._pinned_addrs = addrs

    def connect(self):
        self.sock = _srv()._connect_pinned_addrs(self._pinned_addrs, self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int, addrs: list[tuple], timeout: float, context: ssl.SSLContext):
        super().__init__(host, port=port, timeout=timeout, context=context)
        self._pinned_addrs = addrs

    def connect(self):
        raw_sock = _srv()._connect_pinned_addrs(self._pinned_addrs, self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self.host)
        except Exception:
            try:
                raw_sock.close()
            except OSError:
                pass
            raise


def image_dirs_of(*values) -> list[Path]:
    """Normalize opt-in allowlisted local directories for HTTP API image paths (default empty = disabled)."""
    out: list[Path] = []
    seen: set[str] = set()
    for value in values:
        if value is None or value == "" or value == []:
            continue
        items = [value] if isinstance(value, (str, Path)) else value
        if not isinstance(items, (list, tuple)) or not all(isinstance(x, (str, Path)) for x in items):
            raise ValueError("allow_image_dirs: expected a directory path or a list of directory paths")
        for raw in items:
            s = str(raw).strip()
            if not s or "\x00" in s or _srv().network_path(s):
                raise ValueError(f"allow_image_dirs: {raw!r} is not a valid local directory path")
            resolved = os.path.realpath(os.path.expanduser(s))
            key = os.path.normcase(resolved)
            if key not in seen:
                seen.add(key)
                out.append(Path(resolved))
    return out


def _parse_local_image_path(source: str) -> str:
    """Extract a local filesystem path from `source` without touching the filesystem, rejecting network paths
    and non-file URI schemes."""
    if not isinstance(source, str) or not source or "\x00" in source:
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
    is_file_uri = source.lower().startswith("file://")
    if not is_file_uri and _URL_SCHEME_RE.match(source):
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
    path = source[7:] if is_file_uri else source
    # refused before anything looks at the path: file://host/share/x.png is \\host\share\x.png ("file://C:/x.png",
    # a drive, is a client's spelling of file:///C:/x.png)
    host = re.split(r"[/\\]", path, maxsplit=1)[0] if is_file_uri else ""
    if _srv().network_path(path) or host and not re.fullmatch(r"[A-Za-z]:|localhost", host, re.IGNORECASE):
        raise ValueError("an image file must be on this computer: network paths (\\\\host\\share, //host/share, "
                         "file://host/...) are not read")
    if is_file_uri and host.lower() == "localhost" and path[len(host):len(host) + 1] in ("/", "\\"):
        path = path[len(host):]
    if not path or "\x00" in path:
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
    return path


def _validate_local_image_path(source: str, *, allowed_dirs: list[Path]) -> str:
    """Verify a local image path resolves strictly inside one of `allowed_dirs` without probing whether paths
    outside `allowed_dirs` exist."""
    path = _parse_local_image_path(source)
    real_target = Path(os.path.normcase(os.path.realpath(path)))
    inside = False
    for d in allowed_dirs:
        base = Path(os.path.normcase(os.path.realpath(str(d))))
        try:
            if real_target != base and real_target.is_relative_to(base):
                inside = True
                break
        except ValueError:
            continue
    if not inside:
        raise ValueError("local image file path is not inside an allowed image directory")
    try:
        lst = os.lstat(path)
    except FileNotFoundError:
        return path
    except OSError:
        return path
    if stat.S_ISLNK(lst.st_mode):
        raise ValueError("local image symlinks are not allowed")
    return path


def _read_local_image_file(path: str, *, max_bytes: int | None = None) -> bytes:
    """Safely read a regular local image file without following symlinks at the target, checking size via fstat
    before reading and capping the read at `max_bytes` (default IMAGE_URL_MAX)."""
    limit = _srv().IMAGE_URL_MAX if max_bytes is None else max_bytes
    too_big = (f"the image file is over {limit >> 20} MiB" if limit >= (1 << 20)
               else f"the image file is over {limit} bytes")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
    if not hasattr(os, "O_NOFOLLOW"):
        try:
            lst = os.lstat(path)
        except (FileNotFoundError, NotADirectoryError):
            raise ValueError("an image must be a data: URL, an http(s) URL or a local file path") from None
        except OSError as e:
            raise ValueError(f"the image could not be read from {path} ({e})") from None
        if stat.S_ISLNK(lst.st_mode):
            raise ValueError("the image could not be read: symlinks are not allowed")
        if not stat.S_ISREG(lst.st_mode):
            raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
    try:
        fd = os.open(path, flags)
    except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path") from None
    except OSError as e:
        if e.errno == errno.ELOOP:
            raise ValueError("the image could not be read: symlinks are not allowed") from None
        raise ValueError(f"the image could not be read from {path} ({e})") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            fd = -1
            raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")
        if st.st_size > limit:
            os.close(fd)
            fd = -1
            raise ValueError(too_big)
        buf = bytearray()
        fp = os.fdopen(fd, "rb")
        fd = -1
        with fp:
            while True:
                need = (limit + 1) - len(buf)
                if need <= 0:
                    raise ValueError(too_big)
                chunk = fp.read(min(_srv().IMAGE_URL_CHUNK_BYTES, need))
                if not chunk:
                    break
                buf.extend(chunk)
                if len(buf) > limit:
                    raise ValueError(too_big)
        return bytes(buf)
    except ValueError:
        raise
    except OSError as e:
        raise ValueError(f"the image could not be read from {path} ({e})") from None
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


_GGUF_MAX_KV = 4096
_GGUF_MAX_TENSORS = 4096
_GGUF_MAX_STR_BYTES = 1 << 20
_GGUF_MAX_PROJ_STR_BYTES = 128
_GGUF_MAX_ARRAY_BUDGET = 65536
_GGUF_MAX_F32_2D_BYTES = 64 * (1 << 20)
_GGUF_MAX_COMPACT_Q8_FILE_BYTES = 700 * (1 << 20)
_GGUF_SCALAR_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}
_GGUF_COMPACT_Q8_ALLOWED_TYPES = (0, 1, 8)  # GT_F32, GT_F16, GT_Q8_0 (rejects GT_BF16=30 and unknown types)


def _is_apple10_darwin() -> bool:
    """True only on macOS 26+ when sysctl reports an Apple M5 series chip (gen == 5, apple10)."""
    if _srv().sys.platform != "darwin":
        return False
    try:
        mac_ver = (platform.mac_ver()[0] or "").strip()
        mac_major = int(mac_ver.split(".", 1)[0])
    except (ValueError, IndexError, TypeError, AttributeError):
        return False
    if mac_major < 26:
        return False
    try:
        proc = _srv().subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, _srv().subprocess.SubprocessError):
        return False
    if getattr(proc, "returncode", 1) != 0:
        return False
    brand = (getattr(proc, "stdout", "") or "").strip()
    if not brand:
        return False
    try:
        from strata_control.mac_fit import parse_apple_chip
        parsed = parse_apple_chip(brand)
    except Exception:                                  # noqa: BLE001
        return False
    return isinstance(parsed, dict) and parsed.get("gen") == 5 and parsed.get("gpu_family") == "apple10"


def _gguf_read_exact(f, n: int) -> bytes | None:
    if n < 0:
        return None
    data = f.read(n)
    return data if len(data) == n else None


def _gguf_skip(f, n: int, file_size: int) -> bool:
    if n < 0:
        return False
    pos = f.tell()
    if n > file_size - pos:
        return False
    f.seek(pos + n)
    return True


def _gguf_skip_string(f, file_size: int) -> bool:
    raw = _gguf_read_exact(f, 8)
    if raw is None:
        return False
    (length,) = struct.unpack("<Q", raw)
    if length > _GGUF_MAX_STR_BYTES:
        return False
    return _gguf_skip(f, length, file_size)


def _gguf_read_string(f, max_len: int) -> str | None:
    raw = _gguf_read_exact(f, 8)
    if raw is None:
        return None
    (length,) = struct.unpack("<Q", raw)
    if length > max_len:
        return None
    data = _gguf_read_exact(f, length)
    if data is None:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def _gguf_read_kv_key(f, file_size: int, max_capture_len: int = 64) -> tuple[bool, str | None]:
    raw = _gguf_read_exact(f, 8)
    if raw is None:
        return False, None
    (length,) = struct.unpack("<Q", raw)
    if length > _GGUF_MAX_STR_BYTES:
        return False, None
    if length <= max_capture_len:
        data = _gguf_read_exact(f, length)
        if data is None:
            return False, None
        try:
            return True, data.decode("utf-8")
        except UnicodeDecodeError:
            return False, None
    return _gguf_skip(f, length, file_size), None


def _gguf_skip_value(f, vtype: int, file_size: int, array_budget: list[int]) -> bool:
    scalar = _GGUF_SCALAR_SIZES.get(vtype)
    if scalar is not None:
        return _gguf_skip(f, scalar, file_size)
    if vtype == 8:  # string
        return _gguf_skip_string(f, file_size)
    if vtype == 9:  # array (flat only; nested arrays rejected to match gguf_lite.cpp)
        hdr = _gguf_read_exact(f, 12)
        if hdr is None:
            return False
        elem_type, count = struct.unpack("<IQ", hdr)
        if elem_type == 9 or count > array_budget[0]:
            return False
        array_budget[0] -= count
        elem_sz = _GGUF_SCALAR_SIZES.get(elem_type)
        if elem_sz is not None:
            return _gguf_skip(f, count * elem_sz, file_size)
        if elem_type != 8:
            return False
        for _ in range(count):
            if not _gguf_skip_string(f, file_size):
                return False
        return True
    return False


def _mmproj_is_compact_q8_gguf(path) -> bool:
    """Strictly bounded GGUF v2/v3 header check: True iff the projector matches the Apple10 compact
    Q8_0 Qwen path (clip, has_vision_encoder, use_gelu, qwen3vl_merger priority matching
    vit_geometry_from_gguf), file size <= 700 MiB, at least one 2D+ matrix is Q8_0 (row width and
    element count divisible by 32), every 2D+ matrix is F32/F16/Q8_0, and 2D+ F32 <= 64 MiB."""
    if not path:
        return False
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            file_size = f.tell()
            if file_size <= 0 or file_size > _GGUF_MAX_COMPACT_Q8_FILE_BYTES:
                return False
            f.seek(0)
            hdr = _gguf_read_exact(f, 24)
            if hdr is None:
                return False
            magic, version, tensor_count, kv_count = struct.unpack("<4sIQQ", hdr)
            if magic != b"GGUF" or version not in (2, 3):
                return False
            if tensor_count == 0 or tensor_count > _GGUF_MAX_TENSORS or kv_count > _GGUF_MAX_KV:
                return False
            arch: str | None = None
            has_vision_encoder: bool | None = None
            use_gelu: bool | None = None
            proj_primary: str | None = None
            proj_vision: str | None = None
            array_budget = [_GGUF_MAX_ARRAY_BUDGET]
            for _ in range(kv_count):
                ok, key = _gguf_read_kv_key(f, file_size)
                if not ok:
                    return False
                vt_raw = _gguf_read_exact(f, 4)
                if vt_raw is None:
                    return False
                (vtype,) = struct.unpack("<I", vt_raw)
                if key in ("general.architecture", "clip.projector_type", "clip.vision.projector_type"):
                    if vtype != 8:
                        return False
                    val = _gguf_read_string(f, _GGUF_MAX_PROJ_STR_BYTES)
                    if val is None:
                        return False
                    if key == "general.architecture":
                        arch = val
                    elif key == "clip.projector_type":
                        proj_primary = val
                    else:
                        proj_vision = val
                elif key in ("clip.has_vision_encoder", "clip.use_gelu"):
                    if vtype != 7:
                        return False
                    b_raw = _gguf_read_exact(f, 1)
                    if b_raw is None or b_raw[0] not in (0, 1):
                        return False
                    b_val = b_raw[0] == 1
                    if key == "clip.has_vision_encoder":
                        has_vision_encoder = b_val
                    else:
                        use_gelu = b_val
                elif not _gguf_skip_value(f, vtype, file_size, array_budget):
                    return False
            if (
                arch != "clip"
                or has_vision_encoder is not True
                or use_gelu is not True
                or (proj_primary or proj_vision) != "qwen3vl_merger"
            ):
                return False
            any_q8_2d = False
            f32_2d_bytes = 0
            for _ in range(tensor_count):
                if not _gguf_skip_string(f, file_size):
                    return False
                nd_raw = _gguf_read_exact(f, 4)
                if nd_raw is None:
                    return False
                (n_dims,) = struct.unpack("<I", nd_raw)
                if n_dims < 1 or n_dims > 8:
                    return False
                dims_raw = _gguf_read_exact(f, 8 * n_dims)
                if dims_raw is None:
                    return False
                dims = struct.unpack(f"<{n_dims}Q", dims_raw)
                if any(d <= 0 for d in dims):
                    return False
                tail = _gguf_read_exact(f, 12)
                if tail is None:
                    return False
                ggml_type, _offset = struct.unpack("<IQ", tail)
                if n_dims >= 2:
                    if ggml_type not in _GGUF_COMPACT_Q8_ALLOWED_TYPES:
                        return False
                    if ggml_type == 0:
                        f32_2d_bytes += math.prod(dims) * 4
                        if f32_2d_bytes > _GGUF_MAX_F32_2D_BYTES:
                            return False
                    elif ggml_type == 8:
                        if dims[0] % 32 != 0 or math.prod(dims) % 32 != 0:
                            return False
                        any_q8_2d = True
            return any_q8_2d
    except (OSError, struct.error, ValueError, TypeError):
        return False


def card_free_mib(index: int | None, amd: bool = False) -> int | None:
    """Free memory of one card in MiB, from the backend's reader (NVML, the amdgpu files; an integrated Intel GPU: what the system can still give
    it, #6448) through telemetry.free_vram_mib; None when it cannot be read (nothing is refused for that)."""
    try:
        from serve.telemetry import free_vram_mib
        return free_vram_mib(int(index or 0), amd=amd)
    except Exception:                                  # noqa: BLE001
        return None


class Vision:
    """The resident image encoder: `strata-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    lines and writes each image's embeddings; results are cached by the image's hash, so a conversation that
    sends the same picture again (every turn, with most clients) encodes it once."""

    @staticmethod
    def work_dir() -> Path:
        """#480: the directory for the encoder's files.  The engine reads the embeddings file named in a `GENI` line
        and the encoder the output named in an `ENC <image> <out>` line, both split at spaces, so a space in the path
        (a %TEMP% under a user name with a space) broke every image.  The system temp directory is used while its path
        has no space, then the working directory, then the system drive's root; the plain temp directory is the last
        resort (the encoder's own files are then named relative to it, see `_start`)."""
        for parent in (None, Path.cwd(), Path(_srv().os.environ.get("SystemDrive", "C:") + _srv().os.sep)):
            try:
                d = Path(_srv().tempfile.mkdtemp(prefix="strata-vision-", dir=parent))
            except OSError:
                continue                                       # not writable, or no such drive
            if " " not in str(d):
                return d
            try:
                d.rmdir()                                      # just created, so still empty
            except OSError:
                pass
        return Path(_srv().tempfile.mkdtemp(prefix="strata-vision-"))

    @staticmethod
    def elastic_of(cfg: dict) -> bool:
        """Whether the encoder starts with the first picture and stops after elastic_idle_s without one.  On the GPU
        it is opt-in (the vision section's "elastic": true, with the config's "vram_elastic"), and while it runs the
        engine's expert cache keeps elastic_mib of VRAM free for it (Service._vision_up / _vision_idle_down).  On the
        CPU it is the default ("elastic": false keeps it running): Qwen3.6's encoder holds 1.08 GiB of RAM and starts
        in 1 to 2 s."""
        return cfg.get("elastic") is True or ("elastic" not in cfg and not cfg.get("gpu"))

    def __init__(self, cfg: dict, log=None, env: dict | None = None, lazy: bool = False, *, allow_win8g_default: bool = True):
        args = self.reader_args(cfg)
        self.max_size = self.max_size_of(cfg.get("max_size"))   # opt-in: pictures larger than this box are scaled down
        self.dir = self.work_dir()
        self.spawn = (args, log, env)                   # to start it again after an unload
        # AMD: the GPU reader (strata-vision-hip) has the CPU reader (strata-vision, same program, no GPU runtime) to
        # fall back on when it does not start; _start switches to it by itself
        # the NVIDIA reader (strata-vision) is the CPU reader too, without --gpu: a GPU reader that does not start, resident or on demand, reads on the
        # processor instead of ending the launch (owner, 2026-11-10); the person's image limit stays
        cpu = _srv().vision_reader.cpu_fallback(cfg, same_program=True)
        self.fallback = (self.reader_args(cpu), log, env) if cpu else None
        self.gpu_spawn, self.cpu_spawn = self.spawn, self.fallback   # an on-demand reader tries the GPU one again at every start
        self.on_cpu = False                             # the CPU reader is what runs (the GPU one did not start, or there was no room)
        self.cpu_only = not cfg.get("gpu")              # a CPU reader by choice: an on-demand start asks the expert cache for nothing
        self.cpu_note = None                            # why, in words for the person (strata_control/reader_room.py), when the card had no room
        self.reader = None                              # "own" (PolyStrata's) or "mtmd" (llama.cpp's) from the READY line; None for an older reader
        self.caps: set[str] = set()
        self.supports_shm = False
        self.supports_overview = False
        self._in_shm: VisionShmIn | None = None
        self.proc = None
        self.stopped = True
        self.lock = threading.Lock()
        self._start_lock = threading.Lock()
        self._ready_event = threading.Event()
        self._ready_event.set()
        self._start_error: BaseException | None = None
        self._start_aborted = False
        self._start_thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None
        self._closed = False
        self.frame_store = _srv().vision_preencode.FrameStore()
        self.cache: dict[str, tuple[Path, int]] = {}
        self.grid_cache: collections.OrderedDict[str, tuple[int, int]] = collections.OrderedDict()
        self.meta_cache: collections.OrderedDict[str, tuple[int, int, int]] = collections.OrderedDict()
        # opt-in (the vision section's "elastic": true, with the config's "vram_elastic"): the encoder starts with the
        # first picture and stops after elastic_idle_s without one; while it runs, the engine's expert cache keeps
        # elastic_mib of VRAM free for it (Service._vision_up / _vision_idle_down)
        self._vision_cfg = dict(cfg)
        self._vision_env = env
        self.max_tokens = self.token_limit(cfg)
        self.on_cpu = not cfg.get("gpu")
        self.elastic = self.elastic_of(cfg)
        self.elastic_mib, probed_win8g = self._elastic_ask_mib_with_tier(
            cfg, self.max_tokens, env=env, allow_win8g_default=allow_win8g_default
        )
        exe_name = re.split(r"[\\/:]", str(cfg.get("exe") or ""))[-1].lower()
        fh_env = _srv()._parse_tri_bool_env("STRATA_VISION_CUDA_FAST_HANDOFF", _srv()._effective_env(cfg, env))
        if (
            fh_env is None
            and allow_win8g_default
            and self.elastic
            and cfg.get("gpu") is True
            and exe_name in (_srv().vision_reader.CPU_READER, _srv().vision_reader.CPU_READER + ".exe")
        ):
            self._cuda_fast_handoff_default = bool(
                probed_win8g if probed_win8g is not None else _srv()._is_win_sm120_8g_wddm_gpu(cfg, env)
            )
        else:
            self._cuda_fast_handoff_default = False
        self.elastic_idle_s = float(cfg.get("elastic_idle_s") or 120)
        self.elastic_release_after_encode = cfg.get("elastic_release_after_encode") is True
        if not lazy and not self.elastic:
            self._start()

    # What a picture may become when the config does not say (setup writes the same numbers, setup.VISION): an old, hand-edited or migrated
    # config without vision.max_tokens left the reader unclamped, and #3690 saw one picture become 93,700 image tokens (I7).  A key that is
    # there is the person's: 0 means no limit, as before.
    DEFAULT_MAX_TOKENS = {"gpu": 1024, "cpu": 300}

    @staticmethod
    def _elastic_ask_mib_with_tier(
        cfg: dict, max_tokens: int, *, env: dict | None = None, allow_win8g_default: bool = True
    ) -> tuple[int, bool | None]:
        """Compute `(elastic_mib, probed_win8g)` with at most one nvidia-smi probe."""
        if cfg.get("elastic_mib"):
            return int(cfg["elastic_mib"]), None
        if _srv().sys.platform == "darwin":
            mmproj = cfg.get("mmproj")
            try:
                mm_bytes = _srv().os.path.getsize(mmproj) if mmproj else 0
            except (OSError, TypeError):
                mm_bytes = 0
            if mm_bytes <= 0:
                return 1024, None
            if cfg.get("gpu") is True and 0 < max_tokens <= 1024 and mm_bytes <= _GGUF_MAX_COMPACT_Q8_FILE_BYTES:
                exe_name = re.split(r"[\\/:]", str(cfg.get("exe") or ""))[-1].lower()
                eff_env = _srv()._effective_env(cfg, env)
                no_mpp = _srv()._env_lookup("STRATA_VIT_NO_MPP", eff_env) is not None
                force_m3_raw = _srv()._env_lookup("STRATA_METAL_FORCE_M3", eff_env)
                force_m3 = (force_m3_raw or "").strip().lower() in ("1", "on", "true", "yes")
                q8_expand = _srv()._env_lookup("STRATA_VIT_Q8_EXPAND", eff_env) not in (None, "", "0")
                autotune_raw = _srv()._env_lookup("STRATA_METAL_AUTOTUNE", eff_env)
                autotune_off = (autotune_raw or "").strip().lower() in ("0", "off", "false", "no")
                if (
                    exe_name == _srv().vision_reader.CPU_READER.lower()
                    and not no_mpp
                    and not force_m3
                    and not q8_expand
                    and not autotune_off
                    and _srv().os.path.isfile(mmproj)
                    and _is_apple10_darwin()
                    and _mmproj_is_compact_q8_gguf(mmproj)
                ):
                    return 512, None
            mm_mib = math.ceil(mm_bytes / (1 << 20))
            eff_tokens = 16384 if max_tokens <= 0 else int(max_tokens)
            extra_mib = max(0, math.ceil((eff_tokens - 1024) / 1024.0)) * 128
            need = mm_mib + 320 + extra_mib
            rounded = ((need + 63) // 64) * 64
            return max(1024, rounded), None
        win8g: bool | None = None
        if cfg.get("gpu") is True:
            eff_env = _srv()._effective_env(cfg, env)
            exe_name = re.split(r"[\\/:]", str(cfg.get("exe") or ""))[-1].lower()
            q8_expand = _srv()._env_lookup("STRATA_VIT_Q8_EXPAND", eff_env) not in (None, "", "0")
            if exe_name in (_srv().vision_reader.CPU_READER, _srv().vision_reader.CPU_READER + ".exe"):
                mmproj = cfg.get("mmproj")
                try:
                    mm_bytes = _srv().os.path.getsize(mmproj) if mmproj else 0
                except (OSError, TypeError):
                    mm_bytes = 0
                mm_mib = math.ceil(mm_bytes / (1 << 20)) if mm_bytes > 0 else 0
                if mm_mib > 1024:
                    eff_w = (2 * mm_mib) if q8_expand else mm_mib
                    eff_tokens = 16384 if max_tokens <= 0 else int(max_tokens)
                    extra_mib = max(0, math.ceil((eff_tokens - 1024) / 1024.0)) * 96
                    need = eff_w + 768 + 128 + extra_mib
                    rounded = ((need + 63) // 64) * 64
                    return max(2048, rounded), win8g
                if not q8_expand and mm_mib >= 512:
                    ov = _srv()._parse_tri_bool_env("STRATA_VISION_CUDA_ELASTIC_BUDGET", eff_env)
                    if ov is True:
                        budget_on = True
                    elif ov is None and allow_win8g_default:
                        win8g = _srv()._is_win_sm120_8g_wddm_gpu(cfg, env)
                        budget_on = win8g
                    else:
                        budget_on = False
                    if budget_on:
                        eff_tokens = 16384 if max_tokens <= 0 else int(max_tokens)
                        # Measured on CUDA (BF16 861 MiB -> 1,702 MiB @ 1024 tok; Q8_0 586 MiB -> 1,498 MiB @ 1024 tok):
                        # weights + ~680 MiB CUDA ctx/cuBLAS + ~200 MiB base work buffers + 80 MiB per extra 1K tokens
                        # (without the dead 1 GiB score buffer when STRATA_VIT_CUDA_FAST is active; otherwise keep legacy cap).
                        fov = _srv()._parse_tri_bool_env("STRATA_VIT_CUDA_FAST", eff_env)
                        if fov is not None:
                            fast_vit = fov
                        elif allow_win8g_default:
                            if win8g is None:
                                win8g = _srv()._cuda_vit_fast_enabled(cfg, env)
                            fast_vit = win8g
                        else:
                            fast_vit = False
                        extra_per_1k = 80 if fast_vit else 96
                        extra_mib = max(0, math.ceil((eff_tokens - 1024) / 1024.0)) * extra_per_1k
                        if not fast_vit and eff_tokens > 4096:
                            extra_mib += 1024
                        need = mm_mib + 680 + 200 + extra_mib
                        rounded = ((need + 63) // 64) * 64
                        cap = max(2048, math.ceil(_srv().reader_room.reader_needs_mib(max_tokens)))
                        return min(cap, max(1536, rounded)), win8g
        return max(2048, math.ceil(_srv().reader_room.reader_needs_mib(max_tokens))), win8g

    @staticmethod
    def elastic_ask_mib(cfg: dict, max_tokens: int, *, env: dict | None = None, allow_win8g_default: bool = True) -> int:
        """The VRAM the expert cache keeps free for an elastic reader: the config's elastic_mib when the person set one,
        a mmproj-size-aware budget on macOS (floor 1,024 MiB so <=700 MiB Q8_0 projectors stay at 1,024 MiB while
        larger BF16 projectors such as Qwen4's 902.8 MB mmproj get 1,216 MiB at 1,024 tokens / 1,344 MiB at 2,048
        tokens, rounded up to 64 MiB), else the reader's need at its image limit (strata_control/reader_room.py; 0 = no
        limit counts as 16,384), never below 2,048."""
        return _srv().Vision._elastic_ask_mib_with_tier(
            cfg, max_tokens, env=env, allow_win8g_default=allow_win8g_default
        )[0]

    @staticmethod
    def token_limit(cfg: dict) -> int:
        """The --max-tokens of a reader config: its max_tokens, else the default of its kind (GPU 1024, CPU 300)."""
        if cfg.get("max_tokens") is not None:
            try:
                return max(0, int(cfg["max_tokens"]))
            except (TypeError, ValueError):
                pass
        return _srv().Vision.DEFAULT_MAX_TOKENS["gpu" if cfg.get("gpu") else "cpu"]

    @staticmethod
    def format_budget_notice(cfg: dict, max_tokens: int, *, on_cpu: bool) -> str:
        """One-line startup notice reporting the active image token budget so default downsampling is visible."""
        backend = "cpu" if on_cpu else "gpu"
        explicit = False
        if cfg.get("max_tokens") is not None:
            try:
                int(cfg["max_tokens"])
                explicit = True
            except (TypeError, ValueError):
                explicit = False
        if max_tokens <= 0:
            return f"[strata] images: vision encoder ready ({backend}, no token limit; vision.max_tokens=0)"
        if explicit:
            return f"[strata] images: vision encoder ready ({backend}, vision.max_tokens={max_tokens})"
        return (
            f"[strata] images: vision encoder ready ({backend}, default vision.max_tokens={max_tokens}; "
            "large images are downsampled to fit -- raise vision.max_tokens or pass --vision-tokens N for dense text)"
        )

    def startup_budget_notice(self) -> str:
        """Startup notice matching this reader's active backend and effective token budget."""
        vcfg = getattr(self, "_vision_cfg", None)
        cfg = vcfg if isinstance(vcfg, dict) else {}
        on_cpu = bool(getattr(self, "on_cpu", False))
        active_max = self.token_limit({**cfg, "gpu": not on_cpu})
        return self.format_budget_notice(cfg, active_max, on_cpu=on_cpu)

    @staticmethod
    def reader_args(cfg: dict) -> list:
        absolute = lambda p: _srv().os.path.abspath(p) if _srv().os.path.dirname(str(p)) else p   # the encoder runs in its own dir (#480)  # noqa: E731
        args = [absolute(cfg["exe"]), "--mmproj", absolute(cfg["mmproj"]), "--model", absolute(cfg["model"])]
        if cfg.get("gpu"):
            args.append("--gpu")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        limit = _srv().Vision.token_limit(cfg)
        if limit:
            args += ["--max-tokens", str(limit)]
        if cfg.get("min_tokens"):                       # #767: mtmd's image_min_tokens (a hand-edited key)
            args += ["--min-tokens", str(cfg["min_tokens"])]
        if cfg.get("gpu") and cfg.get("fast_warmup") is True:
            args.append("--fast-warmup")
        return args

    def _ensure_dir(self) -> bool:
        """#3370: a temp cleaner (Windows Storage Sense) removes the empty work folder while the encoder is unloaded; the next
        start then failed with WinError 267 for as long as the server lived.  Make it again; pictures cached in it are gone.
        True when it was made again: a reader that is running has its `cwd` in the removed folder (#5755), so it cannot see
        the files of the new one and has to be started again."""
        if not self.dir.is_dir():
            self.dir.mkdir(parents=True, exist_ok=True)
            for obj, _ in list(self.cache.values()):
                if isinstance(obj, _srv().VisionShmEntry):
                    obj.mark_evicted()
            self.cache.clear()
            return True
        return False

    def _ensure_async_state(self) -> None:
        """Lazily populate async startup attributes so Vision.__new__(Vision) test instances stay safe."""
        d = self.__dict__
        if "_start_lock" not in d:
            d["_start_lock"] = threading.Lock()
        if "_ready_event" not in d:
            ev = threading.Event()
            ev.set()
            d["_ready_event"] = ev
        if "_start_error" not in d:
            d["_start_error"] = None
        if "_start_aborted" not in d:
            d["_start_aborted"] = False
        if "_start_thread" not in d:
            d["_start_thread"] = None
        if "_stop_event" not in d:
            d["_stop_event"] = None
        if "_closed" not in d:
            d["_closed"] = False

    @staticmethod
    def _aborted(stop_ev: threading.Event | None) -> bool:
        return stop_ev is not None and stop_ev.is_set()

    @staticmethod
    def _invoke_with_stop_ev(fn, stop_ev: threading.Event | None):
        """Pass stop_ev when the target accepts it; keep 0-arg test stubs working cleanly."""
        if stop_ev is None:
            return fn()
        code = getattr(fn, "__code__", None)
        if code is not None and ("stop_ev" in code.co_varnames or (code.co_flags & 0x08)):
            return fn(stop_ev=stop_ev)
        return fn()

    @staticmethod
    def _kill_proc(proc, timeout: float = 5.0) -> None:
        if proc is None:
            return
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=timeout)
        except (OSError, _srv().subprocess.TimeoutExpired):
            pass

    def _stop_async_start(self, *, mark_closed: bool) -> None:
        """Cancel any in-flight async start via its per-attempt stop_ev and join its thread."""
        lock = getattr(self, "_start_lock", None)
        th = None
        in_flight = False
        proc_kill = None
        old_ready = None
        if lock is not None:
            with lock:
                if mark_closed:
                    self._closed = True
                stop_ev = getattr(self, "_stop_event", None)
                if stop_ev is not None:
                    stop_ev.set()
                th = getattr(self, "_start_thread", None)
                old_ready = getattr(self, "_ready_event", None)
                in_flight = th is not None and th.is_alive() and th is not threading.current_thread()
                was_starting = old_ready is not None and not old_ready.is_set()
                if in_flight and was_starting:
                    self._start_aborted = True
                    proc_kill = self.proc
                elif in_flight:
                    proc_kill = self.proc
        else:
            if mark_closed:
                self._closed = True
            stop_ev = getattr(self, "_stop_event", None)
            if stop_ev is not None:
                stop_ev.set()
        if proc_kill is not None:
            try:
                proc_kill.kill()
            except OSError:
                pass
        if in_flight and th is not None:
            th.join(timeout=5.0)
            if old_ready is not None:
                old_ready.set()

    def is_starting(self) -> bool:
        """True iff a background Vision startup thread is currently in flight."""
        ev = getattr(self, "_ready_event", None)
        th = getattr(self, "_start_thread", None)
        return ev is not None and not ev.is_set() and th is not None and th.is_alive()

    def start_async(self) -> None:
        """Launch a non-elastic reader on a background daemon thread (idempotent)."""
        self._ensure_async_state()
        with self._start_lock:
            if self._closed or self.alive() or self.is_starting():
                return
            stop_ev = threading.Event()
            ready_ev = threading.Event()
            self._stop_event = stop_ev
            self._ready_event = ready_ev
            self._start_error = None
            self._start_aborted = False
            t = threading.Thread(
                target=self._run_async_start,
                args=(stop_ev, ready_ev),
                daemon=True,
                name="strata-vision-start",
            )
            self._start_thread = t
            t.start()

    def _run_async_start(self, stop_ev: threading.Event, ready_ev: threading.Event) -> None:
        prof = _srv().startup_prof_enabled()
        t0 = _srv().time.perf_counter() if prof else 0.0
        aborted = False
        err: BaseException | None = None
        try:
            if stop_ev.is_set():
                aborted = True
                return
            self._invoke_with_stop_ev(self._start, stop_ev)
            if stop_ev.is_set():
                aborted = True
        except BaseException as e:  # noqa: BLE001 - capture any startup error for waiting image requests
            if stop_ev.is_set():
                aborted = True
            else:
                err = e
                print(f"[strata] the vision encoder failed to start in the background: {e}", flush=True)
        finally:
            try:
                with self._start_lock:
                    if self._stop_event is stop_ev:
                        if aborted:
                            self._start_aborted = True
                        elif err is not None:
                            self._start_error = err
                if prof:
                    elapsed_ms = (_srv().time.perf_counter() - t0) * 1000.0
                    ok = (not aborted) and (err is None) and self.alive()
                    print(
                        f"[strata-startup-prof] vision_async_ready_ms={elapsed_ms:.1f} "
                        f"on_cpu={int(bool(getattr(self, 'on_cpu', False)))} ok={int(ok)}",
                        file=_srv().sys.stderr, flush=True,
                    )
            finally:
                ready_ev.set()

    def wait_ready(self, cancel=None) -> None:
        """Wait for any in-flight background startup; raises ClientGone on cancel, RuntimeError on start failure,
        or EngineDied if startup was aborted by close()/unload()."""
        ev = getattr(self, "_ready_event", None)
        if ev is not None:
            while not ev.is_set():
                if cancel is not None and cancel.is_set():
                    raise _srv().ClientGone()
                ev.wait(timeout=0.05)
        if cancel is not None and cancel.is_set():
            raise _srv().ClientGone()
        err = getattr(self, "_start_error", None)
        if err is not None and not self.alive():
            raise RuntimeError(f"the image encoder failed to start: {err}") from err
        if getattr(self, "_start_aborted", False) and not self.alive():
            raise _srv().EngineDied("picture reader closed while starting")

    def _start(self, stop_ev: threading.Event | None = None):
        """Start the reader.  When a GPU reader that has a CPU reader to fall back on does not start (the GPU runtime does not
        load, the card is not in its build, the card is busy), the CPU reader is started instead, for good, with one log line
        and no question."""
        try:
            self._invoke_with_stop_ev(self._start_gpu_reader, stop_ev)
        except (RuntimeError, OSError) as e:
            if self._aborted(stop_ev):
                raise
            fallback = getattr(self, "fallback", None)
            if fallback is None:
                raise
            why = " ".join(str(e).split())[:240]
            again = " until it is idle" if getattr(self, "elastic", False) else ""
            note = self.no_room_note(e.room) if isinstance(e, _srv().VisionNoRoom) else self.not_started_note()
            lock = getattr(self, "_start_lock", None) or contextlib.nullcontext()
            with lock:
                if self._aborted(stop_ev) or (stop_ev is not None and getattr(self, "_stop_event", None) is not stop_ev):
                    raise
                fallback = getattr(self, "fallback", None)
                if fallback is None:
                    raise
                self.cpu_note = note
                self.spawn, self.fallback, self.on_cpu = fallback, None, True
            vcfg = getattr(self, "_vision_cfg", None)
            budget = ""
            if isinstance(vcfg, dict):
                cpu_max = self.token_limit({**vcfg, "gpu": False})
                budget = f" (vision.max_tokens={cpu_max})"
            print(f"[strata] the GPU picture reader did not start ({why}); pictures are read on the CPU{again}{budget}", flush=True)
            self._invoke_with_stop_ev(self._start_reader, stop_ev)

    def _start_gpu_reader(self, stop_ev: threading.Event | None = None):
        """`_start_reader`, tried again when the start failed in the GPU context itself on a Linux Arm machine with shared memory (DGX Spark; see
        vision_reader.retry_gpu_start): a new spawn may start while less than CONTEXT_RETRY_BUDGET_S have passed since the first one started, at most CONTEXT_RETRIES
        times, CONTEXT_RETRY_WAIT_S apart.  Every other start, and the last failure, are `_start_reader`'s as before (the CPU reader follows in `_start`).
        STRATA_VIT_PROF=1 (the reader's diagnostic switch) prints the retry count and the time of a start that needed one."""
        args, log, env = self.spawn
        retries = 0
        tried_no_fast_warmup = False
        first = _srv().time.monotonic()                      # the first spawn's start: a new spawn may start only within vision_reader.CONTEXT_RETRY_BUDGET_S of it
        prof = bool(_srv().os.environ.get("STRATA_VIT_PROF"))
        while True:
            if self._aborted(stop_ev):
                raise RuntimeError("the vision encoder is closing")
            args, log, env = self.spawn
            since = _srv().vision_log_size(log)
            try:
                res = self._invoke_with_stop_ev(self._start_reader, stop_ev)
                if prof and retries:
                    print(f"vit-prof: GPU reader started after {retries} retries, {_srv().time.monotonic() - first:.2f} s", flush=True)
                return res
            except (RuntimeError, OSError) as e:
                if self._aborted(stop_ev):
                    raise
                text = str(e) + chr(10) + _srv().vision_log_tail(log, since=since)
                if (not tried_no_fast_warmup and "--fast-warmup" in args
                        and "unknown argument --fast-warmup" in text):
                    tried_no_fast_warmup = True
                    new_spawn = ([a for a in args if a != "--fast-warmup"], log, env)
                    lock = getattr(self, "_start_lock", None) or contextlib.nullcontext()
                    with lock:
                        if self._aborted(stop_ev) or (stop_ev is not None and getattr(self, "_stop_event", None) is not stop_ev):
                            raise RuntimeError("the vision encoder is closing")
                        if getattr(self, "gpu_spawn", None) == self.spawn:
                            self.gpu_spawn = new_spawn
                        self.spawn = new_spawn
                    print("[strata] images: reader does not support --fast-warmup; retrying GPU start without it",
                          flush=True)
                    continue
                if not _srv().vision_reader.retry_gpu_start(linux=_srv().sys.platform.startswith("linux"), arm=_srv().platform.machine().lower() in ("aarch64", "arm64"),
                                                     hip="hip" in Path(str(args[0])).name.lower(), text=text, retries_done=retries,
                                                     next_start_s=_srv().time.monotonic() - first + _srv().vision_reader.CONTEXT_RETRY_WAIT_S):
                    if prof and retries:
                        print(f"vit-prof: GPU reader did not start after {retries} retries, {_srv().time.monotonic() - first:.2f} s", flush=True)
                    raise
                retries += 1
                if stop_ev is not None:
                    if stop_ev.wait(_srv().vision_reader.CONTEXT_RETRY_WAIT_S):
                        raise RuntimeError("the vision encoder is closing")
                else:
                    _srv().time.sleep(_srv().vision_reader.CONTEXT_RETRY_WAIT_S)

    def no_room_note(self, room) -> str:
        """The sentence for the person when the card had no room for the reader and the processor reads instead: which card (as nvidia-smi numbers it), what
        the reader needed, what is free now that it is gone."""
        amd, visible = self.visible_cards()
        card = _srv().reader_room.physical_card(room.device, visible)
        need = _srv().reader_room.whole_need_mib(room.need_mib, getattr(self, "max_tokens", None))       # the reader's whole need at its limit, not the one allocation that failed
        return _srv().reader_room.on_processor(card, need, _srv().card_free_mib(card, amd) if card is not None else None)

    def not_started_note(self) -> str:
        """The sentence for the person when the GPU reader did not start for any other reason and the processor reads instead: the card it would have used
        (the first one it is shown), and where the reason is (the engine log, which is the reader's stderr)."""
        _amd, visible = self.visible_cards()
        card = None if _srv().sys.platform == "darwin" else _srv().reader_room.physical_card(0, visible)       # a Mac has no numbered cards
        return _srv().reader_room.not_started_on_processor(card, getattr(self.spawn[1], "name", None))

    def visible_cards(self):
        """(is it the AMD reader, the cards its environment shows it: CUDA_VISIBLE_DEVICES / HIP_VISIBLE_DEVICES or None)."""
        args, _log, env = self.spawn
        amd = "hip" in Path(str(args[0])).name.lower()
        return amd, (env if env is not None else _srv().os.environ).get("HIP_VISIBLE_DEVICES" if amd else "CUDA_VISIBLE_DEVICES")

    def use_cpu(self) -> bool:
        """The next start is the CPU reader's (the card has no room for the GPU one): False when there is no CPU reader to use."""
        if self.fallback is None:
            return False
        self.spawn, self.fallback, self.on_cpu = self.fallback, None, True
        return True

    def _start_reader(self, stop_ev: threading.Event | None = None):
        if self._aborted(stop_ev):
            raise RuntimeError("the vision encoder is closing")
        args, log, env = self.spawn
        self._ensure_dir()
        # cwd is the encoder's directory: the ENC lines name the files relative to it (#480: no space in the line)
        since = _srv().vision_log_size(log)                      # this start's own lines of a log that earlier starts wrote to as well
        proc = _srv().popen("the image encoder", args, role="vision", stdin=_srv().subprocess.PIPE, stdout=_srv().subprocess.PIPE,
                     stderr=log or _srv().subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace", bufsize=1,
                     env=env, cwd=self.dir)
        lock = getattr(self, "_start_lock", None) or contextlib.nullcontext()
        with lock:
            if self._aborted(stop_ev) or (stop_ev is not None and getattr(self, "_stop_event", None) is not stop_ev):
                stale = True
            else:
                self.proc = proc
                stale = False
        if stale:
            self._kill_proc(proc, timeout=5.0)
            raise RuntimeError("the vision encoder is closing")
        strays: list[str] = []
        try:
            line = self._await_ready(_srv().VISION_READY_S, strays, proc=proc, stop_ev=stop_ev)
        except RuntimeError as e:                       # silent for VISION_READY_S: it was ended, and it is not left half-started
            with lock:
                if self.proc is proc:
                    self.proc = None
                    self.stopped = True
            if self._aborted(stop_ev):
                self._kill_proc(proc, timeout=5.0)
                raise RuntimeError("the vision encoder is closing") from None
            if _srv().VISION_READY_S:
                raise RuntimeError(_srv().vision_start_error("", log, waited=_srv().VISION_READY_S, strays=strays, since=since)) from None
            raise RuntimeError(str(e)) from None
        if not line.startswith("READY"):
            with lock:
                if self.proc is proc:
                    self.proc = None
                    self.stopped = True
            code = proc.poll() if hasattr(proc, "poll") else None   # an encoder that died by itself has its status already
            self._kill_proc(proc, timeout=5.0)
            if self._aborted(stop_ev):
                raise RuntimeError("the vision encoder is closing")
            if code is None:
                code = getattr(proc, "returncode", None)
            message = _srv().vision_start_error(line, log, code, strays=strays, since=since)
            room = _srv().reader_room.find((line + chr(10) + chr(10).join(strays) + chr(10) + _srv().vision_log_tail(log, since=since)).splitlines())
            raise (_srv().VisionNoRoom(message, room) if room else RuntimeError(message))
        # "READY <n_embd> <reader>": the reader that runs (own: PolyStrata's; an older strata-vision says only "READY <n_embd>", or "mtmd" for llama.cpp's).
        # Since 0.2.16 strata-vision has no other reader to fall back on: a GPU reader that does not start is replaced by the CPU reader (_start).
        words = line.split()
        reader = words[2] if len(words) > 2 else None
        caps = set(words[3:])
        supports_shm = ("shm=1" in caps) and _srv().shm_enabled() and _srv().shm_available()
        supports_overview = ("overview=1" in caps)
        with lock:
            if self._aborted(stop_ev) or (stop_ev is not None and getattr(self, "_stop_event", None) is not stop_ev):
                if self.proc is proc:
                    self.proc = None
                    self.stopped = True
                aborted_now = True
            else:
                self.stopped = False
                self.reader = reader
                self.caps = caps
                self.supports_shm = supports_shm
                self.supports_overview = supports_overview
                aborted_now = False
        if aborted_now:
            self._kill_proc(proc, timeout=5.0)
            raise RuntimeError("the vision encoder is closing")
        if supports_shm:
            _srv().sweep_orphan_linux_shm()

    #: how long a reader that has already ended may still hold its output pipe open (a debugger attached to it, a child it started) before the start is
    #: judged: the pipe's end does not come, the process's end is what counts.
    READY_GRACE_S = 2.0
    #: lines kept from a reader's output before its answer (and written to the log): enough to see what it said, not a flood
    STRAY_KEEP = 20

    def _await_ready(self, timeout: float | None, strays: list, *, proc=None,
                     stop_ev: threading.Event | None = None) -> str:
        """The reader's answer to its start: "READY ..." or "ERR ..." (what strata-vision prints on stdout; everything else it says goes to stderr),
        or "" when it has ended.  Any other line on stdout is a stray line - a debugger a crashing reader started, a library's banner - and is not an
        answer: it is kept in `strays` (the last STRAY_KEEP), written to the log, and the wait goes on.  A reader that is only printing is never killed.
        The wait has ONE deadline of `timeout` s (None: for ever); on it the reader is killed and the read raises RuntimeError, as `_readline` does.  A
        reader whose process has ended while a debugger or a child still holds its pipe open counts as ended after READY_GRACE_S.  The thread that
        reads stops at the answer, so the encode answers that follow are never taken by it."""
        if proc is None:
            proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            while True:
                try:
                    line = proc.stdout.readline()
                except (OSError, ValueError):           # killed under the read
                    line = ""
                got.put(line)
                if not line or line.startswith(("READY", "ERR")):
                    return

        threading.Thread(target=read, daemon=True).start()
        deadline = None if timeout is None else _srv().time.monotonic() + timeout
        ended_at = None
        said = 0
        while True:
            now = _srv().time.monotonic()
            if self._aborted(stop_ev):
                try:
                    proc.kill()
                except OSError:
                    pass
                return ""
            if deadline is not None and now >= deadline:
                try:
                    proc.kill()
                except OSError:
                    pass
                raise RuntimeError(f"the vision encoder did not start: it said nothing for {timeout:.0f} s")
            try:
                line = got.get(timeout=0.05 if deadline is None else max(0.01, min(0.05, deadline - now)))
            except queue.Empty:
                if self._aborted(stop_ev):
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    return ""
                code = proc.poll() if hasattr(proc, "poll") else None
                if code is not None:
                    ended_at = now if ended_at is None else ended_at
                    if now - ended_at >= self.READY_GRACE_S:
                        return ""
                continue
            if not line or line.startswith(("READY", "ERR")):
                return line
            stray = line.strip()
            if stray:
                strays.append(stray[:300])
                del strays[:-self.STRAY_KEEP]
                said += 1
                if said <= self.STRAY_KEEP:
                    print(f"[strata] the image encoder printed on its output, not an answer: {stray[:200]}", flush=True)

    def _readline(self, timeout: float, what: str) -> str:
        """One line from the encoder, waiting at most `timeout` s (#1317).  On a timeout the encoder is killed, so the
        next request starts a fresh one, and the read raises RuntimeError instead of holding the request turn."""
        proc = self.proc
        got: queue.Queue = queue.Queue()

        def read():
            try:
                got.put(proc.stdout.readline())
            except (OSError, ValueError):               # killed under the read
                got.put("")

        threading.Thread(target=read, daemon=True).start()
        try:
            return got.get(timeout=timeout)
        except queue.Empty:
            try:
                proc.kill()
            except OSError:
                pass
            raise RuntimeError(f"{what}: it said nothing for {timeout:.0f} s") from None

    def alive(self) -> bool:
        proc = self.proc
        return proc is not None and not self.stopped and proc.poll() is None

    def unload(self):
        """Stop the encoder process (its VRAM or RAM goes back); the encoded images stay cached on disk."""
        was_closed = getattr(self, "_closed", False)
        self._stop_async_start(mark_closed=False)
        self.close()
        lock = getattr(self, "_start_lock", None) or contextlib.nullcontext()
        with lock:
            if not was_closed and hasattr(self, "_closed"):
                self._closed = False
            if hasattr(self, "_start_error"):
                self._start_error = None
        self.stopped = True
        if self.elastic and self.on_cpu:                # the next start tries the card again
            self.spawn, self.fallback, self.on_cpu = self.gpu_spawn, self.cpu_spawn, False
            self.cpu_note = None

    _SHM_ERR_MARKERS = (
        "shm_open(",
        "OpenFileMappingW(",
        "MapViewOfFile(",
        "fstat(",
        "mmap(",
        "embeddings shm",
        "shared memory",
    )

    def _evict_dead_shm_locked(self, keys: list[str] | tuple[str, ...]) -> list[str]:
        """Caller must hold self.lock. Evict any cached VisionShmEntry whose backing SHM
        segment no longer exists (for example after an external /dev/shm unlink)."""
        evicted: list[str] = []
        for k in keys:
            item = self.cache.get(k)
            if item is None:
                continue
            obj = item[0]
            if isinstance(obj, _srv().VisionShmEntry) and hasattr(obj, "is_alive") and not obj.is_alive():
                self.cache.pop(k, None)
                obj.mark_evicted()
                evicted.append(getattr(obj, "name", k))
        if evicted:
            print(f"[strata] vision: evicted {len(evicted)} stale SHM cache "
                  f"entr{'y' if len(evicted) == 1 else 'ies'} ({', '.join(evicted[:4])}); re-encoding",
                  flush=True)
        return evicted

    def invalidate_shm(self, entries=(), err_text: str = "") -> list[str]:
        """Evict dead or error-referenced VisionShmEntry cache entries (and dead _in_shm) so
        subsequent requests re-encode instead of repeating ENOENT failures."""
        err_lower = (err_text or "").lower()
        is_shm_err = any(m.lower() in err_lower for m in self._SHM_ERR_MARKERS)
        targets = list(entries or ())
        target_names = {getattr(e, "name", "") for e in targets if getattr(e, "name", "")}
        any_target_named = any(n in err_text for n in target_names)
        evicted: list[str] = []
        with self.lock:
            for k, (obj, _toks) in list(self.cache.items()):
                if not isinstance(obj, _srv().VisionShmEntry):
                    continue
                name = getattr(obj, "name", "")
                named_in_err = bool(name and name in err_text)
                alive = obj.is_alive() if hasattr(obj, "is_alive") else True
                if (not alive) or named_in_err or (is_shm_err and name in target_names and not any_target_named):
                    self.cache.pop(k, None)
                    obj.mark_evicted()
                    evicted.append(name or k)
            in_shm = getattr(self, "_in_shm", None)
            if in_shm is not None:
                in_name = getattr(in_shm, "name", "")
                in_alive = in_shm.is_alive() if hasattr(in_shm, "is_alive") else True
                if (not in_alive) or (in_name and in_name in err_text):
                    self._in_shm = None
                    try:
                        in_shm.close()
                    except OSError:
                        pass
        if evicted:
            print(f"[strata] vision: invalidated {len(evicted)} missing SHM cache "
                  f"entr{'y' if len(evicted) == 1 else 'ies'} ({', '.join(evicted[:4])}) after engine error",
                  flush=True)
        return evicted

    def all_cached(self, sources: list) -> bool:
        """Every picture of `sources` was encoded already (a conversation sends its pictures with each turn): no reader has to run."""
        try:
            box = getattr(self, "max_size", None)
            keys = []
            for src in sources:
                raw = src if isinstance(src, bytes) else self.load(src)
                data = self.normalize(raw, box) if box else self.normalize(raw)
                keys.append(hashlib.sha256(data).hexdigest()[:32])
            with self.lock:
                self._ensure_dir()
                self._evict_dead_shm_locked(keys)
                return all(k in self.cache for k in keys)
        except (ValueError, OSError):
            return False                                # encode() says what is wrong with it

    def encode_cached_all(self, sources: list, cancel=None, held_shm: list | None = None,
                          held_temps: list | None = None) -> list[tuple[Path | VisionShmEntry, int]] | None:
        """Return cached (entry, tokens) for every picture of `sources` without starting the encoder or taking
        the engine turn, or None if any picture is not cached (or unreadable, so encode() reports the error)."""
        box = getattr(self, "max_size", None)
        keys: list[str] = []
        try:
            for src in sources:
                if cancel is not None and cancel.is_set():
                    raise _srv().ClientGone()
                raw = src if isinstance(src, bytes) else self.load(src)
                data = self.normalize(raw, box) if box else self.normalize(raw)
                keys.append(hashlib.sha256(data).hexdigest()[:32])
        except (ValueError, OSError):
            return None
        with self.lock:
            self._ensure_dir()
            self._evict_dead_shm_locked(keys)
            if not all(k in self.cache for k in keys):
                return None
            out: list[tuple[Path | VisionShmEntry, int]] = []
            for k in keys:
                self.cache[k] = self.cache.pop(k)       # keep LRU order fresh
                obj, toks = self.cache[k]
                if held_shm is not None and held_temps is not None:
                    obj = self._retain_locked(obj, held_shm, held_temps, key16=k[:16])
                out.append((obj, toks))
            return out

    def restart(self):
        """Start the encoder again after an unload (or if it died); the cache of encoded images is kept."""
        self._ensure_async_state()
        self._stop_async_start(mark_closed=False)
        stop_ev = threading.Event()
        ready_ev = threading.Event()
        ready_ev.set()
        with self._start_lock:
            self._stop_event = stop_ev
            self._ready_event = ready_ev
            self._closed = False
            self._start_error = None
            self._start_aborted = False
            old_proc, self.proc = self.proc, None
            self.stopped = True
        in_shm = getattr(self, "_in_shm", None)
        self._in_shm = None
        if in_shm is not None:
            try:
                in_shm.close()
            except OSError:
                pass
        if old_proc is not None:
            try:
                old_proc.kill()
            except OSError:
                pass
        self._invoke_with_stop_ev(self._start, stop_ev)

    @staticmethod
    def load(source: str) -> bytes:
        if _is_vision_shm_url(source):
            raise ValueError("vision_shm requires an authenticated loopback request")
        if _is_data_url(source):
            try:
                return base64.b64decode(source.split(",", 1)[1])
            except (IndexError, ValueError) as e:                # no comma, or not base64
                raise ValueError(f"the image's data: URL could not be read ({e})") from None
        if _is_http_url(source):
            return _srv().Vision.download(source)
        path = _parse_local_image_path(source)
        return _read_local_image_file(path)

    @staticmethod
    def download(url: str) -> bytes:
        """Download an http(s) image URL safely up to IMAGE_URL_MAX bytes:
        - only http and https schemes are allowed;
        - every host (initial and each redirect hop, max IMAGE_URL_MAX_REDIRECTS) is resolved and every returned IP
          must be globally routable (blocking loopback, RFC1918, link-local/IMDS, CGNAT, multicast, IPv4-mapped v6);
        - sockets connect directly to the pre-validated IP (pinning IP to prevent DNS rebinding) while preserving
          Host header and TLS SNI/certificate hostname verification;
        - responses are streamed in bounded chunks with per-operation and total deadlines."""
        srv = _srv()
        max_bytes = srv.IMAGE_URL_MAX
        max_redirects = srv.IMAGE_URL_MAX_REDIRECTS
        connect_timeout_cap = srv.IMAGE_URL_CONNECT_TIMEOUT
        read_timeout_cap = srv.IMAGE_URL_READ_TIMEOUT
        chunk_bytes = srv.IMAGE_URL_CHUNK_BYTES
        too_big = f"the image URL's file is over {max_bytes >> 20} MiB"
        current_url = url
        deadline = time.monotonic() + srv.IMAGE_URL_TIMEOUT
        for hops in range(max_redirects + 1):
            if not isinstance(current_url, str) or any(c in current_url for c in ("\r", "\n", "\x00")):
                raise ValueError("the image URL is invalid")
            parsed = urlsplit(current_url)
            scheme = parsed.scheme.lower()
            if scheme not in ("http", "https"):
                raise ValueError("only http:// and https:// image URLs are allowed")
            if parsed.username is not None or parsed.password is not None:
                raise ValueError("credentials in image URLs are not allowed")
            hostname = parsed.hostname
            if not hostname:
                raise ValueError("the image URL has no host")
            try:
                port = parsed.port
            except ValueError:
                raise ValueError("the image URL has an invalid port") from None
            if port is None:
                port = 443 if scheme == "https" else 80
            target = parsed.path or "/"
            if parsed.query:
                target = f"{target}?{parsed.query}"
            addrs = srv._resolve_public_image_addrs(hostname, port)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ValueError("the image URL timed out")
            connect_timeout = min(connect_timeout_cap, remaining)
            conn: http.client.HTTPConnection | None = None
            try:
                if scheme == "https":
                    conn = _PinnedHTTPSConnection(hostname, port, addrs, connect_timeout, ssl.create_default_context())
                else:
                    conn = _PinnedHTTPConnection(hostname, port, addrs, connect_timeout)
                conn.request("GET", target, headers={"User-Agent": "strata", "Accept-Encoding": "identity"})
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise ValueError("the image URL timed out")
                if conn.sock is not None:
                    conn.sock.settimeout(min(read_timeout_cap, remaining))
                resp = conn.getresponse()
                if resp.status in (301, 302, 303, 307, 308):
                    loc = (resp.getheader("Location") or "").strip()
                    if not loc:
                        raise ValueError(f"the image URL could not be read: HTTP Error {resp.status}: missing Location")
                    if hops >= max_redirects:
                        raise ValueError(f"the image URL redirected more than {max_redirects} times")
                    current_url = urljoin(current_url, loc)
                    continue
                if resp.status != 200:
                    raise ValueError(f"the image URL could not be read: HTTP Error {resp.status}: {resp.reason}")
                raw_len = (resp.getheader("Content-Length") or "").strip()
                if raw_len.isdigit() and int(raw_len) > max_bytes:
                    raise ValueError(too_big)
                buf = bytearray()
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise ValueError("the image URL timed out")
                    if conn.sock is not None:
                        conn.sock.settimeout(min(read_timeout_cap, remaining))
                    need = (max_bytes + 1) - len(buf)
                    if need <= 0:
                        raise ValueError(too_big)
                    chunk = resp.read(min(chunk_bytes, need))
                    if not chunk:
                        break
                    buf.extend(chunk)
                    if len(buf) > max_bytes:
                        raise ValueError(too_big)
                return bytes(buf)
            except ValueError:
                raise
            except (OSError, HTTPException) as e:
                raise ValueError(f"the image URL could not be read: {e}") from None
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except OSError:
                        pass
        raise ValueError(f"the image URL redirected more than {max_redirects} times")

    @staticmethod
    def _jpeg_exif_rotated(data: bytes) -> bool | None:
        """Pure-Python JPEG APP1 Exif orientation check. Returns None on unknown/malformed headers (falls back to Pillow)."""
        n = len(data)
        if n < 4 or data[:2] != b"\xff\xd8":
            return None
        pos = 2
        while pos < n:
            while pos < n and data[pos] == 0xFF:
                pos += 1
            if pos >= n:
                return None
            marker = data[pos]
            pos += 1
            if marker == 0x00:
                return None
            if marker == 0xD9 or marker == 0xDA:  # EOI or SOS
                return False
            if 0xD0 <= marker <= 0xD7 or marker == 0x01:
                continue
            if pos + 2 > n:
                return None
            seg_len = (data[pos] << 8) | data[pos + 1]
            if seg_len < 2 or pos + seg_len > n:
                return None
            if marker == 0xE1 and seg_len >= 8 and data[pos + 2:pos + 8] == b"Exif\x00\x00":
                tiff = pos + 8
                tiff_end = pos + seg_len
                if tiff + 8 > tiff_end:
                    return None
                endian_bytes = data[tiff:tiff + 2]
                if endian_bytes == b"II":
                    end = "<"
                elif endian_bytes == b"MM":
                    end = ">"
                else:
                    return None
                magic, ifd0_off = struct.unpack_from(end + "HI", data, tiff + 2)
                if magic != 42:
                    return None
                ifd0 = tiff + ifd0_off
                if ifd0 + 2 > tiff_end:
                    return None
                n_entries = struct.unpack_from(end + "H", data, ifd0)[0]
                entry_pos = ifd0 + 2
                if entry_pos + n_entries * 12 > tiff_end:
                    return None
                for i in range(n_entries):
                    tag, typ, count, _ = struct.unpack_from(end + "HHII", data, entry_pos + i * 12)
                    if tag == 0x0112:
                        if typ != 3 or count != 1:
                            return None
                        orient = struct.unpack_from(end + "H", data, entry_pos + i * 12 + 8)[0]
                        return orient in (2, 3, 4, 5, 6, 7, 8)
                return False
            pos += seg_len
        return False

    @staticmethod
    def _image_size_fast(data: bytes) -> tuple[int, int] | None:
        """Pure-Python header dimension parser for PNG, GIF, BMP, and JPEG; returns None to fall back to Pillow."""
        n = len(data)
        if data[:8] == b"\x89PNG\r\n\x1a\n" and n >= 24 and data[12:16] == b"IHDR":
            w, h = struct.unpack_from(">II", data, 16)
            return (w, h) if w > 0 and h > 0 else None
        if data[:6] in (b"GIF87a", b"GIF89a") and n >= 10:
            w, h = struct.unpack_from("<HH", data, 6)
            return (w, h) if w > 0 and h > 0 else None
        if data[:2] == b"BM" and n >= 26:
            dib = struct.unpack_from("<I", data, 14)[0]
            if dib == 12:
                w, h = struct.unpack_from("<HH", data, 18)
                return (w, h) if w > 0 and h > 0 else None
            if dib >= 40:
                w, h = struct.unpack_from("<ii", data, 18)
                return (w, abs(h)) if w > 0 and h != 0 else None
            return None
        if n >= 4 and data[:2] == b"\xff\xd8":
            pos = 2
            while pos < n:
                while pos < n and data[pos] == 0xFF:
                    pos += 1
                if pos >= n:
                    return None
                marker = data[pos]
                pos += 1
                if marker == 0x00 or marker == 0xD9 or marker == 0xDA:
                    return None
                if 0xD0 <= marker <= 0xD7 or marker == 0x01:
                    continue
                if pos + 2 > n:
                    return None
                seg_len = (data[pos] << 8) | data[pos + 1]
                if seg_len < 2 or pos + seg_len > n:
                    return None
                if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                    if seg_len < 7:
                        return None
                    h, w = struct.unpack_from(">HH", data, pos + 3)
                    return (w, h) if w > 0 and h > 0 else None
                pos += seg_len
        return None

    @staticmethod
    def _exif_rotated(data: bytes) -> bool:
        """A JPEG whose EXIF Orientation says it is stored turned (phones do this for portrait photos): the decoder
        (stb_image) ignores the tag.  False without Pillow, or when the tag is missing, 1 or unreadable (#1229)."""
        fast = _srv().Vision._jpeg_exif_rotated(data)
        if fast is not None:
            return fast
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=_srv().PICTURE_FORMATS) as im:
                return im.getexif().get(0x0112, 1) in (2, 3, 4, 5, 6, 7, 8)
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def max_size_of(value) -> tuple[int, int] | None:
        """The vision section's "max_size": [W, H] or "WxH" (e.g. [2560, 1440]), or None when it is not set."""
        if value in (None, "", 0, False):
            return None
        try:
            w, h = (value.lower().split("x") if isinstance(value, str) else value)
            w, h = int(w), int(h)
        except (TypeError, ValueError):
            raise ValueError(f'the vision section\'s "max_size" {value!r}: give [width, height], e.g. [2560, 1440]') \
                from None
        if w < 1 or h < 1:
            raise ValueError(f'the vision section\'s "max_size" {value!r}: both sides must be at least 1')
        return w, h

    @staticmethod
    def fit(size: tuple[int, int], box: tuple[int, int] | None) -> tuple[int, int] | None:
        """The size a `size` picture is scaled down to so it fits `box` either way round (its long side within the
        box's long side, its short side within the short one, the aspect ratio kept), or None when it fits as it
        is.  [2560, 1440] takes 3840x2160 to 2560x1440 and a 1440x3200 phone screenshot to 1152x2560."""
        w, h = size
        if not box or w < 1 or h < 1:
            return None
        s = min(max(box) / max(w, h), min(box) / min(w, h))
        return None if s >= 1 else (max(1, round(w * s)), max(1, round(h * s)))

    @staticmethod
    def _too_big(data: bytes, box: tuple[int, int] | None) -> bool:
        """Whether a picture is larger than `box` (read from its header).  False without Pillow or for a file
        Pillow cannot read: the image then goes through as it was, and the encoder's max_tokens still caps it."""
        if not box:
            return False
        sz = _srv().Vision._image_size_fast(data)
        if sz is not None:
            return _srv().Vision.fit(sz, box) is not None
        try:
            import io
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=_srv().PICTURE_FORMATS) as im:
                return _srv().Vision.fit(im.size, box) is not None
        except Exception:  # noqa: BLE001 - any failure leaves the image as it was sent
            return False

    @staticmethod
    def normalize(data: bytes, max_size: tuple[int, int] | None = None) -> bytes:
        """The formats strata-vision's decoder (stb_image) reads pass through; anything else is converted to PNG.
        A JPEG with an EXIF Orientation other than 1 is turned upright first (needs Pillow).  `max_size` (the
        vision section's "max_size", opt-in): a picture larger than that box either way round is scaled down to
        fit it (Lanczos, aspect ratio kept) and passed on as a PNG; one that fits is untouched."""
        jpeg = data[:3] == b"\xff\xd8\xff"
        if ((jpeg and not _srv().Vision._exif_rotated(data)) or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or
                data[:6] in (b"GIF87a", b"GIF89a")) and not _srv().Vision._too_big(data, max_size):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            if jpeg and not _srv().Vision._too_big(data, max_size):
                return data
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data), formats=_srv().PICTURE_FORMATS)
            if getattr(im, "n_frames", 1) > 1:
                im.seek(0)
            im.load()
            from PIL import ImageOps
            im = ImageOps.exif_transpose(im)             # the camera's orientation tag, applied (#1229)
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        smaller = _srv().Vision.fit(im.size, max_size)
        if smaller is not None:
            im = im.resize(smaller, Image.LANCZOS)
        out = io.BytesIO()
        im.save(out, format="PNG", compress_level=1)
        return out.getvalue()

    META_CACHE_MAX = 10_000

    @staticmethod
    def _cache_max() -> int:
        raw = _srv().os.environ.get("STRATA_VISION_CACHE_MAX")
        if raw is None or not str(raw).strip():
            return 64
        try:
            return max(1, int(str(raw).strip()))
        except ValueError:
            return 64

    def _record_meta_locked(self, key16: str, out_obj, tokens: int) -> tuple[int, int, int] | None:
        hdr = _srv().read_sve1_single_header(out_obj)
        if hdr is None or hdr[0] != int(tokens):
            return None
        if isinstance(out_obj, _srv().VisionShmEntry):
            out_obj.meta = hdr
        mc = self.__dict__.setdefault("meta_cache", collections.OrderedDict())
        mc[key16] = hdr
        mc.move_to_end(key16)
        while len(mc) > self.META_CACHE_MAX:
            mc.popitem(last=False)
        return hdr

    def prepare_keys(self, sources: list, cancel=None) -> list[tuple[bytes, str, str]]:
        """Load and normalize each source, returning `[(norm_bytes, key32, key16), ...]`."""
        box = getattr(self, "max_size", None)
        out: list[tuple[bytes, str, str]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise _srv().ClientGone()
            raw = src if isinstance(src, bytes) else self.load(src)
            data = self.normalize(raw, box) if box else self.normalize(raw)
            key32 = hashlib.sha256(data).hexdigest()[:32]
            out.append((data, key32, key32[:16]))
        return out

    def has_meta(self, source: str | bytes) -> bool:
        """True if `source` is readable and its `(n, nx, ny)` grid is known in `meta_cache` or `cache`."""
        raw = source if isinstance(source, bytes) else self.load(source)
        box = getattr(self, "max_size", None)
        data = self.normalize(raw, box) if box else self.normalize(raw)
        key32 = hashlib.sha256(data).hexdigest()[:32]
        return self.lookup_meta_entry(key32, key32[:16]) is not None

    def lookup_meta_entry(self, key32: str, key16: str) -> tuple[int, int, int] | None:
        """Return `(n, nx, ny)` from `meta_cache` (or populate it from `cache` SVE1 header), else None."""
        with self.lock:
            mc = self.__dict__.setdefault("meta_cache", collections.OrderedDict())
            hit = mc.get(key16)
            if hit is not None:
                mc.move_to_end(key16)
                return hit
            self._ensure_dir()
            self._evict_dead_shm_locked((key32,))
            cached = self.cache.get(key32)
            if cached is not None:
                return self._record_meta_locked(key16, cached[0], cached[1])
            return None

    def _stage_file_locked(self, src_path: Path, key16: str | None = None) -> Path:
        prefix = key16 if key16 else src_path.stem[:16]
        dst = self.dir / f"{prefix}-req-{uuid.uuid4().hex[:12]}.sve"
        try:
            _srv().os.link(src_path, dst)
        except OSError:
            _srv().shutil.copyfile(src_path, dst)
        return dst

    def _retain_locked(self, obj, held_shm: list, held_temps: list, key16: str | None = None):
        """Pin an in-flight cache object while holding `self.lock` so concurrent eviction cannot close/unlink it."""
        if isinstance(obj, _srv().VisionShmEntry):
            obj.retain()
            held_shm.append(obj)
            return obj
        staged = self._stage_file_locked(Path(obj), key16=key16)
        held_temps.append(staged)
        return staged

    _OK_GRID_RE = re.compile(r"^grid=(\d+)x(\d+)$")

    @classmethod
    def _parse_ok_grid(cls, parts: list[str]) -> tuple[int, int]:
        """Parse optional trailing `grid=<gx>x<gy>` from an `OK` response line; returns `(0, 0)` when absent."""
        for tok in parts[4:]:
            m = cls._OK_GRID_RE.fullmatch(tok)
            if m:
                gx, gy = int(m.group(1)), int(m.group(2))
                if (gx == 0) == (gy == 0):
                    return (gx, gy)
        return (0, 0)

    def _record_grid_locked(self, key32: str, grid: tuple[int, int]) -> None:
        """Record `(grid_x, grid_y)` in independent `META_CACHE_MAX`-bounded LRU (decoupled from `self.cache`)."""
        gc = self.__dict__.get("grid_cache")
        if not isinstance(gc, collections.OrderedDict):
            gc = collections.OrderedDict(gc or ())
            self.grid_cache = gc
        gc[key32] = grid
        gc.move_to_end(key32)
        while len(gc) > self.META_CACHE_MAX:
            gc.popitem(last=False)

    def lookup_grid(self, key32: str) -> tuple[int, int]:
        """Return cached `(grid_x, grid_y)` for `key32`, refreshing LRU, or `(0, 0)` when unsliced/absent."""
        with self.lock:
            gc = self.__dict__.get("grid_cache")
            if gc and key32 in gc:
                if hasattr(gc, "move_to_end"):
                    gc.move_to_end(key32)
                return gc[key32]
            return (0, 0)

    def lookup_emb_cached(self, key32: str, held_shm: list | None = None,
                          held_temps: list | None = None) -> tuple[Path | VisionShmEntry, int] | None:
        """Return `(entry_or_path, tokens)` from `self.cache` if resident, refreshing LRU.
        When `held_shm` and `held_temps` are supplied, retains SHM / stages `.sve` under `self.lock`."""
        with self.lock:
            self._ensure_dir()
            self._evict_dead_shm_locked((key32,))
            if key32 in self.cache:
                self.cache[key32] = self.cache.pop(key32)
                obj, toks = self.cache[key32]
                if held_shm is not None and held_temps is not None:
                    obj = self._retain_locked(obj, held_shm, held_temps, key16=key32[:16])
                return (obj, toks)
            return None

    def encode_all(self, sources: list, cancel=None) -> list[tuple[Path, int]]:
        """encode() for every image of one request: the files of this request's earlier images are never evicted to
        make room for a later one (#1072: with more than 64 unique images the first was deleted before the request
        had read it).  `cancel` (#1999): a request whose client left does not encode its next pictures."""
        if sources:
            self.wait_ready(cancel=cancel)
        out: list[tuple[Path, int]] = []
        for src in sources:
            if cancel is not None and cancel.is_set():
                raise _srv().ClientGone()
            out.append(self.encode(src, keep=[p for p, _ in out]))
        return out

    def encode_prepared(self, data: bytes, key: str, keep=(), held_shm: list | None = None,
                        held_temps: list | None = None, cancel=None) -> tuple[Path | VisionShmEntry, int]:
        """Encode already-normalized bytes with precomputed 32-hex key."""
        self.wait_ready(cancel=cancel)
        return self._encode_normalized(data, key, keep=keep, held_shm=held_shm, held_temps=held_temps)

    def encode(self, source: str | bytes, keep=(), *, overview_only: bool = False) -> tuple[Path | VisionShmEntry, int]:
        """-> (embeddings file or VisionShmEntry, number of image tokens).  `source`: what load() reads, or the
        image's bytes.  `keep`: objects/files the caller still needs (never evicted by this call)."""
        self.wait_ready()
        raw = source if isinstance(source, bytes) else self.load(source)
        box = getattr(self, "max_size", None)
        data = self.normalize(raw, box) if box else self.normalize(raw)
        key = hashlib.sha256(data).hexdigest()[:32]
        return self._encode_normalized(data, key, keep=keep, overview_only=overview_only)

    def _encode_normalized(self, data: bytes, key: str, keep=(), held_shm: list | None = None,
                           held_temps: list | None = None, *, overview_only: bool = False) -> tuple[Path | VisionShmEntry, int]:
        with self.lock:
            if self._ensure_dir() and self.alive():
                self.restart()              # #5755: that reader's cwd is the removed folder, so the file written below is
                                            # invisible to it and every picture would fail until the server is restarted
            use_overview = bool(overview_only) and bool(getattr(self, "supports_overview", False))
            cache_key = f"ov:{key}" if use_overview else key
            self._evict_dead_shm_locked((cache_key,))
            if cache_key in self.cache:
                self.cache[cache_key] = self.cache.pop(cache_key)      # most recently used last
                out_obj, tokens = self.cache[cache_key]
                if not use_overview:
                    mc = self.__dict__.setdefault("meta_cache", collections.OrderedDict())
                    if key[:16] not in mc:
                        self._record_meta_locked(key[:16], out_obj, tokens)
                    else:
                        mc.move_to_end(key[:16])
                if held_shm is not None and held_temps is not None:
                    out_obj = self._retain_locked(out_obj, held_shm, held_temps, key16=key[:16])
                return (out_obj, tokens)
            if self.proc is None or self.proc.stdin is None:           # an elastic encoder not started yet, or one that was unloaded
                raise ValueError("the picture reader is not running")
            out_obj: Path | VisionShmEntry | None = None
            if getattr(self, "supports_shm", False) and _srv().shm_enabled() and _srv().shm_available():
                got = self._encode_shm(data, key, overview_only=use_overview)   # None: /dev/shm is full, the file below instead
                if got is not None:
                    out_obj, tokens = got
            if out_obj is None:
                stem = f"ov-{key}" if use_overview else key
                cmd = "ENCO" if use_overview else "ENC"
                img, out = self.dir / f"{stem}.img", self.dir / f"{stem}.sve"
                img.write_bytes(data)
                try:
                    self.proc.stdin.write(f"{cmd} {img.name} {out.name}\n")      # relative to the encoder's cwd (#480)
                    self.proc.stdin.flush()
                    try:
                        line = self._readline(_srv().VISION_ENCODE_S, "the image could not be read").strip()
                    except RuntimeError as e:                 # silent for VISION_ENCODE_S: the encoder was ended (#1317)
                        self.stopped = True                   # alive() is False, so the next request starts it again
                        raise ValueError(str(e)) from None
                finally:                                                   # #352: also when the encoder's pipe is gone
                    img.unlink(missing_ok=True)
                if not line.startswith("OK"):
                    raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                        "the vision encoder stopped"))
                parts = line.split()
                tokens = int(parts[1])
                if not use_overview:
                    self._record_grid_locked(key, self._parse_ok_grid(parts))
                out_obj = out
            self.cache[cache_key] = (out_obj, tokens)
            if not use_overview:
                self._record_meta_locked(key[:16], out_obj, tokens)
            self.warn_if_over_limit(tokens)
            cache_max = self._cache_max()
            held_ids = {id(p) for p in keep} | {id(out_obj)}
            held_strs = {str(p) for p in keep} | {str(out_obj)}
            for old in list(self.cache):                               # oldest first, but never one still in use
                if len(self.cache) <= cache_max:
                    break
                cand = self.cache[old][0]
                if id(cand) not in held_ids and str(cand) not in held_strs:
                    evicted_obj = self.cache.pop(old)[0]
                    if isinstance(evicted_obj, _srv().VisionShmEntry):
                        evicted_obj.mark_evicted()
                    else:
                        evicted_obj.unlink(missing_ok=True)
            ret_obj, ret_toks = self.cache[cache_key]
            if held_shm is not None and held_temps is not None:
                ret_obj = self._retain_locked(ret_obj, held_shm, held_temps, key16=key[:16])
            return (ret_obj, ret_toks)

    def _encode_shm(self, data: bytes, key: str, *, overview_only: bool = False) -> tuple[VisionShmEntry, int] | None:
        """encode() through shared memory (ENCS / ENCSO).  None when /dev/shm has no room (Docker gives a container 64 MB):
        the reader then said so instead of dying of SIGBUS, shared memory stays off for this reader and the caller
        encodes the picture through a file."""
        in_shm = getattr(self, "_in_shm", None)
        in_shm_dead = (in_shm is not None and hasattr(in_shm, "is_alive") and not in_shm.is_alive())
        if in_shm is None or in_shm.capacity < len(data) or in_shm_dead:
            if in_shm is not None:
                try:
                    in_shm.close()
                except OSError:
                    pass
                self._in_shm = None
            cap = max(len(data), 1 << 20)
            cap = (cap + 65535) & ~65535
            in_name = _srv().next_shm_name("sv_in")
            self.proc.stdin.write(f"INSHM {in_name} {cap}\n")
            self.proc.stdin.flush()
            try:
                in_line = self._readline(_srv().VISION_ENCODE_S, "the image could not be staged").strip()
            except RuntimeError as e:
                self.stopped = True
                raise ValueError(str(e)) from None
            if in_line.startswith("ERR") and "/dev/shm" in in_line:
                return self._shm_full(in_line)
            if not in_line.startswith("OK"):
                raise ValueError("the image could not be staged: " + (in_line[4:] if in_line.startswith("ERR") else
                                                                      "the vision encoder stopped"))
            in_shm = _srv().VisionShmIn(in_name, cap)
            self._in_shm = in_shm
        in_shm.write(data)
        out_name = _srv().next_shm_name("sv")
        cmd = "ENCSO" if overview_only else "ENCS"
        self.proc.stdin.write(f"{cmd} shm:{in_shm.name}:{len(data)} shm:{out_name}\n")
        self.proc.stdin.flush()
        try:
            line = self._readline(_srv().VISION_ENCODE_S, "the image could not be read").strip()
        except RuntimeError as e:
            self.stopped = True
            raise ValueError(str(e)) from None
        if line.startswith("ERR") and "/dev/shm" in line:
            return self._shm_full(line)
        if not line.startswith("OK"):
            if in_shm is not None:
                line_lower = line.lower()
                in_name = getattr(in_shm, "name", "")
                in_dead = hasattr(in_shm, "is_alive") and not in_shm.is_alive()
                in_err = (
                    bool(in_name and in_name in line)
                    or not line.startswith("ERR")
                    or any(
                        m in line_lower
                        for m in ("shm_open", "openfilemappingw", "mapviewoffile", "in_shm", "input shm")
                    )
                )
                if in_dead or in_err:
                    self._in_shm = None
                    try:
                        in_shm.close()
                    except OSError:
                        pass
            raise ValueError("the image could not be read: " + (line[4:] if line.startswith("ERR") else
                                                                "the vision encoder stopped"))
        parts = line.split()
        tokens = int(parts[1])
        nbytes = int(parts[5])
        if not overview_only:
            self._record_grid_locked(key, self._parse_ok_grid(parts))
        entry = _srv().VisionShmEntry(out_name, nbytes, key[:16], tokens)
        try:
            self.proc.stdin.write(f"REL {out_name}\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            pass
        return entry, tokens

    def _shm_full(self, line: str) -> None:
        """The reader found /dev/shm full: shared memory off until it starts again, one line in the log."""
        self.supports_shm = False
        in_shm = getattr(self, "_in_shm", None)
        self._in_shm = None
        if in_shm is not None:
            try:
                in_shm.close()
            except OSError:
                pass
        print(f"[strata] images: {line[4:]}; the pictures go through files from now on (a container needs a larger "
              "/dev/shm for shared memory, for example docker run --shm-size=1g)", flush=True)
        return None

    def warn_if_over_limit(self, tokens: int) -> None:
        """I7: one picture that became more than 4 times the limit is logged with the numbers, so the next report has them (the reader's own
        stderr has the warm-up line).  A reader built before the limit was enforced inside it (strata-vision refuses these now) still lets them by."""
        limit = getattr(self, "max_tokens", 0)
        if limit and tokens > 4 * limit:
            print(f"[strata] images: one picture became {tokens} image tokens, more than 4 times the limit of {limit} (vision.max_tokens); "
                  "the picture reader is not applying its limit. Update the engine, and send the line 'strata-vision: warmed up at N image "
                  "tokens' from the reader's log with the report", flush=True)

    def close(self):
        self._stop_async_start(mark_closed=True)
        in_shm = getattr(self, "_in_shm", None)
        self._in_shm = None
        if in_shm is not None:
            try:
                in_shm.close()
            except OSError:
                pass
        lock = getattr(self, "_start_lock", None) or contextlib.nullcontext()
        with lock:
            proc, self.proc = self.proc, None
            self.stopped = True
        if proc is None:
            return
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except (OSError, _srv().subprocess.TimeoutExpired):
                pass

    def shutdown(self):
        """#914: close() for good: the server ends, so the encoder's directory (one ~10 MB .sve per image, on a tmpfs
        /tmp that is RAM) goes with it instead of piling up with every start.  unload() keeps it for the restart."""
        self.close()
        for obj, _ in list(getattr(self, "cache", {}).values()):
            if isinstance(obj, _srv().VisionShmEntry):
                obj.mark_evicted()
        if hasattr(self, "cache"):
            self.cache.clear()
        if hasattr(self, "grid_cache"):
            self.grid_cache.clear()
        if hasattr(self, "meta_cache"):
            self.meta_cache.clear()
        _srv().shutil.rmtree(self.dir, ignore_errors=True)

    def __del__(self):
        try:
            in_shm = getattr(self, "_in_shm", None)
            self._in_shm = None
            if in_shm is not None:
                in_shm.close()
            mod = sys.modules.get("serve.server")
            shm_cls = getattr(mod, "VisionShmEntry", _VisionShmEntry) if mod is not None else _VisionShmEntry
            for obj, _ in list(getattr(self, "cache", {}).values()):
                if isinstance(obj, shm_cls):
                    obj.mark_evicted()
        except Exception:  # noqa: BLE001
            pass


def build_embeddings_ref(service, encoded: list, pad: int, keys: list[str] | None = None,
                         held_temps: list[Path] | None = None):
    """Build the request's embeddings object (`VisionMixedRef`, `VisionShmRef`, or temporary `.sve` Path)
    and matching 16-hex `img_keys` list."""
    s = _srv()
    engine_shm = bool((getattr(service.engine, "info", None) or {}).get("vision_shm")) and s.shm_enabled()
    has_meta = any(isinstance(p, s.VisionMetaRef) for p, _ in encoded)
    if keys is None:
        keys = [
            p.key16 if isinstance(p, (s.VisionShmEntry, s.VisionMetaRef)) else Path(p).stem[:16]
            for p, _ in encoded
        ]
    if has_meta:
        mix_items = []
        owned_temps: list[Path] = []
        transferred_from_held: set[Path] = set()
        held_set = set(held_temps or ())
        try:
            for idx, (p, _) in enumerate(encoded):
                if isinstance(p, s.VisionMetaRef):
                    mix_items.append(p)
                elif isinstance(p, s.VisionShmEntry):
                    if engine_shm:
                        mix_items.append(p)
                    else:
                        k16 = keys[idx] if idx < len(keys) else p.key16
                        tmp = service.vision.dir / f"{k16}-req-{uuid.uuid4().hex[:12]}.sve"
                        try:
                            s.write_mixed_temporary(tmp, [p])
                        except BaseException as e:
                            if isinstance(e, OSError) and hasattr(service.vision, "invalidate_shm"):
                                service.vision.invalidate_shm([p], err_text=str(e))
                            try:
                                tmp.unlink(missing_ok=True)
                            except OSError:
                                pass
                            raise
                        owned_temps.append(tmp)
                        mix_items.append(tmp)
                else:
                    pp = Path(p)
                    if pp in held_set:
                        transferred_from_held.add(pp)
                        owned_temps.append(pp)
                        mix_items.append(pp)
                    else:
                        k16 = keys[idx] if idx < len(keys) else None
                        staged = service._stage_file_for_mix(pp, key16=k16)
                        owned_temps.append(staged)
                        mix_items.append(staged)
            ref = s.VisionMixedRef(mix_items, temp_files=owned_temps)
            if held_temps is not None and transferred_from_held:
                held_temps[:] = [p for p in held_temps if p not in transferred_from_held]
            return ref, list(keys)
        except BaseException:
            for tf in owned_temps:
                if tf not in transferred_from_held:
                    try:
                        tf.unlink(missing_ok=True)
                    except OSError:
                        pass
            raise
    all_shm = all(isinstance(p, s.VisionShmEntry) for p, _ in encoded)
    if engine_shm and all_shm:
        return s.VisionShmRef([p for p, _ in encoded]), [p.key16 for p, _ in encoded]
    total_bytes = sum(p.nbytes if isinstance(p, s.VisionShmEntry) else Path(p).stat().st_size for p, _ in encoded)
    combined = s.combined_embeddings_path(service.vision.dir, total_bytes)
    try:
        if any(isinstance(p, s.VisionShmEntry) for p, _ in encoded):
            s.write_mixed_temporary(combined, [p for p, _ in encoded])
        else:
            s.write_temporary(combined, [p for p, _ in encoded])
    except BaseException as e:
        if (isinstance(e, OSError)
                and any(isinstance(p, s.VisionShmEntry) for p, _ in encoded)
                and hasattr(service.vision, "invalidate_shm")):
            service.vision.invalidate_shm(
                [p for p, _ in encoded if isinstance(p, s.VisionShmEntry)],
                err_text=str(e),
            )
        try:
            combined.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return combined, list(keys)


def materialize_full_embeddings(service, lazy_fallback: dict, cancel, telemetry: dict,
                                holding_fifo: bool = False):
    """Race fallback for ERR IMAGE_CACHE_MISS: encode any metadata-only images and rebuild full embeddings."""
    t0 = _srv().time.perf_counter()
    norm_items = lazy_fallback["norm_items"]
    pad = lazy_fallback["pad"]
    encoded: list = [None] * len(norm_items)
    missing: list[int] = []
    keep_objs: list = []
    held_shm: list = []
    held_temps: list[Path] = []
    try:
        for k, (_, key32, _) in enumerate(norm_items):
            hit = (
                service.vision.lookup_emb_cached(key32, held_shm=held_shm, held_temps=held_temps)
                if hasattr(service.vision, "lookup_emb_cached") else None
            )
            if hit is not None:
                encoded[k] = hit
                keep_objs.append(hit[0])
                telemetry["vision_hit"] = telemetry.get("vision_hit", 0) + 1
            else:
                missing.append(k)
        if missing:
            fresh = service._encode_vision_items(
                norm_items, missing, keep_objs, cancel, telemetry,
                holding_fifo=holding_fifo, held_shm=held_shm, held_temps=held_temps,
            )
            for idx, res in fresh.items():
                encoded[idx] = res
            telemetry["vision_miss"] = telemetry.get("vision_miss", 0) + len(missing)
        telemetry["vision_ms"] = telemetry.get("vision_ms", 0.0) + (_srv().time.perf_counter() - t0) * 1000.0
        emb_ref, _ = service._build_embeddings_ref(
            encoded, pad, keys=[it[2] for it in norm_items],
            held_temps=held_temps,
        )
        return emb_ref
    finally:
        service._release_held_vision(held_shm, held_temps)
