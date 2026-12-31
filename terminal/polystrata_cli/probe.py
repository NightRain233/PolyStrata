"""Local PolyStrata server discovery, capability probing, and proxy-safe helpers."""
from __future__ import annotations

import ipaddress
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Mapping

DEFAULT_SERVER_URL = "http://127.0.0.1:8080"
_BASE_NO_PROXY = ("127.0.0.1", "localhost", "::1")
_VALID_SERVICES = frozenset({"strata", "polystrata"})


class _NoCrossHostRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject cross-host redirects and scheme downgrades when probing a server."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        orig = urllib.parse.urlsplit(req.full_url)
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        dest = urllib.parse.urlsplit(resolved)
        orig_scheme = orig.scheme.lower()
        dest_scheme = dest.scheme.lower()
        orig_port = orig.port or (443 if orig_scheme == "https" else 80)
        dest_port = dest.port or (443 if dest_scheme == "https" else 80)
        unsafe_scheme = dest_scheme not in ("http", "https") or (orig_scheme == "https" and dest_scheme != "https")
        cross_host = (orig.hostname or "").lower() != (dest.hostname or "").lower() or orig_port != dest_port
        if unsafe_scheme or cross_host:
            if fp is not None:
                try:
                    fp.close()
                except OSError:
                    pass
            reason = "unsafe" if unsafe_scheme else "cross-host"
            raise ConnectionError(f"Refusing {reason} redirect from {req.full_url} to {resolved}")
        return super().redirect_request(req, fp, code, msg, headers, resolved)


_LOOPBACK_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoCrossHostRedirectHandler())
_DEFAULT_OPENER = urllib.request.build_opener(_NoCrossHostRedirectHandler())


class ProbeError(RuntimeError):
    """Structured error raised while resolving or probing a PolyStrata server."""

    def __init__(self, kind: str, message: str, *, exit_code: int = 3) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.exit_code = exit_code


@dataclass
class ServerCapabilities:
    """Live runtime capabilities discovered from a PolyStrata server."""

    root_url: str
    v1_url: str
    api_key: str
    model_id: str
    max_context: int | None
    context_reported: bool
    vision: bool
    reasoning: bool
    reasoning_efforts: list[str] = field(default_factory=list)
    default_reasoning_effort: str | None = None
    loaded: bool = True
    available_models: list[str] = field(default_factory=list)
    dialects: list[str] = field(default_factory=list)


def _strip_host_brackets(host: str) -> str:
    cleaned = host.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _is_explicit_no_key(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == "none"


def has_effective_api_key(value: Any) -> bool:
    """Return True if *value* provides at least one non-empty API key other than 'none'."""
    if value is None or _is_explicit_no_key(value):
        return False
    if isinstance(value, (list, tuple)):
        return any(isinstance(k, str) and k.strip() and not _is_explicit_no_key(k) for k in value)
    if isinstance(value, str):
        return any(k.strip() and not _is_explicit_no_key(k) for k in value.split(","))
    return False


def first_effective_api_key(value: Any) -> str:
    """Return the first non-empty API key in *value* other than 'none', or ''."""
    if value is None or _is_explicit_no_key(value):
        return ""
    if isinstance(value, (list, tuple)):
        for item in value:
            if isinstance(item, str) and item.strip() and not _is_explicit_no_key(item):
                return item.strip()
        return ""
    if isinstance(value, str):
        for item in value.split(","):
            cleaned = item.strip()
            if cleaned and not _is_explicit_no_key(cleaned):
                return cleaned
    return ""


def is_loopback_host(host: str) -> bool:
    """Return True if *host* names a loopback host (localhost, 127.x.x.x, ::1, [::1])."""
    cleaned = _strip_host_brackets(host)
    if not cleaned:
        return False
    low = cleaned.lower()
    if low == "localhost":
        return True
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if addr.is_loopback:
        return True
    mapped = getattr(addr, "ipv4_mapped", None)
    return bool(mapped is not None and mapped.is_loopback)


def normalize_root_url(raw_url: str) -> str:
    """Validate and normalize a PolyStrata server base URL without trailing slash or /v1."""
    text = (raw_url or "").strip()
    if not text:
        raise ProbeError("invalid_target", "Server URL must not be empty.", exit_code=2)
    try:
        parsed = urllib.parse.urlsplit(text)
    except ValueError as exc:
        raise ProbeError("invalid_target", f"Invalid server URL {raw_url!r}: {exc}", exit_code=2) from exc

    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https"):
        raise ProbeError(
            "invalid_target",
            f"Unsupported URL scheme in {raw_url!r}: only http:// and https:// are allowed.",
            exit_code=2,
        )
    if not parsed.hostname:
        raise ProbeError("invalid_target", f"Server URL {raw_url!r} is missing a host.", exit_code=2)
    try:
        port = parsed.port
    except ValueError as exc:
        raise ProbeError("invalid_target", f"Invalid port in server URL {raw_url!r}: {exc}", exit_code=2) from exc
    if port is not None and not (1 <= port <= 65535):
        raise ProbeError(
            "invalid_target",
            f"Port {port} in {raw_url!r} is out of range (must be 1..65535).",
            exit_code=2,
        )
    if parsed.query or parsed.fragment:
        raise ProbeError(
            "invalid_target",
            f"Server base URL {raw_url!r} must not include a query string or fragment.",
            exit_code=2,
        )

    path = parsed.path.rstrip("/")
    if path.lower().endswith("/v1"):
        path = path[:-3].rstrip("/")
    return urllib.parse.urlunsplit((scheme, parsed.netloc, path, "", ""))


def resolve_server_target(
    url: str | None,
    port: int | None,
    api_key: str | None,
    env: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Resolve ``(root_url, api_key)`` using explicit flags, environment variables, and defaults."""
    env_map = os.environ if env is None else env
    raw_url_arg = (url or "").strip() if url is not None else ""
    if raw_url_arg and port is not None:
        raise ProbeError(
            "invalid_target",
            "Cannot pass both --url and --port; choose one to specify the PolyStrata server.",
            exit_code=2,
        )

    if raw_url_arg:
        raw_url = raw_url_arg
    elif port is not None:
        if isinstance(port, bool) or not isinstance(port, int) or not (1 <= port <= 65535):
            raise ProbeError(
                "invalid_target",
                f"Invalid --port value {port!r}: port must be an integer between 1 and 65535.",
                exit_code=2,
            )
        raw_url = f"http://127.0.0.1:{port}"
    else:
        raw_url = (
            (env_map.get("POLYSTRATA_URL") or "").strip()
            or (env_map.get("STRATA_URL") or "").strip()
            or DEFAULT_SERVER_URL
        )

    root_url = normalize_root_url(raw_url)
    resolved_key = (
        api_key
        if api_key
        else (env_map.get("POLYSTRATA_API_KEY") or env_map.get("STRATA_API_KEY") or "")
    )
    return root_url, resolved_key


def merge_no_proxy(env: Mapping[str, str], target_url: str = "") -> dict[str, str]:
    """Return a copy of *env* with loopback hosts merged into both NO_PROXY and no_proxy."""
    out = dict(env)
    entries: list[str] = []
    seen: set[str] = set()

    def _add(item: str) -> None:
        cleaned = _strip_host_brackets(item)
        if not cleaned:
            return
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            entries.append(cleaned)

    for var in ("NO_PROXY", "no_proxy"):
        raw = out.get(var, "")
        if not raw:
            continue
        for token in raw.split(","):
            tok = token.strip()
            if tok:
                _add(tok)

    for host in _BASE_NO_PROXY:
        _add(host)

    if target_url:
        try:
            parsed = urllib.parse.urlsplit(target_url)
            host = parsed.hostname or ""
        except ValueError:
            host = ""
        if host and is_loopback_host(host):
            _add(host)

    merged = ",".join(entries)
    out["NO_PROXY"] = merged
    out["no_proxy"] = merged
    return out


def _open_url(request: urllib.request.Request, *, timeout: float) -> Any:
    host = ""
    try:
        host = urllib.parse.urlsplit(request.full_url).hostname or ""
    except ValueError:
        host = ""
    if is_loopback_host(host):
        return _LOOPBACK_OPENER.open(request, timeout=timeout)
    return _DEFAULT_OPENER.open(request, timeout=timeout)


def _http_get_json(url: str, *, api_key: str = "", timeout: float = 5.0) -> tuple[int, Any]:
    headers = {"Accept": "application/json", "User-Agent": "PolyStrata-CLI"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with _open_url(req, timeout=timeout) as resp:
            status = int(getattr(resp, "status", 200) or 200)
            body = resp.read()
    except urllib.error.HTTPError as exc:
        status = int(exc.code)
        try:
            body = exc.read()
        except OSError:
            body = b""
    except (urllib.error.URLError, TimeoutError, socket.timeout, OSError) as exc:
        raise ConnectionError(str(exc)) from exc

    if not body:
        return status, None
    try:
        return status, json.loads(body.decode("utf-8", "replace"))
    except ValueError:
        return status, None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value > 0:
        return value
    return None


def _is_image_only_model(entry: Mapping[str, Any]) -> bool:
    arch = entry.get("architecture")
    if not isinstance(arch, Mapping):
        return False
    outputs = arch.get("output_modalities")
    if not isinstance(outputs, list) or not outputs:
        return False
    norm = [str(m).strip().lower() for m in outputs if str(m).strip()]
    return norm == ["image"]


def _entry_matches_name(entry: Mapping[str, Any], target_lower: str) -> bool:
    entry_id = str(entry.get("id") or "").strip().lower()
    if entry_id == target_lower:
        return True
    aliases = entry.get("aliases")
    if isinstance(aliases, list):
        return any(str(a).strip().lower() == target_lower for a in aliases)
    return False


def _select_model(
    text_models: list[dict[str, Any]],
    health: Mapping[str, Any],
    *,
    root_url: str,
    model_override: str | None,
) -> tuple[dict[str, Any] | None, str, list[str]]:
    available: list[str] = []
    seen_ids: set[str] = set()
    for entry in text_models:
        if entry.get("alias_of"):
            continue
        mid = str(entry.get("id") or "").strip()
        if mid and mid.lower() not in seen_ids:
            seen_ids.add(mid.lower())
            available.append(mid)
    if not available:
        for entry in text_models:
            mid = str(entry.get("id") or "").strip()
            if mid and mid.lower() not in seen_ids:
                seen_ids.add(mid.lower())
                available.append(mid)

    health_model = str(health.get("model") or "").strip()
    health_loaded = health.get("loaded")

    if model_override:
        want = model_override.strip()
        want_low = want.lower()
        primary = [e for e in text_models if not e.get("alias_of")]
        for pool in (primary, text_models):
            for entry in pool:
                if _entry_matches_name(entry, want_low):
                    return entry, str(entry.get("id") or want).strip(), available
        if not text_models and health_loaded is True and health_model and health_model.lower() == want_low:
            return None, health_model, [health_model]
        avail_str = ", ".join(available) if available else "(none)"
        raise ProbeError(
            "model_not_found",
            f"Model {want!r} is not available on {root_url}. Available models: {avail_str}.",
            exit_code=2,
        )

    for entry in text_models:
        status = entry.get("status")
        if (
            not entry.get("alias_of")
            and isinstance(status, Mapping)
            and str(status.get("value") or "").lower() == "loaded"
        ):
            mid = str(entry.get("id") or "").strip()
            if mid:
                return entry, mid, available

    for entry in text_models:
        if not entry.get("alias_of"):
            mid = str(entry.get("id") or "").strip()
            if mid:
                return entry, mid, available

    for entry in text_models:
        mid = str(entry.get("id") or "").strip()
        if mid:
            return entry, mid, available

    if health_loaded is False:
        raise ProbeError(
            "no_model_loaded",
            f"PolyStrata server at {root_url} has no model loaded and no auto-loadable models.",
            exit_code=3,
        )
    if health_model:
        return None, health_model, [health_model]
    raise ProbeError(
        "no_model_loaded",
        f"PolyStrata server at {root_url} did not report any available text model.",
        exit_code=3,
    )


def _extract_max_context(
    selected: Mapping[str, Any] | None,
    health: Mapping[str, Any],
    status_payload: Mapping[str, Any],
    *,
    inherit_active: bool = True,
) -> tuple[int | None, bool]:
    candidates: list[Any] = []
    if selected is not None:
        meta = selected.get("meta")
        candidates.extend(
            [
                selected.get("max_context_length"),
                selected.get("context_length"),
                selected.get("max_model_len"),
                meta.get("n_ctx") if isinstance(meta, Mapping) else None,
            ]
        )
    if inherit_active:
        candidates.append(health.get("max_context"))
        ctx_obj = status_payload.get("context")
        if isinstance(ctx_obj, Mapping):
            candidates.append(ctx_obj.get("native"))
        candidates.append(status_payload.get("cache_max_tokens"))

    for cand in candidates:
        val = _positive_int(cand)
        if val is not None:
            return val, True
    return None, False


def probe_server(
    root_url: str,
    *,
    api_key: str = "",
    model_override: str | None = None,
    timeout: float = 5.0,
) -> ServerCapabilities:
    """Probe a running PolyStrata server via /health, /v1/models, and optional /v1/status."""
    norm_root = normalize_root_url(root_url)
    v1_url = f"{norm_root}/v1"

    try:
        # Never send Authorization to /health before confirming this endpoint is PolyStrata.
        health_code, health_data = _http_get_json(f"{norm_root}/health", api_key="", timeout=timeout)
    except ConnectionError as exc:
        raise ProbeError(
            "unreachable",
            (
                f"Cannot reach PolyStrata server at {norm_root} ({exc}). "
                "Start the server first: run `polystrata setup --yes -d` to download and start a model in the background, or "
                "`polystrata serve /path/to/model.gguf -d` (or `polystrata serve -d` if already installed)."
            ),
            exit_code=3,
        ) from exc

    if (
        health_code != 200
        or not isinstance(health_data, dict)
        or str(health_data.get("service") or "").strip().lower() not in _VALID_SERVICES
    ):
        raise ProbeError(
            "not_polystrata",
            f"The service at {norm_root} is not a PolyStrata server. Check --port or --url.",
            exit_code=3,
        )

    try:
        models_code, models_data = _http_get_json(f"{norm_root}/v1/models", api_key=api_key, timeout=timeout)
    except ConnectionError as exc:
        raise ProbeError(
            "unreachable",
            f"Lost connection to PolyStrata server at {norm_root} while querying /v1/models ({exc}).",
            exit_code=3,
        ) from exc

    if models_code in (401, 403):
        raise ProbeError(
            "auth_failed",
            (
                f"Authentication failed for PolyStrata server at {norm_root} (HTTP {models_code}). "
                "Provide --api-key or set POLYSTRATA_API_KEY / STRATA_API_KEY."
            ),
            exit_code=4,
        )
    if models_code >= 500:
        raise ProbeError(
            "server_error",
            f"PolyStrata server at {norm_root} returned HTTP {models_code} for /v1/models.",
            exit_code=3,
        )

    raw_list = models_data.get("data") if isinstance(models_data, dict) and models_code == 200 else []
    text_models = [
        entry
        for entry in (raw_list if isinstance(raw_list, list) else [])
        if isinstance(entry, dict) and not _is_image_only_model(entry)
    ]
    selected, model_id, available = _select_model(
        text_models, health_data, root_url=norm_root, model_override=model_override
    )

    status_payload: dict[str, Any] = {}
    try:
        status_code, status_data = _http_get_json(f"{norm_root}/v1/status", api_key=api_key, timeout=timeout)
        if status_code in (401, 403):
            raise ProbeError(
                "auth_failed",
                (
                    f"Authentication failed for PolyStrata server at {norm_root} (HTTP {status_code}). "
                    "Provide --api-key or set POLYSTRATA_API_KEY / STRATA_API_KEY."
                ),
                exit_code=4,
            )
        if status_code == 200 and isinstance(status_data, dict):
            status_payload = status_data
    except ConnectionError:
        status_payload = {}

    health_model = str(health_data.get("model") or "").strip()
    selected_is_active = (
        selected is None
        or not health_model
        or model_id.lower() == health_model.lower()
        or str(selected.get("alias_of") or "").strip().lower() == health_model.lower()
    )

    max_context, context_reported = _extract_max_context(
        selected, health_data, status_payload, inherit_active=selected_is_active
    )

    input_modalities: list[str] = []
    if selected is not None and isinstance(selected.get("architecture"), Mapping):
        raw_in = selected["architecture"].get("input_modalities")
        if isinstance(raw_in, list):
            input_modalities = [str(m).strip().lower() for m in raw_in]
    status_vision = status_payload.get("vision")
    if selected is not None and not selected_is_active:
        vision = "image" in input_modalities
    else:
        vision = (
            "image" in input_modalities
            or bool(health_data.get("images"))
            or bool(isinstance(status_vision, Mapping) and status_vision.get("enabled"))
        )

    efforts: list[str] = []
    if selected is not None and isinstance(selected.get("supported_reasoning_efforts"), list):
        efforts = [str(e).strip() for e in selected["supported_reasoning_efforts"] if str(e).strip()]
    status_re = status_payload.get("reasoning_effort")
    default_effort: str | None = None
    if selected_is_active and isinstance(status_re, Mapping):
        if not efforts and isinstance(status_re.get("supported_efforts"), list):
            efforts = [str(e).strip() for e in status_re["supported_efforts"] if str(e).strip()]
        raw_default = status_re.get("default_effort")
        if isinstance(raw_default, str) and raw_default.strip():
            default_effort = raw_default.strip()

    reasoning = bool(efforts) or (default_effort is not None and default_effort.lower() != "none")
    selected_loaded = bool(
        selected is not None
        and isinstance(selected.get("status"), Mapping)
        and str(selected["status"].get("value") or "").lower() == "loaded"
    )
    loaded = selected_loaded if (selected is not None and not selected_is_active) else (
        bool(health_data.get("loaded")) or selected_loaded
    )

    raw_dialects = status_payload.get("dialects")
    dialects = [str(d) for d in raw_dialects] if isinstance(raw_dialects, list) else []

    return ServerCapabilities(
        root_url=norm_root,
        v1_url=v1_url,
        api_key=api_key,
        model_id=model_id,
        max_context=max_context,
        context_reported=context_reported,
        vision=vision,
        reasoning=reasoning,
        reasoning_efforts=efforts,
        default_reasoning_effort=default_effort,
        loaded=loaded,
        available_models=available,
        dialects=dialects,
    )
