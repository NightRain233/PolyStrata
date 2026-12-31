#!/bin/sh
# PolyStrata one-line installer for Linux (x86_64, aarch64) and macOS (Apple Silicon arm64).
#
#   curl -fsSL https://github.com/simplexai-labs/PolyStrata/releases/latest/download/polystrata-install.sh | sh
#
# Environment overrides (all optional, no sudo required):
#   POLYSTRATA_VERSION      Release tag or version (default: latest; e.g. v0.2.20 or 0.2.20)
#   POLYSTRATA_RELEASE_URL  Base URL of the release assets (overrides POLYSTRATA_VERSION URL)
#   POLYSTRATA_INSTALL_DIR  Installation root (default: ${XDG_DATA_HOME:-$HOME/.local/share}/polystrata)
#   POLYSTRATA_BIN_DIR      Directory for the polystrata symlink (default: $HOME/.local/bin)
#   POLYSTRATA_PLATFORM     Platform override (linux-x86_64, linux-aarch64, macos-arm64, or linux-x86_64-hip-<family>)
set -eu

WORK_DIR=""
INCOMING_DIR=""

cleanup() {
  if [ -n "${INCOMING_DIR:-}" ] && [ -e "$INCOMING_DIR" ]; then
    rm -rf "$INCOMING_DIR" 2>/dev/null || true
  fi
  if [ -n "${WORK_DIR:-}" ] && [ -e "$WORK_DIR" ]; then
    rm -rf "$WORK_DIR" 2>/dev/null || true
  fi
}

say() { printf '%s\n' "$*"; }
die() { printf 'polystrata installer: %s\n' "$*" >&2; exit 1; }

is_safe_token() {
  case "$1" in
    ""|"."|".."|*/*|*\\*|*..*|*[!A-Za-z0-9._+-]*) return 1 ;;
  esac
  return 0
}

is_valid_sha256() {
  case "$1" in
    *[!0-9a-f]*) return 1 ;;
  esac
  [ "${#1}" -eq 64 ]
}

abs_path() {
  ap_in=$1
  case "$ap_in" in
    /*) ap_out=$ap_in ;;
    *) ap_out="$(pwd -P)/$ap_in" ;;
  esac
  while [ "$ap_out" != "/" ]; do
    case "$ap_out" in
      */) ap_out=${ap_out%/} ;;
      *) break ;;
    esac
  done
  printf '%s' "$ap_out"
}

check_tar_paths() {
  # Reject absolute paths, backslashes, ".." segments, link-syntax lookalikes, and control chars.
  awk '
    {
      p = $0
      if (p == "") { print "<empty>"; exit 1 }
      if (p ~ /[\001-\037\177]/) { print p; exit 1 }
      if (substr(p, 1, 1) == "/") { print p; exit 1 }
      if (index(p, "\\") > 0) { print p; exit 1 }
      if (index(p, " -> ") > 0 || index(p, " link to ") > 0) { print p; exit 1 }
      n = split(p, segs, "/")
      for (i = 1; i <= n; i++) {
        if (segs[i] == "..") { print p; exit 1 }
      }
    }
  ' "$1"
}

check_tar_links() {
  # Strict type whitelist: only regular files (-), directories (d), and safe relative symlinks (l).
  # Reject hardlinks (h), FIFOs (p), devices (b/c), sockets (s), and any symlink escaping via /, \, or ..
  awk '
    {
      line = $0
      if (line == "") { print "<empty>"; exit 1 }
      if (line ~ /[\001-\037\177]/) { print line; exit 1 }
      first = substr(line, 1, 1)
      if (first != "-" && first != "d" && first != "l") {
        print line
        exit 1
      }
      if (index(line, " link to ") > 0) {
        print line
        exit 1
      }
      if (first == "l") {
        pos = index(line, " -> ")
        if (pos == 0) {
          print line
          exit 1
        }
        target = substr(line, pos + 4)
        if (index(target, " -> ") > 0) {
          print line
          exit 1
        }
        if (target == "" || substr(target, 1, 1) == "/" || index(target, "\\") > 0) {
          print line
          exit 1
        }
        n = split(target, segs, "/")
        for (i = 1; i <= n; i++) {
          if (segs[i] == "..") {
            print line
            exit 1
          }
        }
      }
    }
  ' "$1"
}

probe_gpu() {
  probe_os=$1
  gpu=""
  if command -v nvidia-smi >/dev/null 2>&1; then
    names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)
    case "$names" in
      *[Ff]ailed*|*NVIDIA-SMI*|*"couldn't communicate"*|*"No devices"*) names="" ;;
    esac
    if [ -n "$names" ]; then
      gpu=$(printf '%s\n' "$names" | sed 's/^ *//; s/ *$//' | awk 'NF { c[$0]++; if (!($0 in o)) { o[$0]=++n; k[n]=$0 } } END { for (i=1; i<=n; i++) printf "%s%s%s", (i>1?", ":""), (c[k[i]]>1?c[k[i]] " x ":""), k[i] }')
    fi
  fi
  if [ -z "$gpu" ] && [ "$probe_os" = "Linux" ] && command -v rocminfo >/dev/null 2>&1; then
    gpu=$(rocminfo 2>/dev/null | sed -n 's/^[[:space:]]*Marketing Name:[[:space:]]*//p' | grep -vi 'CPU' | head -1 || true)
  fi
  if [ -z "$gpu" ] && [ "$probe_os" = "Linux" ] && command -v lspci >/dev/null 2>&1; then
    gpu=$(lspci 2>/dev/null | grep -iE '^[^ ]+ (vga compatible controller|3d controller|display controller)[^:]*:' \
      | sed 's/^[^ ]* [^:]*: *//' \
      | grep -iE 'NVIDIA|AMD|ATI|Intel' \
      | head -1 || true)
  fi
  if [ -z "$gpu" ] && [ "$probe_os" = "Darwin" ] && command -v system_profiler >/dev/null 2>&1; then
    gpu=$(system_profiler SPDisplaysDataType 2>/dev/null | sed -n 's/^ *Chipset Model: //p' | head -1 || true)
  fi
  printf '%s' "$gpu"
}

hip_family_rank() {
  case "$1" in
    rdna4) printf '5' ;;
    rdna3) printf '4' ;;
    rdna2) printf '3' ;;
    rdna1) printf '2' ;;
    igpu) printf '1' ;;
    *) printf '0' ;;
  esac
}

detect_linux_hip_family() {
  # Skip AMD HIP selection when a working NVIDIA GPU is present.
  if command -v nvidia-smi >/dev/null 2>&1; then
    nv_names=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true)
    case "$nv_names" in
      ""|*[Ff]ailed*|*NVIDIA-SMI*|*"couldn't communicate"*|*"No devices"*) ;;
      *) return 0 ;;
    esac
  fi

  # Pick the highest-priority detected family across all devices (rdna4 > rdna3 > rdna2 > rdna1 > igpu)
  # so hybrid desktop APU + discrete Radeon systems never mis-select the integrated GPU.
  best_fam=""
  best_rank=0

  # 1. Kernel KFD topology (no ROCm install needed; maps gfx_target_version -> release family).
  for props in /sys/class/kfd/kfd/topology/nodes/*/properties; do
    [ -r "$props" ] || continue
    ver=$(awk '$1 == "gfx_target_version" && $2 > 0 { print $2; exit }' "$props" 2>/dev/null || true)
    cand=""
    case "$ver" in
      120000|120001) cand="rdna4" ;;
      110000|110001|110002|110501) cand="rdna3" ;;
      110003|110500) cand="igpu" ;;
      100300|100301|100302) cand="rdna2" ;;
      100100|100102) cand="rdna1" ;;
    esac
    if [ -n "$cand" ]; then
      cand_rank=$(hip_family_rank "$cand")
      if [ "$cand_rank" -gt "$best_rank" ]; then
        best_fam=$cand
        best_rank=$cand_rank
      fi
    fi
  done
  if [ -n "$best_fam" ]; then
    printf '%s' "$best_fam"
    return 0
  fi

  # 2. rocminfo fallback when ROCm is installed (scan every GPU agent).
  if command -v rocminfo >/dev/null 2>&1; then
    for gfx in $(rocminfo 2>/dev/null | awk '/^[[:space:]]*Name:[[:space:]]*gfx[0-9a-fA-F]+/ { print tolower($2) }' || true); do
      cand=""
      case "$gfx" in
        gfx1200|gfx1201) cand="rdna4" ;;
        gfx1100|gfx1101|gfx1102|gfx1151) cand="rdna3" ;;
        gfx1103|gfx1150) cand="igpu" ;;
        gfx1030|gfx1031|gfx1032) cand="rdna2" ;;
        gfx1010|gfx1012) cand="rdna1" ;;
      esac
      if [ -n "$cand" ]; then
        cand_rank=$(hip_family_rank "$cand")
        if [ "$cand_rank" -gt "$best_rank" ]; then
          best_fam=$cand
          best_rank=$cand_rank
        fi
      fi
    done
    if [ -n "$best_fam" ]; then
      printf '%s' "$best_fam"
      return 0
    fi
  fi

  # 3. PCI ID / name fallback (covers Strix Halo 1002:1586 / Radeon 8060S/8050S when KFD is restricted).
  # Ordered strictly highest-priority first: rdna4 > rdna3 (incl. Strix Halo) > rdna2 > rdna1 > igpu.
  if command -v lspci >/dev/null 2>&1; then
    amd_pci=$(lspci -nn 2>/dev/null | grep -iE '(vga compatible controller|3d controller|display controller)' | grep -iE '1002:|AMD|ATI|Radeon' || true)
    case "$amd_pci" in
      *"RX 9070"*|*"RX 9060"*|*R9700*) printf '%s' "rdna4"; return 0 ;;
      *1002:1586*|*8060S*|*8050S*|*8040S*|*"RX 7900"*|*"RX 7800"*|*"RX 7700"*|*"RX 7600"*|*W7900*|*W7800*|*W7700*|*W7600*) printf '%s' "rdna3"; return 0 ;;
      *"RX 6950"*|*"RX 6900"*|*"RX 6800"*|*"RX 6750"*|*"RX 6700"*|*"RX 6650"*|*"RX 6600"*) printf '%s' "rdna2"; return 0 ;;
      *"RX 5700"*|*"RX 5600"*|*"RX 5500"*) printf '%s' "rdna1"; return 0 ;;
      *890M*|*880M*|*780M*|*760M*) printf '%s' "igpu"; return 0 ;;
    esac
  fi
  return 0
}

write_python_wrapper() {
  wrapper_root=$1
  wrapper_entry=$2
  mkdir -p "$wrapper_root/bin"
  cat > "$wrapper_root/bin/polystrata" <<EOF
#!/bin/sh
set -eu
self=\$0
while [ -L "\$self" ]; do
  dir=\$(CDPATH= cd -- "\$(dirname -- "\$self")" && pwd -P)
  target=\$(readlink "\$self")
  case "\$target" in
    /*) self=\$target ;;
    *) self=\$dir/\$target ;;
  esac
done
HERE=\$(CDPATH= cd -- "\$(dirname -- "\$self")" && pwd -P)
ROOT=\$(CDPATH= cd -- "\$HERE/.." && pwd -P)
if [ "\${1:-}" = "--version" ] || [ "\${1:-}" = "-V" ]; then
  if [ -f "\$ROOT/VERSION" ]; then
    ver=\$(tr -d '\r\n' < "\$ROOT/VERSION")
  else
    ver="unknown"
  fi
  printf 'PolyStrata %s\n' "\$ver"
  exit 0
fi
PY=""
if [ -n "\${POLYSTRATA_PYTHON:-}" ] && [ -x "\$POLYSTRATA_PYTHON" ]; then
  PY=\$POLYSTRATA_PYTHON
elif [ -x "\$ROOT/python/bin/python3" ]; then
  PY=\$ROOT/python/bin/python3
  PYTHONNOUSERSITE=1
  export PYTHONNOUSERSITE
  unset PYTHONHOME PYTHONPATH
else
  PY=\$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)
fi
[ -n "\$PY" ] || { printf 'polystrata: python3 not found\n' >&2; exit 5; }
exec "\$PY" "\$ROOT/$wrapper_entry" "\$@"
EOF
  chmod 0755 "$wrapper_root/bin/polystrata"
}

print_path_hint() {
  bin_dir=$1
  shell_name=$(basename "${SHELL:-sh}")
  say "  Note: $bin_dir is not on your PATH."
  case "$shell_name" in
    zsh)
      say "  Add it to ~/.zshrc:"
      say "    echo 'export PATH=\"$bin_dir:\$PATH\"' >> ~/.zshrc && . ~/.zshrc"
      ;;
    bash)
      say "  Add it to ~/.bashrc:"
      say "    echo 'export PATH=\"$bin_dir:\$PATH\"' >> ~/.bashrc && . ~/.bashrc"
      ;;
    fish)
      say "  Add it to fish:"
      say "    fish_add_path \"$bin_dir\""
      ;;
    *)
      say "  Add it to ~/.profile:"
      say "    echo 'export PATH=\"$bin_dir:\$PATH\"' >> ~/.profile && . ~/.profile"
      ;;
  esac
}

print_fetch_err() {
  if [ -s "$WORK_DIR/fetch.err" ]; then
    sed 's/^/  /' "$WORK_DIR/fetch.err" >&2
  fi
}

main() {
  # ---- 0. prerequisites
  if command -v curl >/dev/null 2>&1; then
    fetch() {
      curl -fsSL --connect-timeout 15 --speed-limit 1 --speed-time 60 --retry 2 --retry-delay 2 -o "$2" "$1"
    }
  elif command -v wget >/dev/null 2>&1; then
    if wget --help 2>&1 | grep -q -- '--connect-timeout'; then
      fetch() {
        wget -q --dns-timeout=15 --connect-timeout=15 --read-timeout=60 --tries=3 --waitretry=2 -O "$2" "$1"
      }
    else
      fetch() {
        wget -q -T 60 -O "$2" "$1"
      }
    fi
  else
    die "neither curl nor wget was found. Install curl or wget and run this script again."
  fi

  if command -v sha256sum >/dev/null 2>&1; then
    sha256_file() { sha256sum "$1" | awk '{print tolower($1)}'; }
  elif command -v shasum >/dev/null 2>&1; then
    sha256_file() { shasum -a 256 "$1" | awk '{print tolower($1)}'; }
  else
    die "neither sha256sum nor shasum was found, so downloads cannot be verified."
  fi

  command -v tar >/dev/null 2>&1 || die "tar was not found. Install tar and run this script again."

  # ---- 1. configuration & platform detection
  req_version="${POLYSTRATA_VERSION:-}"
  if [ -n "${POLYSTRATA_RELEASE_URL:-}" ]; then
    release_url="${POLYSTRATA_RELEASE_URL%/}"
  elif [ -n "$req_version" ] && [ "$req_version" != "latest" ]; then
    is_safe_token "$req_version" || die "invalid POLYSTRATA_VERSION: $req_version"
    release_tag="v${req_version#v}"
    release_url="https://github.com/simplexai-labs/PolyStrata/releases/download/$release_tag"
  else
    release_url="https://github.com/simplexai-labs/PolyStrata/releases/latest/download"
  fi
  [ -n "$release_url" ] || die "POLYSTRATA_RELEASE_URL is empty."

  install_dir=$(abs_path "${POLYSTRATA_INSTALL_DIR:-${XDG_DATA_HOME:-$HOME/.local/share}/polystrata}")
  bin_dir=$(abs_path "${POLYSTRATA_BIN_DIR:-$HOME/.local/bin}")

  os=$(uname -s)
  arch=$(uname -m)
  explicit_platform=""
  fallback_platform=""
  if [ -n "${POLYSTRATA_PLATFORM:-}" ]; then
    explicit_platform="1"
    platform="$POLYSTRATA_PLATFORM"
    case "$platform" in
      linux-x86_64|linux-aarch64|macos-arm64|linux-x86_64-hip-rdna4|linux-x86_64-hip-rdna3|linux-x86_64-hip-igpu|linux-x86_64-hip-rdna2|linux-x86_64-hip-rdna1) ;;
      *) die "unsupported POLYSTRATA_PLATFORM: $platform (expected linux-x86_64, linux-aarch64, macos-arm64, or linux-x86_64-hip-<family>)" ;;
    esac
  else
    case "$os-$arch" in
      Linux-x86_64|Linux-amd64)
        platform="linux-x86_64"
        hip_family=$(detect_linux_hip_family || true)
        if [ -n "$hip_family" ]; then
          platform="linux-x86_64-hip-$hip_family"
          fallback_platform="linux-x86_64"
        fi
        ;;
      Linux-aarch64|Linux-arm64) platform="linux-aarch64" ;;
      Darwin-arm64|Darwin-aarch64) platform="macos-arm64" ;;
      Darwin-x86_64)
        die "Intel Macs (Darwin x86_64) are not supported. PolyStrata for macOS requires Apple Silicon (M1 or newer)."
        ;;
      *)
        die "unsupported system ($os $arch). Supported: Linux x86_64, Linux aarch64, macOS Apple Silicon (arm64). On Windows, use polystrata-install.ps1."
        ;;
    esac
  fi

  gpu=$(probe_gpu "$os" || true)
  say "PolyStrata installer"
  say "  System: $os $arch ($platform)${gpu:+, GPU: $gpu}"
  say "  Source: $release_url"
  say "  Target: $install_dir"

  # ---- 2. fetch manifest (with SHA256SUMS.txt fallback) & verify archive SHA-256
  WORK_DIR=$(mktemp -d "${TMPDIR:-/tmp}/polystrata-install.XXXXXX") || die "failed to create temporary directory"
  trap cleanup EXIT INT TERM

  version=""
  filename=""
  want=""
  size=""
  version_from_fallback=""

  if fetch "$release_url/polystrata-manifest.txt" "$WORK_DIR/manifest.txt" 2>"$WORK_DIR/fetch.err"; then
    manifest_line=$(awk -v p="$platform" '
      { sub(/\r$/, "") }
      /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
      $1 == p { print $1 "\t" $2 "\t" $3 "\t" $4 "\t" $5; exit }
    ' "$WORK_DIR/manifest.txt")
    if [ -z "$manifest_line" ] && [ -z "$explicit_platform" ] && [ -n "$fallback_platform" ]; then
      say "  Note: release manifest has no $platform bundle; falling back to $fallback_platform."
      platform="$fallback_platform"
      manifest_line=$(awk -v p="$platform" '
        { sub(/\r$/, "") }
        /^[[:space:]]*#/ || /^[[:space:]]*$/ { next }
        $1 == p { print $1 "\t" $2 "\t" $3 "\t" $4 "\t" $5; exit }
      ' "$WORK_DIR/manifest.txt")
    fi
    [ -n "$manifest_line" ] || die "release manifest has no entry for $platform."
    version=$(printf '%s\n' "$manifest_line" | awk -F'\t' '{print $2}')
    filename=$(printf '%s\n' "$manifest_line" | awk -F'\t' '{print $3}')
    want=$(printf '%s\n' "$manifest_line" | awk -F'\t' '{print $4}')
    size=$(printf '%s\n' "$manifest_line" | awk -F'\t' '{print $5}')
  elif fetch "$release_url/SHA256SUMS.txt" "$WORK_DIR/SHA256SUMS.txt" 2>"$WORK_DIR/fetch.err"; then
    lookup_sha_line() {
      awk -v exact="polystrata-${1}.tar.gz" -v suffix="-${1}.tar.gz" '
        {
          sub(/\r$/, "")
          if ($0 ~ /^[[:space:]]*#/ || $0 ~ /^[[:space:]]*$/) next
          h = $1
          f = $2
          sub(/^\*/, "", f)
          sub(/^\.\//, "", f)
          if (f == exact) { print h "\t" f; found = 1; exit }
          if (!fallback && index(f, "polystrata-") == 1 && length(f) > length(suffix) && substr(f, length(f) - length(suffix) + 1) == suffix) {
            fallback = h "\t" f
          }
        }
        END { if (!found && fallback) print fallback }
      ' "$WORK_DIR/SHA256SUMS.txt"
    }
    sum_line=$(lookup_sha_line "$platform")
    if [ -z "$sum_line" ] && [ -z "$explicit_platform" ] && [ -n "$fallback_platform" ]; then
      say "  Note: SHA256SUMS.txt has no $platform archive; falling back to $fallback_platform."
      platform="$fallback_platform"
      sum_line=$(lookup_sha_line "$platform")
    fi
    [ -n "$sum_line" ] || die "SHA256SUMS.txt has no polystrata archive for $platform."
    want=$(printf '%s\n' "$sum_line" | awk -F'\t' '{print $1}')
    filename=$(printf '%s\n' "$sum_line" | awk -F'\t' '{print $2}')
    if [ -n "$req_version" ] && [ "$req_version" != "latest" ]; then
      version="${req_version#v}"
    elif [ "$filename" != "polystrata-${platform}.tar.gz" ]; then
      tmp_v="${filename#polystrata-}"
      version="${tmp_v%-"$platform".tar.gz}"
      version="${version#v}"
    else
      version="latest"
      version_from_fallback="1"
    fi
  else
    print_fetch_err
    die "could not download polystrata-manifest.txt or SHA256SUMS.txt from $release_url. Check your network connection and try again."
  fi

  is_safe_token "$version" || die "unsafe version token in release metadata: $version"
  is_safe_token "$filename" || die "unsafe filename in release metadata: $filename"
  want=$(printf '%s' "$want" | tr 'A-F' 'a-f')
  is_valid_sha256 "$want" || die "invalid SHA-256 digest in release metadata."

  case "$size" in
    ""|*[!0-9]*) say "  Package: $filename ($version)" ;;
    *) say "  Package: $filename ($version, $(( size / 1048576 )) MB)" ;;
  esac

  say "Downloading $filename..."
  archive="$WORK_DIR/archive.tar.gz"
  if ! fetch "$release_url/$filename" "$archive" 2>"$WORK_DIR/fetch.err"; then
    print_fetch_err
    die "failed to download $release_url/$filename. Nothing was installed."
  fi

  got=$(sha256_file "$archive")
  if [ "$got" != "$want" ]; then
    die "SHA-256 mismatch for $filename (got $got, expected $want). Refusing to install."
  fi
  say "  SHA-256 verified."

  # ---- 3. Tar Slip & strict symlink/node pre-check before touching install_dir
  tar -tzf "$archive" > "$WORK_DIR/tar.list" || die "archive is not a valid gzip tar file."
  [ -s "$WORK_DIR/tar.list" ] || die "archive is empty."
  tar -tvzf "$archive" > "$WORK_DIR/tar.verbose" || die "failed to inspect tar archive entries."

  list_count=$(wc -l < "$WORK_DIR/tar.list" | tr -d '[:space:]')
  verbose_count=$(wc -l < "$WORK_DIR/tar.verbose" | tr -d '[:space:]')
  if [ "$list_count" != "$verbose_count" ] || [ "$list_count" -eq 0 ]; then
    die "tar archive listing mismatch (possible embedded newline or corrupt archive)."
  fi
  if ! bad_entry=$(check_tar_paths "$WORK_DIR/tar.list"); then
    die "unsafe archive path rejected before extraction: $bad_entry"
  fi
  if ! bad_link=$(check_tar_links "$WORK_DIR/tar.verbose"); then
    die "unsafe archive link or special node rejected before extraction: $bad_link"
  fi

  # ---- 4. unpack into versioned staging dir (never touch user models or ~/.config/polystrata)
  if [ -e "$install_dir/current" ] && [ ! -L "$install_dir/current" ]; then
    die "$install_dir/current exists and is not a symlink; refusing to overwrite user data."
  fi
  if [ -d "$bin_dir/polystrata" ] && [ ! -L "$bin_dir/polystrata" ]; then
    die "$bin_dir/polystrata exists and is a directory; refusing to overwrite."
  fi

  mkdir -p "$install_dir/versions" "$bin_dir"
  INCOMING_DIR="$install_dir/versions/.incoming.$$"
  rm -rf "$INCOMING_DIR"
  mkdir -p "$INCOMING_DIR"

  tar -xzf "$archive" -C "$INCOMING_DIR" || die "failed to extract archive into $INCOMING_DIR."

  # Unwrap single top-level directory if present.
  if [ ! -f "$INCOMING_DIR/bin/polystrata" ] && [ ! -f "$INCOMING_DIR/polystrata.py" ] && [ ! -f "$INCOMING_DIR/terminal/polystrata.py" ]; then
    top_count=0
    top_dir=""
    for entry in "$INCOMING_DIR"/* "$INCOMING_DIR"/.[!.]* "$INCOMING_DIR"/..?*; do
      [ -e "$entry" ] || [ -L "$entry" ] || continue
      top_count=$((top_count + 1))
      if [ -d "$entry" ] && [ ! -L "$entry" ]; then
        top_dir="$entry"
      fi
    done
    if [ "$top_count" -eq 1 ] && [ -n "$top_dir" ]; then
      unwrap_dir="$install_dir/versions/.unwrap.$$"
      rm -rf "$unwrap_dir"
      mv "$top_dir" "$unwrap_dir"
      rm -rf "$INCOMING_DIR"
      mv "$unwrap_dir" "$INCOMING_DIR"
    fi
  fi

  if [ -f "$INCOMING_DIR/bin/polystrata" ]; then
    chmod 0755 "$INCOMING_DIR/bin/polystrata"
  elif [ -f "$INCOMING_DIR/polystrata.py" ]; then
    write_python_wrapper "$INCOMING_DIR" "polystrata.py"
  elif [ -f "$INCOMING_DIR/terminal/polystrata.py" ]; then
    write_python_wrapper "$INCOMING_DIR" "terminal/polystrata.py"
  else
    die "archive does not contain bin/polystrata or polystrata.py. Nothing was installed."
  fi

  if [ -n "$version_from_fallback" ] && [ -f "$INCOMING_DIR/VERSION" ]; then
    ver_from_file=$(head -n 1 "$INCOMING_DIR/VERSION" | tr -d '\r\n' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')
    ver_from_file="${ver_from_file#v}"
    if is_safe_token "$ver_from_file"; then
      version="$ver_from_file"
    fi
  fi

  # ---- 5. idempotent version placement with rollback + atomic symlink switch
  dest="$install_dir/versions/$version"
  backup="$install_dir/versions/.backup.$$"
  if [ -e "$dest" ] || [ -L "$dest" ]; then
    rm -rf "$backup"
    mv "$dest" "$backup" || die "failed to back up existing version $version."
    if mv "$INCOMING_DIR" "$dest"; then
      INCOMING_DIR=""
      rm -rf "$backup"
    else
      mv "$backup" "$dest" 2>/dev/null || true
      die "failed to move version $version into place; previous installation was restored."
    fi
  else
    mv "$INCOMING_DIR" "$dest" || die "failed to move version $version into place."
    INCOMING_DIR=""
  fi

  ln -sfn "versions/$version" "$install_dir/current"
  ln -sfn "$install_dir/current/bin/polystrata" "$bin_dir/polystrata"

  say "Installed PolyStrata $version -> $dest"
  say "  Command: $bin_dir/polystrata"
  case ":${PATH:-}:" in
    *":$bin_dir:"*)
      say "Run: polystrata --version"
      say "Next steps:"
      say "  polystrata setup --yes -d                 # download and start a model in background"
      say "  polystrata serve /path/to/model.gguf -d   # or serve a local GGUF directly"
      say "  polystrata claude                         # connect Claude Code (also: codex, opencode)"
      ;;
    *)
      print_path_hint "$bin_dir"
      say "Run now: $bin_dir/polystrata --version"
      say "Next steps:"
      say "  $bin_dir/polystrata setup --yes -d                 # download and start a model in background"
      say "  $bin_dir/polystrata serve /path/to/model.gguf -d   # or serve a local GGUF directly"
      say "  $bin_dir/polystrata claude                         # connect Claude Code (also: codex, opencode)"
      ;;
  esac
}

main "$@"
