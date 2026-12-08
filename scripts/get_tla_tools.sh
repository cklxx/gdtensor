#!/usr/bin/env bash
# Reproducibly provision tla2tools.jar for formal/tla/run_tlc.sh.
#
# The TLA+ tools are NOT a pip/uv dependency, so their release version is pinned
# here instead of in pyproject.toml. Upstream tlaplus/tlaplus publishes v1.8.0
# as a rolling release whose jar asset is replaced in place, so we match by
# release tag ($TLA2TOOLS_VERSION) and verify that `tlc2.TLC` launches cleanly,
# rather than rejecting rolling asset sha256 refreshes. Callers that want strict
# digest verification may set TLA2TOOLS_SHA256 in the environment.
#
# Behaviour:
#   * The jar is cached under log/tools/ (git-ignored) and reused across runs.
#   * If TLA2TOOLS_SHA256 is set, cached/downloaded jars must match that digest.
#   * The jar is smoke-tested by launching tlc2.TLC itself (not just a shell
#     presence check).
#   * The resolved jar ABSOLUTE path is printed on stdout for callers:
#       TLA2TOOLS_JAR="$(scripts/get_tla_tools.sh)" bash formal/tla/run_tlc.sh
set -euo pipefail

TLA2TOOLS_VERSION="v1.8.0"
TLA2TOOLS_URL="https://github.com/tlaplus/tlaplus/releases/download/${TLA2TOOLS_VERSION}/tla2tools.jar"

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
CACHE_DIR="$ROOT/log/tools"
JAR="$CACHE_DIR/tla2tools-${TLA2TOOLS_VERSION}.jar"

if ! command -v java >/dev/null 2>&1; then
  echo "ERROR: a JRE/JDK (java) is required to run the TLC jar" >&2
  exit 1
fi

_sha256() {
  if command -v shasum >/dev/null 2>&1; then
    shasum -a 256 "$1" | awk '{print $1}'
  else
    sha256sum "$1" | awk '{print $1}'
  fi
}

verify_optional_sha() {  # $1 = jar path
  local got
  got="$(_sha256 "$1")"
  echo "[get_tla_tools] version=$TLA2TOOLS_VERSION sha256=$got ($1)" >&2
  if [ -n "${TLA2TOOLS_SHA256:-}" ] && [ "$got" != "$TLA2TOOLS_SHA256" ]; then
    echo "ERROR: tla2tools jar sha256 does not match TLA2TOOLS_SHA256" >&2
    echo "  want:  $TLA2TOOLS_VERSION  $TLA2TOOLS_SHA256" >&2
    echo "  got:   $got  ($1)" >&2
    exit 1
  fi
}

smoke_test() {  # $1 = jar path
  # Launch TLC itself to prove the jar's main class loads (not merely a
  # non-empty file). `tlc2.TLC` with no model prints its version banner then
  # exits non-zero, so capture the banner rather than the exit code.
  local banner
  banner="$(java -cp "$1" tlc2.TLC 2>&1 || true)"
  case "$banner" in
    *"TLC2 Version"*) ;;
    *)
      echo "ERROR: tla2tools jar ($TLA2TOOLS_VERSION) failed to launch tlc2.TLC" >&2
      exit 1
      ;;
  esac
}

# Caller may point TLA2TOOLS_JAR at an already-provisioned jar (e.g. on a host
# without GitHub egress). No download is attempted.
if [ -n "${TLA2TOOLS_JAR:-}" ] && [ -f "$TLA2TOOLS_JAR" ]; then
  verify_optional_sha "$TLA2TOOLS_JAR"
  smoke_test "$TLA2TOOLS_JAR"
  echo "$TLA2TOOLS_JAR"
  exit 0
fi

if [ ! -f "$JAR" ]; then
  mkdir -p "$CACHE_DIR"
  tmp="$JAR.part"
  echo "[get_tla_tools] downloading $TLA2TOOLS_VERSION from $TLA2TOOLS_URL" >&2
  curl -fsSL --connect-timeout 15 --max-time 180 --retry 3 --retry-connrefused \
    -H 'Accept: application/octet-stream' -o "$tmp" "$TLA2TOOLS_URL"
  verify_optional_sha "$tmp"
  smoke_test "$tmp"
  mv "$tmp" "$JAR"
else
  verify_optional_sha "$JAR"
  smoke_test "$JAR"
fi

echo "$JAR"
