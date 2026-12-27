#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Mandatory host-verified v0.8.0 Docker build entrypoint (P1-19).
#
# Offline BuildKit cannot resolve `FROM repo@sha256:<local_image_config_id>` when
# RepoDigests=[] without attempting an external registry lookup. Instead, this
# entrypoint inspects the local Docker daemon's exact 64-hex image config ID for
# the base image against `patches/v080_upstream/MANIFEST.json["base_image_digest"]`
# BEFORE invoking `docker build`, and passes the verified digest into
# `docker/Dockerfile.v080` via `--build-arg HOST_VERIFIED_BASE_IMAGE_ID=...`.
# `docker/Dockerfile.v080` fails closed if `HOST_VERIFIED_BASE_IMAGE_ID` is absent
# or does not match `MANIFEST.json["base_image_digest"]`.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MANIFEST_PATH="${REPO_ROOT}/patches/v080_upstream/MANIFEST.json"
DOCKERFILE_PATH="${REPO_ROOT}/docker/Dockerfile.v080"

if [[ ! -f "${MANIFEST_PATH}" ]]; then
  printf '[ERROR] Missing v0.8.0 manifest: %s\n' "${MANIFEST_PATH}" >&2
  exit 1
fi
if [[ ! -f "${DOCKERFILE_PATH}" ]]; then
  printf '[ERROR] Missing v0.8.0 Dockerfile: %s\n' "${DOCKERFILE_PATH}" >&2
  exit 1
fi

manifest_pair="$(python3 - "${MANIFEST_PATH}" <<'PY'
import json, pathlib, re, sys
data = json.loads(pathlib.Path(sys.argv[1]).read_text(encoding="utf-8"))
tag = str(data.get("base_image") or data.get("base_image_tag") or "").strip()
digest = str(data.get("base_image_digest") or "").strip().lower()
if not tag or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
    raise SystemExit(f"Invalid base_image_tag/base_image_digest in manifest: tag={tag!r} digest={digest!r}")
print(f"{tag}\n{digest}")
PY
)"
MANIFEST_BASE_TAG="$(printf '%s\n' "${manifest_pair}" | sed -n '1p')"
EXPECTED_BASE_DIGEST="$(printf '%s\n' "${manifest_pair}" | sed -n '2p')"

BASE_IMAGE="${BASE_IMAGE:-${MANIFEST_BASE_TAG}}"
TARGET_IMAGE="${TARGET_IMAGE:-deepseek-v41-1214-spark:v0.8.0}"
DRY_RUN="${DRY_RUN:-0}"

# Fail closed on any conflicting passthrough --build-arg / -f / --file flags (P1-19 -> P0)
prev_is_build_arg=0
prev_is_file_arg=0
for cli_arg in "$@"; do
  if (( prev_is_build_arg == 1 )); then
    prev_is_build_arg=0
    case "${cli_arg}" in
      BASE_IMAGE=*|EXPECTED_BASE_IMAGE_DIGEST=*|HOST_VERIFIED_BASE_IMAGE_ID=*|BASE_IMAGE|EXPECTED_BASE_IMAGE_DIGEST|HOST_VERIFIED_BASE_IMAGE_ID)
        printf '[ERROR] Fail-closed (P1-19): passthrough --build-arg %s is forbidden in build_v080.sh\n' "${cli_arg}" >&2
        exit 1
        ;;
    esac
    continue
  fi
  if (( prev_is_file_arg == 1 )); then
    printf '[ERROR] Fail-closed (P1-19): overriding -f/--file (%s) is forbidden in build_v080.sh\n' "${cli_arg}" >&2
    exit 1
  fi
  case "${cli_arg}" in
    --build-arg)
      prev_is_build_arg=1
      ;;
    --build-arg=BASE_IMAGE=*|--build-arg=EXPECTED_BASE_IMAGE_DIGEST=*|--build-arg=HOST_VERIFIED_BASE_IMAGE_ID=*|--build-arg=BASE_IMAGE|--build-arg=EXPECTED_BASE_IMAGE_DIGEST|--build-arg=HOST_VERIFIED_BASE_IMAGE_ID)
      printf '[ERROR] Fail-closed (P1-19): passthrough %s is forbidden in build_v080.sh\n' "${cli_arg}" >&2
      exit 1
      ;;
    -f|--file|-f=*|--file=*)
      printf '[ERROR] Fail-closed (P1-19): overriding Dockerfile (%s) is forbidden in build_v080.sh\n' "${cli_arg}" >&2
      exit 1
      ;;
  esac
done
if (( prev_is_build_arg == 1 )); then
  printf '[ERROR] Fail-closed (P1-19): trailing --build-arg without value\n' >&2
  exit 1
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  printf '[DRY_RUN] Would verify local Docker image ID: docker image inspect %s --format {{.Id}} == %s\n' \
    "${BASE_IMAGE}" "${EXPECTED_BASE_DIGEST}"
  printf '[DRY_RUN] Would build: DOCKER_BUILDKIT=1 docker build --pull=false --build-arg BASE_IMAGE=%s --build-arg EXPECTED_BASE_IMAGE_DIGEST=%s --build-arg HOST_VERIFIED_BASE_IMAGE_ID=%s -f %s -t %s %s\n' \
    "${BASE_IMAGE}" "${EXPECTED_BASE_DIGEST}" "${EXPECTED_BASE_DIGEST}" "${DOCKERFILE_PATH}" "${TARGET_IMAGE}" "${REPO_ROOT}"
  exit 0
fi

if ! command -v docker >/dev/null 2>&1; then
  printf '[ERROR] docker CLI not found on PATH\n' >&2
  exit 1
fi

actual_id=""
if ! actual_id="$(docker image inspect "${BASE_IMAGE}" --format '{{.Id}}' 2>/dev/null)"; then
  printf '[ERROR] Fail-closed (P1-19): base image %s not found in local Docker daemon (expected ID %s)\n' \
    "${BASE_IMAGE}" "${EXPECTED_BASE_DIGEST}" >&2
  exit 1
fi
actual_id="$(printf '%s' "${actual_id}" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"

if [[ "${actual_id}" != "${EXPECTED_BASE_DIGEST}" ]]; then
  printf '[ERROR] Fail-closed (P1-19): base image %s digest mismatch!\n  got:      %s\n  expected: %s\n' \
    "${BASE_IMAGE}" "${actual_id}" "${EXPECTED_BASE_DIGEST}" >&2
  exit 1
fi

printf '[OK] Verified base image %s exact 64-hex ID: %s\n' "${BASE_IMAGE}" "${actual_id}"
DOCKER_BUILDKIT=1 exec docker build \
  "$@" \
  --pull=false \
  --build-arg "BASE_IMAGE=${BASE_IMAGE}" \
  --build-arg "EXPECTED_BASE_IMAGE_DIGEST=${EXPECTED_BASE_DIGEST}" \
  --build-arg "HOST_VERIFIED_BASE_IMAGE_ID=${actual_id}" \
  -f "${DOCKERFILE_PATH}" \
  -t "${TARGET_IMAGE}" \
  "${REPO_ROOT}"
