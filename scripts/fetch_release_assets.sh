#!/usr/bin/env bash
# fetch_release_assets.sh — download the combined manuscript PDF from the
# `manuscript-pdfs-v1` GitHub release into output/pdf/ (gitignored on main),
# checking its SHA-256 against output/pdf/release-manifest.tsv.
#   scripts/fetch_release_assets.sh            all files
#   scripts/fetch_release_assets.sh <pattern>  only paths matching a grep -E pattern, e.g. combined
set -euo pipefail
cd "$(dirname "$0")/.."
base=https://github.com/ActiveInferenceInstitute/Active_Cardference/releases/download/manuscript-pdfs-v1
check() {
  if command -v sha256sum >/dev/null 2>&1; then
    echo "$1  $2" | sha256sum -c --status
  else
    echo "$1  $2" | shasum -a 256 -c --status
  fi
}
tail -n +2 output/pdf/release-manifest.tsv | grep -E -- "${1:-.}" | while IFS=$'\t' read -r asset bytes sha path; do
  if [ -f "$path" ] && check "$sha" "$path"; then continue; fi
  mkdir -p "$(dirname "$path")"
  curl -fsSL --retry 3 -o "$path.part" "$base/$asset"
  check "$sha" "$path.part" || { echo "checksum mismatch: $asset" >&2; rm -f "$path.part"; exit 1; }
  mv "$path.part" "$path"; echo "fetched $path"
done
