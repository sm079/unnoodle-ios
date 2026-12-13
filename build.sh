#!/usr/bin/env bash
# Builds an unsigned release .ipa with xtool and drops it in an output folder (for
# example one that syncs to the phone).
#
#   bash build.sh [what-changed]      (run inside WSL from the repo root)
#   bash build.sh release             a build for users: no developer tools
#
# Where the .ipa goes: UNNOODLE_SHARE_DIR, which can be set in an untracked
# build.local.env next to this script; without it, dist/ in the repo.
# The build runs in a copy on the Linux filesystem: compiling ccv's C sources
# over /mnt is several times slower.
set -euo pipefail

APP=unnoodle
WHAT="${1:-build}"
REPO="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
[ -f "$REPO/build.local.env" ] && . "$REPO/build.local.env"
WORK="${UNNOODLE_BUILD_DIR:-$HOME/build/$APP}"
SHARE="${UNNOODLE_SHARE_DIR:-$REPO/dist}"
mkdir -p "$SHARE"

mkdir -p "$WORK"
rsync -a --delete \
  --exclude .git --exclude .build --exclude xtool --exclude '*.ipa' \
  "$REPO/" "$WORK/src/"
# Keep the SwiftPM build cache between runs.
mkdir -p "$WORK/.build"
ln -sfn "$WORK/.build" "$WORK/src/.build"

cd "$WORK/src"

# "release" builds leave the developer tools out (see Sources/Unnoodle/BuildFlavor.swift).
if [ "$WHAT" = "release" ]; then
  sed -i 's/static let devTools = true/static let devTools = false/' Sources/Unnoodle/BuildFlavor.swift
  grep -q "devTools = false" Sources/Unnoodle/BuildFlavor.swift || { echo "could not switch off dev tools" >&2; exit 1; }
fi

# Apply local patches to fetched dependencies: patches/<package>/*.patch
# Reapplied from a clean checkout only when not already in place.
# Only source files can be patched: SwiftPM reads a remote dependency's
# Package.swift from its git store, not from the checkout.
swift package resolve
for dir in patches/*/; do
  [ -d "$dir" ] || continue
  pkg="$(basename "$dir")"
  checkout=".build/checkouts/$pkg"
  patches=("$dir"*.patch)
  if git -C "$checkout" apply --reverse --check "${patches[@]/#/$PWD/}" 2>/dev/null; then
    echo "patches/$pkg: already applied"
  else
    # SwiftPM leaves checkouts read-only.
    chmod -R u+w "$checkout"
    git -C "$checkout" checkout -q -- .
    git -C "$checkout" apply "${patches[@]/#/$PWD/}"
    echo "patches/$pkg: applied ${#patches[@]}"
  fi
done

xtool dev build --configuration release --ipa

IPA="$(find "$WORK/src/xtool" -maxdepth 1 -name '*.ipa' -print -quit)"
[ -n "$IPA" ] || { echo "no .ipa produced" >&2; exit 1; }

SHA="$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo nocommit)"
if [ -n "$(git -C "$REPO" status --porcelain 2>/dev/null)" ]; then SHA="$SHA-dirty"; fi
STAMP="$(date -u +%m%d-%H%M)"
OUT="$SHARE/$APP-$STAMP-$SHA-$WHAT.ipa"
cp "$IPA" "$OUT"
echo "ipa: $OUT ($(du -h "$OUT" | cut -f1))"
