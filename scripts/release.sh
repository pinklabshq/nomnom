#!/bin/sh
# usage: scripts/release.sh [--dry-run] VERSION
#
# Tags and publishes nomnom VERSION from an up-to-date, clean main. The release
# notes come from the README's Benchmarks section (so published numbers and
# the README cannot drift apart) and the commit subjects since the last tag.
# --dry-run runs every check and prints the notes without tagging or pushing.
set -eu

dry=0
if [ "${1-}" = "--dry-run" ]; then
    dry=1
    shift
fi
[ $# -eq 1 ] || { echo "usage: scripts/release.sh [--dry-run] VERSION   (e.g. 0.2.0)" >&2; exit 2; }
version=$1
tag=v$version

die() { echo "release: $*" >&2; exit 1; }

cd "$(git rev-parse --show-toplevel)"

echo "$version" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+$' || die "VERSION must look like 1.2.3, got '$version'"
[ "$(git rev-parse --abbrev-ref HEAD)" = main ] || die "releases are cut from main"
[ -z "$(git status --porcelain)" ] || die "the working tree has uncommitted changes"
git fetch -q origin main --tags
[ "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" ] || die "main is not identical to origin/main"
! git rev-parse -q --verify "refs/tags/$tag" >/dev/null || die "tag $tag already exists"

header=$(sed -n 's/^#define NOMNOM_VERSION "\(.*\)"$/\1/p' include/nomnom/nomnom.h)
[ "$header" = "$version" ] ||
    die "include/nomnom/nomnom.h says NOMNOM_VERSION \"$header\"; commit the version bump to \"$version\" first"

command -v gh >/dev/null || die "gh (GitHub CLI) is required"

make check

prev=$(git describe --tags --abbrev=0 2>/dev/null || true)
notes=$(mktemp "${TMPDIR:-/tmp}/nomnom-release.XXXXXX")
trap 'rm -f "$notes"' EXIT
{
    awk '/^## Benchmarks$/ { on = 1 } on && /^## / && !/^## Benchmarks$/ { exit } on' README.md
    echo
    if [ -n "$prev" ]; then
        echo "## Changes since $prev"
        echo
        git log --no-merges --format='- %s' "$prev..HEAD"
    else
        echo "## Changes"
        echo
        git log --no-merges --format='- %s'
    fi
} >"$notes"

if [ "$dry" -eq 1 ]; then
    echo "release: dry run, would tag $tag at $(git rev-parse --short HEAD) with these notes:"
    echo
    cat "$notes"
    exit 0
fi

asset=${ASSET:-}
if [ -z "$asset" ]; then
    make dist
    asset="$(pwd)/build/dist/nomnom-darwin-arm64.tar.gz"
fi
[ -f "$asset" ] || die "missing release asset: $asset"
sha=$(shasum -a 256 "$asset" | awk '{print $1}')

git tag -a "$tag" -m "nomnom $version"
git push origin "$tag"
gh release create "$tag" --title "nomnom $version" --notes-file "$notes" "$asset"
printf 'release: uploaded %s\nrelease: sha256 %s\n' "$asset" "$sha"
