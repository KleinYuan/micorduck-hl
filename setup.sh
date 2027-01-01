#!/bin/sh
# Fetch only the two pinned simulator dependencies. Never replace an existing checkout.
set -eu
cd "$(dirname "$0")"
mkdir -p vendor
checkout() {
    dest="vendor/$1"
    if [ ! -e "$dest" ]; then
        git init -q "$dest"
        git -C "$dest" remote add origin "$2"
    fi
    test "$(git -C "$dest" remote get-url origin)" = "$2"
    if ! git -C "$dest" rev-parse --verify HEAD >/dev/null 2>&1; then
        git -C "$dest" fetch --depth=1 origin "$3"
        git -C "$dest" checkout --detach "$3"
    fi
    test "$(git -C "$dest" rev-parse HEAD)" = "$3"
    git -C "$dest" diff --quiet HEAD --
}
checkout bam https://github.com/Rhoban/bam.git 7aa9bb8c2d6d926fb60972e3de121893a3d7d6ec
checkout microduck_rl https://github.com/pollen-robotics/microduck_rl.git 5cb94acc14fdaeca0e0e2b20e076b18761db0aaf
