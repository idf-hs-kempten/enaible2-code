#!/usr/bin/env bash
# Clone the upstream SAM3 source at the commit enaible2-core is tested with.
#
#   scripts/fetch_sam3.sh [target-dir]
#
# The default target is third_party/sam3 inside this repository, which is where
# enaible2_core.sam3 looks when ENAIBLE2_SAM3_SRC is not set. SAM3 is licensed by Meta
# under the SAM License; read it before use. Model weights are not included and must be
# downloaded separately (https://huggingface.co/facebook/sam3).
set -euo pipefail

REPO_URL="https://github.com/facebookresearch/sam3.git"
COMMIT="bfbed072a07a6a52c8d5fdc75a7a186251a835b1"
TARGET="${1:-$(cd "$(dirname "$0")/.." && pwd)/third_party/sam3}"

if [[ -d "$TARGET/.git" ]]; then
    git -C "$TARGET" fetch --quiet origin
else
    mkdir -p "$(dirname "$TARGET")"
    git clone --quiet "$REPO_URL" "$TARGET"
fi
git -C "$TARGET" checkout --quiet "$COMMIT"
echo "SAM3 $COMMIT in $TARGET"
