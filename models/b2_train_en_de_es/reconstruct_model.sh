#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
cat "$DIR"/model.pt.part.* > "$DIR"/model.pt
( cd "$DIR" && sha256sum -c model.pt.sha256 )
echo "Reconstructed: $DIR/model.pt"
