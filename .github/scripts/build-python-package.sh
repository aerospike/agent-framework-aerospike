#!/usr/bin/env bash
set -euo pipefail

if [[ ! "${PACKAGE_VERSION:-}" =~ ^[A-Za-z0-9.!+_-]+$ ]]; then
  echo "Expected a nonempty package version using only version characters" >&2
  exit 1
fi

# JFrog reads the version from the wheel metadata, so stamp it before building.
sed -i -E "s/^version = \"[^\"]*\"$/version = \"$PACKAGE_VERSION\"/" pyproject.toml
grep -Fqx "version = \"$PACKAGE_VERSION\"" pyproject.toml
python -m build --outdir output
