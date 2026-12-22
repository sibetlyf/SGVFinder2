#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for tool in bowtie2 samtools; do
    command -v "$tool" >/dev/null || { printf 'Missing Linux dependency: %s\n' "$tool" >&2; exit 1; }
done
if [[ -z "${SGV_PYTHON:-}" ]]; then
    SGV_PYTHON="$root/.venv/bin/python"
    version="$(git -C "$root" rev-parse HEAD 2>/dev/null || echo source)"
    stamp="$root/.venv/.sgv-installed"
    if [[ ! -x "$SGV_PYTHON" || ! -f "$stamp" || "$(cat "$stamp")" != "$version" ]]; then
        command -v uv >/dev/null || { echo 'Install uv or set SGV_PYTHON to an existing Python environment.' >&2; exit 1; }
        if [[ ! -x "$SGV_PYTHON" ]]; then
            uv venv --python 3.10 "$root/.venv"
        fi
        uv pip install --python "$SGV_PYTHON" --reinstall-package SGVFinder2 "$root" \
            numpy==1.26.0 pandas==2.1.0 Cython==3.0.2 ujson==5.8.0 pysam==0.21.0 \
            scipy==1.11.2 bokeh==3.2.2 biopython==1.81
        printf '%s\n' "$version" > "$stamp.tmp"
        mv "$stamp.tmp" "$stamp"
    fi
fi
exec "$SGV_PYTHON" -m SGVFinder2.autorun "$@"
