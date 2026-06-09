#!/usr/bin/env bash
# Set up the wikicompress workspace: baseline code + corpora.
# Run on an x86-64 Ubuntu box (fx3-cmix needs clang-17, upx-ucl, x86 intrinsics).
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p vendor data

# Baselines
[ -d vendor/fx3-cmix ] || git clone https://github.com/kaitz/fx3-cmix vendor/fx3-cmix
[ -d vendor/fx2-cmix ] || git clone https://github.com/kaitz/fx2-cmix vendor/fx2-cmix
[ -d vendor/cmix ]     || git clone https://github.com/byronknoll/cmix vendor/cmix

# Corpora (enwik9 zip is ~300MB; enwik8 ~36MB)
[ -f data/enwik8 ] || { curl -L -o data/enwik8.zip https://mattmahoney.net/dc/enwik8.zip && unzip -d data data/enwik8.zip && rm data/enwik8.zip; }
[ -f data/enwik9 ] || { curl -L -o data/enwik9.zip https://mattmahoney.net/dc/enwik9.zip && unzip -d data data/enwik9.zip && rm data/enwik9.zip; }

# Proxy corpus for fast iteration
[ -f data/enwik7 ] || head -c 10000000 data/enwik9 > data/enwik7

echo "Checksums (enwik8 md5 should be a1fa5ffddb56f4953e226637dabbb36a):"
md5sum data/enwik7 data/enwik8 data/enwik9 2>/dev/null || md5 data/enwik7 data/enwik8 data/enwik9
