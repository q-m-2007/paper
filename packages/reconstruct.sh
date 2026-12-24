#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

cat parts/main_mevis_valid_p2_ab_gated.zip.part.* \
  > main_mevis_valid_p2_ab_gated.zip
cat parts/main_mevis_valid_p2_ab_gated_norescue.zip.part.* \
  > main_mevis_valid_p2_ab_gated_norescue.zip

cat <<'EOF' | shasum -a 256 -c -
2a81b2a28285807f8c4d365431148af922aa9ad0ea3b38b902326248e213290a  main_mevis_valid_p2_ab_gated.zip
3966321337a2d7dceff4a0eac0a0b157d7c18121dde759829a9247a4b8e98e8c  main_mevis_valid_p2_ab_gated_norescue.zip
EOF

echo "PACKAGES_RECONSTRUCTED_AND_VERIFIED"
