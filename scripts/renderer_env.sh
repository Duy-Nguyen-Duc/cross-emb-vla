# Sourced by the scripts that render ManiSkill: selects the Vulkan renderer for this shell and its children.
# Reference protocol (all reported numbers): Mesa lavapipe on the CPU, selected by one of
#   VK_FALLBACK_ROOT=<dir>/root        no-root tree of scripts/vulkan_lavapipe_noroot.sh
#   VK_ICD_FILENAMES=<lvp_icd*.json>   system lavapipe (apt install libvulkan1 mesa-vulkan-drivers)
# HOST_RENDERER=1 renders on whatever Vulkan device the host has. That is a separate protocol: the pixels differ,
# and results are marked renderer protocol "host".
if [ "${HOST_RENDERER:-0}" = 1 ]; then
  echo "renderer: HOST_RENDERER=1, host Vulkan device (not the reference protocol)" >&2
else
  if [ -n "${VK_FALLBACK_ROOT:-}" ]; then
    export VK_ICD_FILENAMES=$VK_FALLBACK_ROOT/lvp_icd.json \
           LD_LIBRARY_PATH=$VK_FALLBACK_ROOT/usr/lib/x86_64-linux-gnu:$VK_FALLBACK_ROOT/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}
  elif [ -z "${VK_ICD_FILENAMES:-}" ]; then
    echo "renderer: set VK_FALLBACK_ROOT or VK_ICD_FILENAMES to the lavapipe renderer (README, Troubleshooting)," >&2
    echo "          or HOST_RENDERER=1 to render on the host Vulkan device (separate protocol)" >&2
    return 1
  fi
  if [ ! -f "$VK_ICD_FILENAMES" ] || ! grep -q '"library_path".*lvp' "$VK_ICD_FILENAMES"; then
    echo "renderer: $VK_ICD_FILENAMES is not a lavapipe ICD file (one file whose library_path is libvulkan_lvp)" >&2
    return 1
  fi
  export MS_RENDER_BACKEND=pci:0
fi
