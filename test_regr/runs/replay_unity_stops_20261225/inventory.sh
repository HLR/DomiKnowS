set -eu
D="$PWD/deps/usr"
export MONO_CFG_DIR="$PWD/deps/etc" LD_LIBRARY_PATH="$D/lib:${LD_LIBRARY_PATH:-}"
C=$(find "$D/lib/mono/gac/Mono.Cecil" -path '*/0.11*/*.dll'|head -1)
export MONO_PATH="$D/lib/mono/4.5:$(dirname "$C")"
"$D/bin/mono-sgen" "$D/lib/mono/4.5/mcs.exe" -r:"$C" Inventory.cs
"$D/bin/mono-sgen" Inventory.exe ../virtualhome/{legacy/exec_linux_07_01,linux_exec}_Data/Managed/Assembly-CSharp.dll
