#!/usr/bin/env bash
# Run in the staging directory containing deps/, BuildObserver.cs and Observer.cs.
set -e
: "${R:?Set R to the VirtualHome replay root}"
D="$PWD/deps/usr"
C=$(find "$D/lib/mono/gac/Mono.Cecil" -path '*/0.11*/*.dll'|head -1)
export MONO_PATH="$D/lib/mono/4.5:$(dirname "$C")"
M="$R/virtualhome/legacy/exec_linux_07_01_Data/Managed"
mcs(){ "$D/bin/mono-sgen" "$D/lib/mono/4.5/mcs.exe" "$@"; }
export MONO_CFG_DIR="$PWD/deps/etc" LD_LIBRARY_PATH="$D/lib:$LD_LIBRARY_PATH"

echo "1463293984800828294a379f45814b841924af7caabff92f2de9d710fdd9f87c  $M/Assembly-CSharp.dll" | sha256sum -c -
set -e
mkdir -p observation
mcs -r:$C -r:System.Core BuildObserver.cs
mcs -r:System.Core ActionDriver.cs TestDriver14.cs -out:Test14.exe
"$D/bin/mono-sgen" Test14.exe
refs=(-nostdlib -noconfig -r:$M/mscorlib.dll -r:$M/System.dll -r:$M/System.Core.dll -r:$M/UnityEngine.dll -r:$M/UnityEngine.CoreModule.dll -r:$M/UnityEngine.PhysicsModule.dll -r:$M/UnityEngine.AnimationModule.dll -r:$M/Assembly-CSharp-firstpass.dll)
mcs -target:library "${refs[@]}" -r:$M/UnityEngine.AIModule.dll -out:observation/Actions.dll ScriptController.cs Approach.cs ActionDriver.cs UnityRig.cs NativeReach.cs NativeBindings.cs NativeSignals.cs
mcs "${refs[@]}" -r:observation/Actions.dll -out:observation/SignalControl.exe SignalControl.cs
MONO_PATH="$MONO_PATH:$M" "$D/bin/mono-sgen" observation/SignalControl.exe
mcs -target:library -nostdlib -noconfig -r:$M/mscorlib.dll -r:$M/System.dll -r:$M/System.Core.dll -r:$M/UnityEngine.dll -r:$M/UnityEngine.CoreModule.dll -r:$M/UnityEngine.PhysicsModule.dll -r:$M/UnityEngine.AnimationModule.dll -r:$M/Assembly-CSharp.dll -r:$M/UnityEngine.AIModule.dll -out:observation/Observer.dll Observer.cs CalibratedAssets.cs Recovery.cs LiveCheckpoint.cs ShelfView.cs Selection.cs LiveActions.cs ReceiverTools.cs ActionDriver.cs SweepProbe.cs MaterialControls.cs
out=$(mktemp -d)
"$D/bin/mono-sgen" BuildObserver.exe "$M/Assembly-CSharp.dll" observation/Observer.dll "$out/Assembly-CSharp.dll"
cp "$out/Assembly-CSharp.dll" observation/Assembly-CSharp.dll
sha256sum "$M/Assembly-CSharp.dll" observation/*.dll
