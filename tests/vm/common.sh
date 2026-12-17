# Sourced by the scripts: repository paths and settings.
D=$(dirname "$(readlink -f "$0")")
REPO=$(readlink -f "$D/../..")
if [ -f "$D/warp-test.local.conf" ]; then
	. "$D/warp-test.local.conf"
else
	echo "warp-test: using the mockup $D/warp-test.conf; copy it to warp-test.local.conf and set your values" >&2
	. "$D/warp-test.conf"
fi
mkdir -p "$WORK"
