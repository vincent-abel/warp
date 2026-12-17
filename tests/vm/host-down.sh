#!/bin/sh
# Unloads the host side.
. "$(dirname "$(readlink -f "$0")")/common.sh"
UUID=$(cat "$WORK/uuid" 2>/dev/null)
sudo pkill -TERM -x nv_relay_daemon; sleep 1
[ -n "$UUID" ] && [ -e /sys/bus/mdev/devices/$UUID ] && echo 1 | sudo tee /sys/bus/mdev/devices/$UUID/remove >/dev/null
sudo rmmod nv_paravirt_mdev && echo "host down"
sudo rm -f "$RAM_FILE"
