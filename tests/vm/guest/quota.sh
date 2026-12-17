# VRAM quota test (QUOTA_TEST=1): the daemon runs with --vram-quota Q MiB,
# passed here as warp_quota=Q. Checks that the VM stops at the quota, that
# exiting processes give their memory back, and that the quota is shared by
# all the processes of the VM.
for a in $(cat /proc/cmdline); do case "$a" in warp_quota=*) Q=${a#*=} ;; esac; done
echo "=== QUOTA: $Q MiB ==="
cp /bin/vramfill /mnt/tmp/vramfill
fill() { chroot /mnt /tmp/vramfill "$@" 2>&1 | sed -n 's/^vramfill: \(holding \)\{0,1\}\([0-9]*\) MiB$/\2/p'; }
ok=0
T1=$(fill); echo "fill 1: $T1 MiB"
[ -n "$T1" ] && [ "$T1" -le "$Q" ] && [ "$T1" -ge $((Q - 1024)) ] && ok=$((ok + 1)) || echo "FAIL: fill 1 not within 1 GiB below the quota"
T2=$(fill); echo "fill 2: $T2 MiB"
[ -n "$T2" ] && [ $((T2 - T1)) -le 128 ] && [ $((T1 - T2)) -le 128 ] && ok=$((ok + 1)) || echo "FAIL: memory not given back after exit"
chroot /mnt /tmp/vramfill 2048 20 > /mnt/tmp/hold.log 2>&1 &
for i in $(seq 1 30); do grep -q holding /mnt/tmp/hold.log && break; sleep 0.5; done
cat /mnt/tmp/hold.log
T3=$(fill); echo "fill 3, with 2048 MiB held by another process: $T3 MiB"
[ -n "$T3" ] && [ "$T3" -le $((T1 - 2048 + 128)) ] && [ "$T3" -ge $((T1 - 2048 - 512)) ] && ok=$((ok + 1)) || echo "FAIL: quota not shared between processes"
wait
echo "quota: $ok/3 checks passed"
