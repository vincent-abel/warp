# M3: the Basalt inference server, from the host disk (read-only over virtiofs),
# with the model directory mounted at /srv/infer/model/. Settings come from the
# kernel command line, set by run-vm.sh from the config file.
for a in $(cat /proc/cmdline); do
	case "$a" in
	warp_engine=*)   ENGINE=${a#*=} ;;
	warp_modeldir=*) MODELDIR=${a#*=} ;;
	warp_model=*)    MODEL=${a#*=} ;;
	warp_alias=*)    ALIAS=${a#*=} ;;
	esac
done
echo "=== M3: Basalt, $MODEL ==="
ifconfig lo 127.0.0.1 up
mount -t tmpfs tmpfs /mnt/srv
mkdir -p /mnt/srv/infer/model /mnt/tmp/basalt /mnt/tmp/home
mount --bind "/mnt$MODELDIR" /mnt/srv/infer/model
ls -la /mnt/srv/infer/model
cat > /mnt/tmp/basalt/basalt_config.json <<J
{
  "version": 2,
  "models": [{ "model": "/srv/infer/model/$MODEL", "alias": "$ALIAS", "gpu": 0, "kv": "nvfp4", "max-context": 32768 }],
  "server": { "host": "127.0.0.1", "port": 8080 }
}
J
chroot /mnt /bin/sh -c "cd '$ENGINE' && HOME=/tmp/home PYTHONDONTWRITEBYTECODE=1 exec .venv/bin/python -m serve.server --engine-bin '$ENGINE/bin/basalt' --config /tmp/basalt/basalt_config.json --host 127.0.0.1 --max-running 3 --totals-file /tmp/basalt/totals.json" > /mnt/tmp/basalt/serve.log 2>&1 &
SRV=$!
t=0; shown=0
while [ $t -lt 900 ]; do
	sleep 5; t=$((t+5))
	n=$(wc -l < /mnt/tmp/basalt/serve.log); [ $n -gt $shown ] && sed -n "$((shown+1)),${n}p" /mnt/tmp/basalt/serve.log | cut -c1-200; shown=$n
	kill -0 $SRV 2>/dev/null || { echo "server exited"; break; }
	chroot /mnt /usr/bin/curl -s -m 3 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"loaded": *true' && { echo "loaded after ${t}s"; break; }
done
cp /par.sh /bench.sh /mnt/tmp/
chroot /mnt /tmp/par.sh http://127.0.0.1:8080 "$ALIAS"
grep 'done  pp' /mnt/tmp/basalt/serve.log | cut -c1-200
kill $SRV 2>/dev/null; sleep 3
