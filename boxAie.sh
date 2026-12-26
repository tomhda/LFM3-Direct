set -eu
root="$HOME/d1fast-aie-578bf8ecdf2b1be0/rootfs"
if [ "$(id -u)" != 0 ]; then
  exec unshare -Urmpf bash "$0" "$@"
fi
mount -t proc proc "$root/proc"
for f in null zero random urandom; do
  touch "$root/dev/$f"
  mount --bind /dev/$f "$root/dev/$f"
done
exec /usr/sbin/chroot "$root" /usr/bin/env -i HOME=/home/aie USER=aie LC_ALL=C.UTF-8 MLIR_AIE_DIR=/opt/mlir-aie MLIR_AIE_INSTALL_DIR=/opt/mlir-aie/install PEANO_INSTALL_DIR=/opt/peano/llvm-aie VIRTUAL_ENV=/opt/mlir-aie/ironenv PATH=/opt/mlir-aie/install/bin:/opt/mlir-aie/ironenv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin PYTHONPATH=/opt/mlir-aie/install/python LD_LIBRARY_PATH=/opt/mlir-aie/install/lib /bin/bash -ec 'cd /workspace; exec "$@"' bash "$@"
# end
