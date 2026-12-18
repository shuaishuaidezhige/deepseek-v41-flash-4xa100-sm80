#!/usr/bin/env bash
# Relocate extracted Python 3.14 interpreter & RPATH using patchelf.
set -euo pipefail

DS="${OCI_WORK_DIR:-/opt/ds1214-sm80}"
ROOT="${DS}/rootfs"
mkdir -p "${DS}/bin" "${DS}/tmp" "${DS}/cache/hf"

if command -v patchelf >/dev/null 2>&1; then
  PATCHELF="$(command -v patchelf)"
else
  if [ ! -x "${DS}/tools/bin/patchelf" ]; then
    pip3 install --target "${DS}/tools" patchelf --quiet
  fi
  PATCHELF="${DS}/tools/bin/patchelf"
fi

cp "${ROOT}/usr/bin/python3.14" "${DS}/bin/python3.14"
"${PATCHELF}" \
  --set-interpreter "${ROOT}/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2" \
  --force-rpath \
  --set-rpath "${ROOT}/usr/lib/x86_64-linux-gnu:${ROOT}/usr/local/cuda/lib64" \
  "${DS}/bin/python3.14"

ln -sfn python3.14 "${DS}/bin/python"
ln -sfn python3.14 "${DS}/bin/python3"
ln -sfn ../rootfs/usr/local/bin/ninja "${DS}/bin/ninja"
ln -sfn ../x86_64-linux-gnu "${ROOT}/usr/include/python3.14/x86_64-linux-gnu"

cat > "${DS}/env.sh" <<EOF
export DS="${DS}"
export ROOTFS="\${DS}/rootfs"
export PYTHONHOME="\${ROOTFS}/usr"
export SITE="\${ROOTFS}/usr/local/lib/python3.14/dist-packages"
export CUDA_HOME="\${ROOTFS}/usr/local/cuda-13.2"
export PYTHONPATH="\${SITE}/nvidia_cutlass_dsl/dsl_packages:\${ROOTFS}/opt/lmcache-patched:\${SITE}"
export PYTHONNOUSERSITE=1
export PATH="\${DS}/bin:\${CUDA_HOME}/bin:/usr/local/nvidia/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
export LD_LIBRARY_PATH="\${CUDA_HOME}/lib64:/usr/local/nvidia/lib64:/usr/local/nvidia/lib"
export XDG_CACHE_HOME="\${DS}/cache"
export TMPDIR="\${DS}/tmp"
export HF_HOME="\${DS}/cache/hf"
export CPLUS_INCLUDE_PATH="\${ROOTFS}/usr/include/python3.14"
export C_INCLUDE_PATH="\${ROOTFS}/usr/include/python3.14"
unset VIRTUAL_ENV CONDA_PREFIX
EOF

cat > "${DS}/bin/vllm" <<EOF
#!/usr/bin/env bash
source "${DS}/env.sh"
exec "${DS}/bin/python" -m vllm.entrypoints.cli.main "\$@"
EOF
chmod 755 "${DS}/bin/vllm"

echo "[oci-standalone] Runtime installed at ${DS}"
