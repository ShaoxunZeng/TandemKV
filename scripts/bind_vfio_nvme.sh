#!/usr/bin/env bash
# Safe helper to bind/restore dedicated NVMe SSD PCIe BDFs between kernel nvme and Linux vfio-pci
# for zero-SPDK, zero-custom-kernel-module TandemKV user-space NVMe execution.
#
# Refuses to unbind any NVMe controller that currently hosts a mounted filesystem or OS root partition.
#
# Usage:
#   sudo ./scripts/bind_vfio_nvme.sh status
#   sudo ./scripts/bind_vfio_nvme.sh bind    0000:a8:00.0 0000:a9:00.0
#   sudo ./scripts/bind_vfio_nvme.sh restore 0000:a8:00.0 0000:a9:00.0

set -euo pipefail

cmd="${1:-status}"
shift || true

check_root() {
    if [[ "$(id -u)" -ne 0 ]]; then
        echo "ERROR: must run as root (sudo)" >&2
        exit 1
    fi
}

check_not_mounted() {
    local bdf="$1"
    local sysdev="/sys/bus/pci/devices/${bdf}"
    if [[ ! -d "$sysdev" ]]; then
        echo "ERROR: PCI device $bdf not found under /sys/bus/pci/devices" >&2
        exit 1
    fi
    local cls
    cls="$(cat "$sysdev/class")"
    if [[ "$cls" != "0x010802" ]]; then
        echo "ERROR: $bdf has PCI class $cls (expected 0x010802 NVMe controller)" >&2
        exit 1
    fi
    if [[ -d "$sysdev/nvme" ]]; then
        for ctrl in "$sysdev"/nvme/nvme*; do
            [[ -d "$ctrl" ]] || continue
            local cname
            cname="$(basename "$ctrl")"
            if lsblk -rn -o MOUNTPOINT "/dev/${cname}"* 2>/dev/null | grep -q '[^[:space:]]'; then
                echo "REFUSED: $bdf (/dev/${cname}*) has active mounted filesystems! Never unbind OS/data drives." >&2
                exit 1
            fi
        done
    fi
}

case "$cmd" in
    status)
        for d in /sys/bus/pci/devices/*; do
            [[ -f "$d/class" ]] || continue
            if [[ "$(cat "$d/class")" == "0x010802" ]]; then
                bdf="$(basename "$d")"
                drv="none"
                [[ -L "$d/driver" ]] && drv="$(basename "$(readlink -f "$d/driver")")"
                grp="none"
                [[ -L "$d/iommu_group" ]] && grp="$(basename "$(readlink -f "$d/iommu_group")")"
                numa="$(cat "$d/numa_node" 2>/dev/null || echo -1)"
                echo "$bdf  driver=$drv  iommu_group=$grp  numa=$numa"
            fi
        done
        ;;
    bind)
        check_root
        [[ $# -ge 1 ]] || { echo "Usage: $0 bind <0000:bb:dd.f> [...]"; exit 2; }
        modprobe vfio-pci
        for bdf in "$@"; do
            check_not_mounted "$bdf"
            sysdev="/sys/bus/pci/devices/${bdf}"
            if [[ -L "$sysdev/driver" ]]; then
                cur_drv="$(basename "$(readlink -f "$sysdev/driver")")"
                if [[ "$cur_drv" == "vfio-pci" ]]; then
                    echo "[vfio] $bdf already bound to vfio-pci"
                    continue
                fi
                echo "[vfio] Unbinding $bdf from $cur_drv"
                echo "$bdf" > "$sysdev/driver/unbind"
            fi
            echo "vfio-pci" > "$sysdev/driver_override"
            echo "$bdf" > /sys/bus/pci/drivers/vfio-pci/bind
            grp="$(basename "$(readlink -f "$sysdev/iommu_group")")"
            echo "[vfio] Bound $bdf -> vfio-pci (/dev/vfio/$grp)"
        done
        ;;
    restore)
        check_root
        [[ $# -ge 1 ]] || { echo "Usage: $0 restore <0000:bb:dd.f> [...]"; exit 2; }
        for bdf in "$@"; do
            sysdev="/sys/bus/pci/devices/${bdf}"
            [[ -d "$sysdev" ]] || { echo "ERROR: $bdf not found"; exit 1; }
            if [[ -L "$sysdev/driver" ]]; then
                echo "$bdf" > "$sysdev/driver/unbind"
            fi
            echo "" > "$sysdev/driver_override"
            echo "$bdf" > /sys/bus/pci/drivers/nvme/bind
            echo "[vfio] Restored $bdf -> kernel nvme driver"
        done
        ;;
    *)
        echo "Usage: $0 {status|bind|restore} [PCI_BDF ...]" >&2
        exit 2
        ;;
esac
