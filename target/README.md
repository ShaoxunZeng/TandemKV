# SSD target configuration

The `mflashkv_target.ko` module manages the NVMe controller directly and needs exclusive access to an offline device. Before takeover, run `getconf PAGESIZE` on the SSD host and confirm it reports 4096. Verify the PCI bus, device and function (BDF), serial number and all namespaces on the controller. Check for active mounts, swap and other users, and record the native driver binding. Unbinding the native driver removes filesystem access through this controller. For the effects of takeover, writes and driver restoration, see [SSD access while the target module is active](../README.md#ssd-access-while-the-target-module-is-active).

The root README walks through target setup, endpoint exchange, block I/O and shutdown for the [CUDA](../README.md#cuda), [HIP](../README.md#hip), [MUSA](../README.md#musa) and [Ascend](../README.md#ascend) examples.

## Shared controller parameters

| Parameter | Behavior |
|---|---|
| `bdfs`, `serials` | Entries at the same index identify one controller. The module accepts up to eight PCIe NVMe controllers and uses namespace ID (NSID) 1. |
| `vendor_ids` | Optional filter for all selected controllers. Omit it to allow any NVMe vendor, or supply up to 16 comma-separated PCI vendor IDs at module load. For example, `vendor_ids=0x144d,0x1cc4` allows only those two vendors. |
| `queue_depth`, `queue_depths` | The default depth is 256. Use the per-QID list to override individual depths. `queue_count` selects 1–160 NVMe I/O queue pairs per controller (default 160). The controller must support that count and the maximum configured depth. |

Each NVMe QID serves one initiator. The default verbs build supports local CUDA access and RoCE from CUDA, HIP or MUSA. `TRANSPORT=local` omits the verbs dependency. All builds use `target_ctl stop INDEX` after the initiators exit. Endpoint files contain access keys and must stay private.

All transports allocate DRAM data slots in physically contiguous 1 MiB chunks, preferring the SSD's NUMA node. Each chunk has one SSD DMA mapping and holds 256 consecutive 4 KiB slots. Queue memory is sized separately for each QID. Setup returns `ENOMEM` if a contiguous allocation fails and `EOPNOTSUPP` if the SSD mapping requires host synchronization.

| | CUDA, HIP and MUSA / verbs | Ascend / URMA |
|---|---|---|
| Build | `make target TRANSPORT=verbs` | `make target TRANSPORT=urma` |
| `hca` | `mlx5` RoCEv2 NIC on the SSD host | CPU URMA device that exports all target segments on the Ascend host |
| Endpoint selector | `gid_index` and `port` on that NIC | `urma_eid` on that CPU device |
| Queues and data slots | DRAM or GPU HBM. Use DRAM for MUSA. | DRAM at queue depth 256 for the AIV initiator |
| Connect | `target_ctl prepare`, exchange peer files, `target_ctl connect` | `target_ctl prepare-urma`, open the exported endpoint on the same host |

## CUDA / local

A trusted initiator with `CAP_SYS_RAWIO` claims one QID per open file. A different QID of the same controller can serve a RoCE initiator when verbs is enabled. Close all local links before stopping the controller. The doorbell mapping covers whole PCI BAR pages, which may include neighboring QIDs. The target owns the SSD DMA mappings for its DRAM or HBM slots. See the [local SSD example](../README.md#local-ssd) for setup and teardown.

With DRAM staging, the target maps all data slots in order into one virtual address range. CUDA registers that range once per link and maps the queues separately.

## CUDA, HIP and MUSA / verbs

The target uses OFED headers by default. Set `OFED=` to build against in-tree verbs headers. Supply `hca` (or `ssd_hcas`) and `gid_index` at module load for RoCE. Local access also works with both parameters omitted. `port` defaults to 1. On the initiator, CUDA and MUSA callers select the HCA and GID index. HIP callers select the HCA and rocm-xio chooses the GID on port 1.

| Parameter | Behavior |
|---|---|
| `path_mtu`, `traffic_class` | Set an MTU limit of 256, 512, 1024, 2048 or 4096 bytes. The default, 0, uses the local active MTU. CUDA and MUSA use the smaller of the initiator and target limits. HIP uses the initiator port's active MTU and rejects a lower target limit. Traffic class defaults to 0. |
| `rd_atomic` | Number of outstanding RDMA Read or Atomic operations per queue pair, from 1 to 16. Configure the same value on both ends. |
| `hbm` | The default, 0, places queues and data slots in DRAM. With `hbm=1`, import GPU DMA-BUFs on the SSD host for each QID in use. The SSD, NIC and GPU must support PCIe peer DMA on that platform. |

ABI version 6 carries the path MTU in a previously reserved field. Update both ends together and export fresh endpoint files. These files contain RDMA addresses and access keys for the connection. Transfer them over a controlled channel between the two hosts participating in the handshake. [Endpoint format](../include/mflashkv/target_uapi.h)

The verbs target maps each DRAM chunk for the RNIC and registers the chunks together as one data memory region.

For the verbs target, both `target_ctl prepare` and `target_ctl query` create endpoint files with mode 0600. If the QID was successfully prepared but the file write failed, export its current endpoint with `target_ctl query INDEX QID NEW_FILE`.

### Verbs target with HBM

For GPU-backed queues and slots, build with `make target-hbm` and add `hbm=1` when loading the module. Run `target/target_hbm "$TARGET_GPU" 0 1` for QID 1 or omit the QID list to select all initialized queues on controller 0. Wait for `HBM READY` before opening the links. Local HBM access uses CUDA IPC on that GPU. A DMA-BUF supplied without an IPC handle can serve a RoCE QID. If HBM queue creation times out or receives a mismatched admin completion, stop and reinitialize that controller before creating another queue on it.

## Ascend / URMA

Build against the UBCORE and UDMA headers and symbols from the running kernel. Configure `hca=UDMA_DEVICE urma_eid=EID`. Each queue uses the same CPU device and EID. This backend accepts DRAM allocations and rejects `hbm=1` and per-SSD `ssd_hcas`.

Export each QID to a new file with `target/target_ctl prepare-urma INDEX QID endpoint.bin`. The endpoint carries NVMe geometry, SSD DMA addresses and a UDMA segment EID, extent, token ID and token value. If the file write fails after the queue is prepared, stop and reinitialize the target before preparing that QID again. [URMA endpoint format](../include/mflashkv/urma_uapi.h)

The driver registers the DRAM buffers and `pci_iomap` mappings with UBCORE `non_pin=1` and a kernel context. SQ and payload segments allow reads and writes. CQ allows reads. Each doorbell has a logical extent of four bytes and allows reads and writes. **The hardware grant covers an entire page, including adjacent doorbells.** Give these tokens only to the trusted queue owner. STOP revokes segments before freeing queues or unmapping BAR. If revocation fails, the mappings stay live for recovery.
