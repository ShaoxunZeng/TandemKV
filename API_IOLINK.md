# IoLink and IoBatch API

Use `mflashkv` for shared descriptors and `mflashkv::cuda`, `mflashkv::hip`, `mflashkv::musa` or `mflashkv::ascend` for the host API. Each request transfers one 4 KiB block. Host calls that return `int` report zero on success or a negative errno on failure.

| | CUDA | HIP | MUSA | Ascend |
|---|---|---|---|---|
| Public header | [cuda.hpp](include/mflashkv/cuda.hpp) | [hip.hpp](include/mflashkv/hip.hpp) | [musa.hpp](include/mflashkv/musa.hpp) | [ascend.hpp](include/mflashkv/ascend.hpp) |
| Link and stream | `mflashkv::cuda::IoLink` and `cudaStream_t` | `mflashkv::hip::IoLink` and `hipStream_t` | `mflashkv::musa::IoLink` and `musaStream_t` | `mflashkv::ascend::IoLink` and `aclrtStream` |
| Read and write examples | [Read](examples/cuda/read.cc), [write](examples/cuda/write.cc), [setup](examples/cuda/common.hpp) | [Read](examples/hip/read.cc), [write](examples/hip/write.cc), [setup](examples/hip/common.hpp) | [Read](examples/musa/read.cc), [write](examples/musa/write.cc), [setup](examples/musa/common.hpp) | [Read](examples/ascend/read.cc), [write](examples/ascend/write.cc), [setup](examples/ascend/block_io.hpp) |

## Requests, counts and graph replay

The [shared types](include/mflashkv/batch.hpp) require no accelerator SDK. Each `mflashkv::IoBatch` holds the device handle from one open link, a `RequestView` and a parallel `IoStatus` array. Use the same backend for the link and the launch.

```cpp
mflashkv::IoBatch batch{link.device, {d_items, d_count, capacity}, d_results};
```

- `d_items` holds `capacity` entries of type `mflashkv::IoRequest`. Each gives a zero-based block number relative to the link's `first_block`, the absolute address of a 4 KiB device page, and a registration key (`lkey`). For RoCE, use the key from the registration covering the page. Use zero for local NVMe and Ascend. One batch can span multiple registered allocations. A read fills the page and a write consumes it.
- `d_count` points to one device-side `uint32_t` per link. Allocate `capacity` results starting at `d_results`. Align the array to `alignof(mflashkv::IoStatus)` and reserve `capacity * sizeof(mflashkv::IoStatus)` bytes. The size and alignment are both 64 bytes, which keeps adjacent results on separate AIV cache lines. Rebuild callers migrating from the old 8-byte layout.
- Copy the descriptors to a contiguous device array. A link can appear once per execution. The caller supplies distinct destination blocks for writes and orders reads with overlapping destination buffers.
- Enqueue submit, any independent work, then finish on the same native stream. Submit samples each device count and issues up to `depth - 1` requests per link. Finish completes the first wave and issues the rest. A zero device count leaves its link idle. A descriptor count of zero enqueues no kernel.
- A CUDA Graph or ACL graph can replay the same pair with different requests and counts. Update the device inputs before replay. Keep descriptors, counts and write-source pages stable through finish. Retain the referenced memory and registrations, and give the execution exclusive use of each link. Check enqueue errors, synchronize the stream or wait on its dependency, then inspect the results. Consume or copy any results you need before the next replay reuses the array.

## Per-request results

| `IoStatus.code` | Meaning |
|---|---|
| `Pending` | The request has been submitted and awaits completion. |
| `Success` | The request succeeded. Read data can be consumed once the corresponding stream dependency completes. |
| `NvmeError` | The SSD returned an error. See `nvme_sct` and `nvme_sc` for the NVMe status. |
| `TransportError` | A transport failure, invalid CQE or timeout occurred, or the link was already faulted. |
| `NotCompleted` | The request was never submitted or did not complete. Examples include a wave rejected for an invalid block or insufficient queue capacity, and a later wave skipped after an earlier error. |

`results[i]` describes `items[i]` on the same link. With a valid count, entries left unsubmitted after an earlier wave fails retain `NotCompleted`. If count exceeds capacity, submit rejects the link's batch and writes results only within capacity. A link failure preserves results from earlier completed waves and from other links. Consume read data only for requests marked `Success`.

## CUDA

Recompile CUDA callers when upgrading to local SSD support. The host and device link descriptors have grown.

### RoCE connection and memory

1. Call `cuda::create_context` with the initiator GPU, local HCA and RoCEv2 GID index. The context owns the protection domain. Serialize its host operations.
2. Import the target QID with `cuda::prepare_link`, exchange the local peer with the SSD host, then call `cuda::activate_link` after the target acknowledges connection. Each link owns one local RC queue pair and one remote NVMe queue pair. The exported depth can be smaller than the build-time maximum.
3. Call `cuda::register_buffer` for each caller-owned GPU allocation or range. Set each request's address and `lkey` from the registration that covers its full page. The context tracks the MR for cleanup. Only payload pages require NIC registration. Batch descriptors, counts and results may use any GPU-accessible memory.

### Local SSD

Open a QID with `cuda::open_local_link(options, &link)`, where `LocalLinkOptions` supplies the GPU, target index, QID and block range. Check `link.transport == cuda::LinkTransport::Local` on the host. Both transports expose the target queue in `link.remote.nvme` and the SSD-visible slot addresses in `link.remote.memory.data_dma`. The SQ, CQ, data and doorbell regions in `link.remote.memory` hold CUDA addresses on local links and RNIC addresses and keys on RoCE links. Slot `i` starts at `data.addr + i * 4096` in either transport.

Submit `link.device` in the same `IoBatch` as usual, with a device address and zero key for each local request. A full CUDA build accepts local and RoCE links in the same batch array. Local links keep `link.context == nullptr`; the library manages their target mappings and CUDA registration during open and close. Retire graph references and close the link with `cuda::close_link(&link)`.

Before claiming the QID, the library checks the queue depth and block range. For HBM it also checks the owning GPU. Hopper and newer GPUs must support native ordering of incoming DMA writes. A claimed QID can be used again after target reinitialization. If local open or close returns `cuda::kProcessExitRequired` (`-EOWNERDEAD`), exit the process to release its CUDA mappings and target file before stopping the target.

### Execution and completion

```cpp
int read_cuda(const mflashkv::IoBatch* batches, uint32_t n, cudaStream_t stream) {
    int rc = mflashkv::cuda::submit_batches(batches, n, stream, mflashkv::Operation::Read);
    if (rc) return rc;
    return mflashkv::cuda::finish_batches(batches, n, stream);
}
```

Pair the two kernels in stream order, or use an event or graph edge across CUDA streams. One warp owns each link's queues. CUDA Local uses 16 warps to copy read data to the addresses in the requests. The optional final argument of `cuda::finish_batches` selects the read policy.

| Read policy | CUDA Local | CUDA RoCE |
|---|---|---|
| `Fused` (default) | Takes a CQ snapshot, copies the wave's staging slots, then checks the snapshot. Each retry copies only slots whose CIDs are still outstanding. | Posts CQ and payload reads in one NIC submission. Polling can reread pending pages and any pages between them. |
| `Pipelined` | Copies individual slots as their successful CQEs arrive. | Fetches pages for successful NVMe commands in windows after reading the CQ. |

On Ampere and Ada with local HBM staging, both policies wait for all CQEs in the wave. If any request succeeded, the SSD fetches one more command from GPU memory to order its earlier DMA writes. This command reads one LBA from a successful request into the spare staging slot. After it completes successfully, the GPU copies the entire wave, so even a failed request's destination may be overwritten. A failed synchronization read faults the link and leaves the affected requests with `TransportError`.

The policy is selected at enqueue or capture time and applies to all waves on all links in that call. Writes read only the NVMe CQ during completion. Each wave's timeout starts when its NVMe commands are published. For the first wave, this includes the interval between submit and finish.

With `Fused`, a destination can be modified before its final NVMe CQE arrives or even if the request fails. Consume a page after the finish dependency completes and its result reports `Success`.

### Cleanup and diagnostics

On CUDA, a NIC error, invalid CQE or timeout during completion sets `link.device->state.fault` and stops further I/O on that link. After synchronization, the device descriptor also contains cumulative link statistics. Check `fault` when assessing the whole link's health. A CQ head acknowledgement can fail after individual request results have already been recorded.

A host launch returning 0 means the kernel was enqueued. Check CUDA synchronization for execution errors. If graph capture fails, end capture and discard the graph. If an ordinary enqueue fails partway through execution, an asynchronous CUDA error occurs or the link faults, stop using the link. Stop submissions and retire graph references before cleanup. Keep all referenced memory alive until cleanup succeeds.

- **Local:** call `close_link(&link)` for each local link. The library synchronizes the GPU, releases the link's target mappings and closes its target file. Local links have `context == nullptr` and are not released by `close_context`.
- **RoCE:** call `close_context(&context)`. It isolates the context's NIC queue pairs, synchronizes the GPU and releases its links and buffer registrations. Success invalidates all link and buffer handles owned by that context.

For mixed local and RoCE batches, perform both cleanup steps. After successful cleanup, free the caller-owned descriptors, metadata and payload allocations. Partial initialization can leave cleanup records, so use the corresponding close function even after a setup failure. If close fails, retain the affected memory and retry; `-EOWNERDEAD` requires exiting and restarting the process. Stop the SSD target separately with its STOP operation after all initiators have closed their links.

## HIP

`mflashkv::hip` mirrors the CUDA RoCE API on `hipStream_t` and reaches the same verbs target. It drives the GPU-resident queue pair of ROCm/rocm-xio's rdma-ep, which sets these differences from CUDA:

| | HIP behavior |
|---|---|
| Links per context | rocm-xio opens one protection domain and one RC queue pair per context. A context carries one link in its lifetime; a second `hip::prepare_link` returns `-EBUSY`. Open one context per link and register payload memory in the context of the link that uses it. |
| Local address | `hip::create_context` takes the HCA name and an optional provider name. rocm-xio selects the RoCEv2 GID on port 1 and connects at the port's active MTU, so `hip::prepare_link` returns `-ENOTSUP` for a target whose path MTU limit is lower. |
| NIC work | One 32-thread block serves each link. Lane 0 sends the payload in one RDMA write if all pages in a write wave are contiguous and share an `lkey`. Otherwise it sends one write per page. |
| Submission | `hip::submit_batches` enqueues the kernel and returns. The kernel waits for payload and SQ writes to complete before ringing the NVMe doorbell. |
| Read policy | `Fused` and `Pipelined` both read the CQ first and fetch pages for successful NVMe commands. |
| Timeout | Each wave's NVMe completion deadline is enforced. rocm-xio waits for NIC completions without a deadline, so a NIC that stops completing blocks the kernel. |
| Failures | rocm-xio aborts the process when it cannot open the RDMA device or connect the queue pair. `-EOWNERDEAD` is not used. |

Graph capture is not exercised by the examples. Stop submissions before calling `hip::close_context`. It isolates the queue pair, synchronizes the GPU and releases the link, the registrations and the rocm-xio backend.

## MUSA

`mflashkv::musa` follows the CUDA RoCE setup and cleanup sequence on `musaStream_t`. The caller supplies `IoLink` and `IoBuffer` descriptors and owns the payload memory. The context tracks queue pairs and registrations, including partial setup. Use `link.device` in each device-resident batch and `buffer.view` for the payload address and key.

`LinkOptions::max_polls` bounds NIC completion polls per wave. `query_link_state` reports the host lifecycle. After stream synchronization, check `link.device->state.fault` separately: a later transport fault can stop the link without invalidating confirmed reads. Stop submissions and retire graphs before `close_context`; free payload memory only after cleanup succeeds.

## Ascend

### Connection and memory

1. Initialize CANN and ACLSHMEM on the selected NPU. Prepare a local URMA target endpoint per QID at depth 256 with DRAM queues and slots.
2. Allocate `ascend::link_storage_bytes()` of 64-byte-aligned registered symmetric HBM per link. Pass the storage, exported endpoint, local device/EID options and an empty `ascend::IoLink` to `ascend::open_link`. A zero `block_count` selects the rest of the namespace starting at `first_block`.
3. Use a registered symmetric HBM page for each request and set `lkey` to zero. The link supplies the transport credentials. Descriptors, counts and results must be NPU-accessible.

### Execution and completion

```cpp
int read_ascend(const mflashkv::IoBatch* batches, uint32_t n, aclrtStream stream) {
    int rc = mflashkv::ascend::submit_batches(batches, n, stream, mflashkv::Operation::Read);
    if (rc) return rc;
    return mflashkv::ascend::finish_batches(batches, n, stream);
}
```

Use one ordered ACL stream for the pair. One AIV worker drives each link. Finish reads NVMe CQ snapshots and fetches the pages of successful commands as a group. Each request keeps its own destination address. The worker publishes `Success` once the group completes and its data is visible. `LinkOptions::max_polls` bounds stale NVMe CQ polls per wave. Use `aclrtSynchronizeStream` to wait for an ordinary stream run.

### Cleanup and diagnostics

Retire stream and graph users before calling `ascend::close_link`. After a successful close, release the symmetric allocations and runtime. Each new link starts from the initial NVMe queue state. Stop and reinitialize the target and export a fresh endpoint before reconnecting to a previously used queue.

If `close_link` returns `-EIO`, retain the allocations and retry the remaining CPU URMA cleanup. If open or close returns `ascend::kProcessExitRequired` (`-EOWNERDEAD`), keep the symmetric HBM and target registrations alive until the owning process exits. For other setup failures that leave `link.connection` populated, call `close_link` to finish cleanup. [Ascend example](README.md#ascend)
