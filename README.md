# TandemKV: Rethinking GPU-Initiated I/O for Low-Latency Sparse KV-Cache Offloading

[![Paper PDF](https://img.shields.io/badge/Paper-TandemKV.pdf-008B74?style=flat-square)](paper/TandemKV.pdf)
[![CUDA 12.8+](https://img.shields.io/badge/CUDA-12.8%2B%20(sm__90)-76B900?style=flat-square)](#quick-start)
[![License](https://img.shields.io/badge/License-Open%20Source-3B6FB6?style=flat-square)](LICENSE)

> **Paper:** [**Rethinking GPU-Initiated I/O for Low-Latency Sparse KV-Cache Offloading (`paper/TandemKV.pdf`)**](paper/TandemKV.pdf)

<p align="center">
  <img src="results/plots/fig3_tandemkv_arch.png" width="94%" alt="TandemKV Architecture"/>
</p>

<p align="center">
  <img src="results/plots/fig9_eval_timeline.png" width="94%" alt="Critical-Path Timeline Contrasting MFlashKV vs. TandemKV"/>
</p>

## Overview

As frontier LLMs scale and multi-turn agentic workloads accumulate long contexts, KV caches outgrow GPU HBM and host DRAM, making offloading to local and remote NVMe SSDs essential. Recent GPU-initiated offloading systems—exemplified by **MFlashKV**—move the *entire* KV loading stack (NVMe/RDMA drivers, PCIe doorbells, and exact-LRU cache management) onto GPU SMs to avoid slow OS-kernel CPU I/O.

Even under lookahead prefetching that overlaps SSD I/O with layer computation, pushing the entire stack onto GPU SMs still leaves substantial latency exposed on the *inference critical path*: control-heavy storage/RDMA drivers (`16.1–18.5 µs` submission, `28.4–114 µs` CQE polling) and in-kernel GPU LRU updates (`21.3–22.0 µs`) are poorly suited to GPU warps, while deferred CQE harvesting and staging-buffer copies pile up at layer $\ell-1$'s tail and overrun trailing MoE `all-to-all` (`87.9–187.2 µs` exposed locally; `317.3–430.6 µs` over RoCEv2). However, the observation in prior work that CPU-driven I/O is slow and core-hungry is based on *OS kernel-space* I/O (syscalls, locks, and interrupts). In practice, *user-space* CPU I/O bypasses the OS kernel, saturates modern NVMe SSDs on a single core, and matches or outperforms GPU-initiated I/O.

We present **TandemKV**, a cooperative KV-cache read runtime that decouples control-plane storage I/O and eviction maintenance onto the CPU while keeping parallel HBM block-table lookups and bulk data movement on the GPU:

- **User-Space CPU NVMe Driver and Lightweight GPU–CPU Queue:** Returns storage and RDMA drivers to a user-space CPU poller (SPDK-style NVMe polling and `libibverbs`), saturating multi-SSD bandwidth on a single core while removing in-GPU driver complexity. GPU kernels interact only with a compact GPU–CPU communication queue in UVA, cutting GPU submission nearly in half (`8.8–9.2` vs. `16.1–18.5 µs`) and eliminating in-GPU CQE parsing (`<1 µs`), while 64-byte SQE/WQE assembly and CQE polling overlap with GPU compute.
- **Asynchronous CPU-Side Eviction Maintenance with HBM Block Address Table:** Moves eviction maintenance asynchronously to a background CPU core via a zero-SM Copy-Engine access-log transfer—preserving exact-LRU semantics (`≤ 0.02%` hit-rate parity) while supporting host structures such as SGLang `RadixTree`. Meanwhile, the HBM block address table stays on the GPU for parallel lookups and epoch-guarded lazy eviction (`5.9–17.0 µs`; `10.2–10.7 µs` even on a `256 MiB` table), guaranteeing newly claimed miss slots stay disjoint from active compute slots.
- **CPU as an Active SSD Proxy Hiding CQE Harvesting and Destination Copies:** Turns the CPU poller into an *active SSD proxy* during GPU compute. Queues and staging buffers reside in local host DRAM so the CPU harvests CQEs without cross-PCIe polling. On remote SSDs, because target SSDs already DMA missed pages sequentially into a contiguous remote staging buffer, receiving into contiguous local host DRAM exploits this contiguity via bulk 1-SGE 256 KiB `RDMA_READ`s (avoiding fragmented 4 KiB BAR1 scatter and DOCA/peermem) before trailing `all-to-all` begins. As pages land, asynchronous GPU copy engines (zero-SM Copy Engine or Hopper TMA) scatter blocks into HBM behind compute, cutting post-compute sync to `~1 µs` (`2.4–3.4 µs` total exposed).

## Key Results

Evaluated on Hopper H20 GPUs over physical enterprise NVMe SSDs in both local PCIe and disaggregated RoCEv2 setups—spanning `BS = 1–512`, contexts up to `128K`, `256 MiB` block tables, and multi-GPU runs under `80%` host CPU load—**TandemKV** cuts end-to-end per-layer latency by up to **`9.8%` locally** and **`21.5–33.8%` over RoCEv2**, reducing compute-covered exposed overhead to **`2.4–3.4 µs/layer`** (**`17–68×` lower locally** and **`125–297×` lower remotely**) on a single polling core. Plugging in SGLang `RadixTree` on public Mooncake/Kimi and Qwen-Bailian traces further lifts shared-prefix hit rates by **`3–4%`** (**`21.4–26.2%` fewer SSD misses** and **`13.1–19.9×` lower mean exposed latency**).

<p align="center">
  <img src="results/plots/fig6_eval_e2e.png" width="94%" alt="End-to-End Per-Layer Latency"/>
</p>

<p align="center">
  <img src="results/plots/fig11_eval_ablation_breakdown.png" width="94%" alt="Component-Wise Latency Breakdown"/>
</p>

See [`results/plots/REPRODUCTION_SUMMARY.md`](results/plots/REPRODUCTION_SUMMARY.md) for all verified metric tables and figures.

## Quick Start

Requires Linux x86_64, `g++` (C++17), CUDA `12.4+` (`sm_90`), `libnuma-dev` (optional: `libibverbs-dev`, Mellanox DOCA `3.4+` for the MFlashKV remote baseline, TeX Live for `make paper`).

```bash
make all         # Build libtandemkv.a, baselines, vfio/RDMA tools, and benchmarks
make reproduce   # Run SHA-256 check + Figs. 1b, 2, 6–13 (--sec3|--local|--roce|--stress|--ablation|--radix)
make plots       # Verify CSV metrics & regenerate PNG figures (no GPU/NVMe required)
make paper       # Compile paper/TandemKV.pdf
```

Minimal single-CUDA-Graph example: [`examples/cpu_spdk/minimal_e2e.cu`](examples/cpu_spdk/minimal_e2e.cu). For standalone `vfio-pci` binding or shared-QID A/B benchmarking against MFlashKV, see [`scripts/bind_vfio_nvme.sh`](scripts/bind_vfio_nvme.sh) and [`target/README.md`](target/README.md).

## Citation

```bibtex
@techreport{zeng2026tandemkv,
  title       = {Rethinking {GPU}-Initiated {I/O} for Low-Latency Sparse {KV}-Cache Offloading},
  author      = {Zeng, Shaoxun and Yu, Yang and Qi, Chengxiang and Gao, Xinyu and Fu, Shaohong},
  institution = {WeChat AI, Tencent},
  year        = {2026}
}
```
