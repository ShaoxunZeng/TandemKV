# TandemKV Reproduced Paper Metrics Summary

Generated directly from Hopper H20 + physical dual Solidigm 6.4 TB PCIe Gen4 NVMe SSD CSVs (local PCIe & disaggregated 200 GbE RoCEv2) in `results/paper`.

## 1. Standalone 1-Core User-Space CPU I/O vs. MFlashKV GPU-Initiated I/O (Figure 2)

| Regime | Metric | MFlashKV (`Fused`) | 1-Core User-Space CPU | Gain / Parity |
| :--- | :--- | :---: | :---: | :---: |
| Local PCIe 1-SSD (`QD=1`) | P50 / P99 Latency | `78.4` / `133.8 us` | `73.4` / `129.7 us` | `1.07x` faster |
| Local PCIe 1-SSD Peak | Read Bandwidth | `4.26 GB/s` | `4.34 GB/s` | `96.4%` of rated max |
| Local PCIe 2-SSD (`7,680` blks) | P50 Latency / Peak BW | `3711 us` / `8.48 GB/s` | `3652 us` / `8.61 GB/s` | `95.7%` of 2-SSD rated max |
| Remote 200 GbE RoCEv2 (`1,845` blks) | P50 / P99 Latency | `1549` / `1677 us` | `1096` / `1252 us` | `1.41x` lower P50 (`1.34x` P99) |
| Remote 200 GbE RoCEv2 (`3,000` blks) | P50 / P99 Latency | `1894` / `3646 us` | `1635` / `1744 us` | `2.09x` lower P99 |
| Remote 200 GbE RoCEv2 Peak (`7680` blks) | P50 Latency / Dual-SSD BW | `4270 us` / `7.37 GB/s` | `3764 us` / `8.36 GB/s` | `92.9%` of 2-SSD rated max (`1.31x` P99) |

## 2. End-to-End Layer Latency & Exposed Critical-Path Overhead (Figures 6 & 7)

| Workload | MFlashKV (`Pipe`) E2E (`T_exp`) | MFlashKV (`Fused`) E2E (`T_exp`) | TandemKV (w/o Copy) E2E (`T_exp`) | **TandemKV E2E (`T_exp`)** | E2E / `T_exp` Gain |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Local `BS=16` (0.77 MiB) | `398.2` (`45.1`) | `387.9` (`34.8`) | `374.4` (`21.2`) | **`367.2` (`14.21`)** | **`-7.8%` / `3.2x`** |
| Local High-Hit (1.2 ms) | `1250.9` (`47.6`) | `1248.5` (`45.2`) | `1232.9` (`29.5`) | **`1206.0` (`2.75`)** | **`-3.6%` / `17.3x`** |
| Local Std Decode (1.5 ms) | `1591.1` (`87.8`) | `1586.4` (`83.1`) | `1563.7` (`60.5`) | **`1506.0` (`2.88`)** | **`-5.3%` / `30.5x`** |
| Local Dense (`a2a=0`, 1.5 ms) | `1691.2` (`188.4`) | `1685.1` (`182.4`) | `1662.7` (`160.0`) | **`1505.4` (`2.66`)** | **`-11.0%` / `70.8x`** |
| Local Heavy Burst (1.8 ms) | `1990.6` (`187.2`) | `1991.5` (`188.1`) | `1950.4` (`147.0`) | **`1806.1` (`3.01`)** | **`-9.3%` / `62.2x`** |
| RoCEv2 4-QP (`a2a=100`) | `1933.5` (`430.6`) | `1820.1` (`317.3`) | `1563.2` (`60.3`) | **`1505.8` (`2.80`)** | **`-22.1%` / `153.8x`** |
| RoCEv2 4-QP Dense (`a2a=0`) | `2047.1` (`544.7`) | `1906.7` (`404.3`) | `1662.7` (`160.2`) | **`1505.2` (`2.82`)** | **`-26.5%` / `193.2x`** |
| RoCEv2 Cross-Node (`+2 MiB a2a`) | `1931.1` (`419.1`) | `2152.8` (`641.0`) | `1588.5` (`76.5`) | **`1515.3` (`3.36`)** | **`-21.5%` / `124.7x`** |
| RoCEv2 Cross-Node (`+3.5 MiB a2a`) | `2287.5` (`775.6`) | `2484.1` (`972.3`) | `1515.5` (`3.5`) | **`1514.6` (`2.61`)** | **`-33.8%` / `297.2x`** |
| RoCEv2 2-QP (`a2a=100`) | `2209.0` (`706.3`) | `1943.7` (`441.0`) | `1568.1` (`65.4`) | **`1505.6` (`2.93`)** | **`-31.8%` / `241.1x`** |

## 3. Multi-GPU 80% Host CPU Load & Out-of-L2 Block-Table Scaling (Figure 8)

- **80% 224-Thread Host CPU Load (1 GPU):** MFlashKV `T_exposed = 165.78 us` vs. **TandemKV `2.43 us`** (`68.2x` lower).
- **256 MiB Out-of-L2 HBM Block Address Table (`64M` keys, `>5x` Hopper L2):** GPU `Plan` drops from `17.94 us` to **`10.50 us`**, holding `T_exposed` steady at **`2.75 us`**.

## 4. Factorized Mechanism Attribution (Figure 11)

| Variant | GPU `Plan` (`us`) | GPU `Issue` (`us`) | `Finish` (`us`) | `T_exposed` (`us`) | Hit Rate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| All-GPU Base (MFlashKV) | `20.77` | `14.30` | `158.99` | `60.03` | `91.95%` |
| + Async CPU Cache Maintenance | `12.40` | `14.24` | `159.92` | `61.66` | `91.93%` |
| + User-Space CPU I/O & 8 B Queue | `21.63` | `7.98` | `134.14` | `36.21` | `91.95%` |
| TandemKV (w/o Bulk Copy) | `12.21` | `8.00` | `134.35` | `36.11` | `91.93%` |
| **TandemKV (Full)** | `12.30` | `8.13` | `0.93` | `2.72` | `91.93%` |

## 5. SGLang `RadixTree` Integration on Public Production Traces (Figure 13)

| Public Trace | Cache Policy | GPU `Plan` (`us/layer`) | CPU Maint. (`us/layer`) | Hit Rate | Misses (`/layer`) | P50 `T_exposed` (`us/layer`) | Mean `T_exposed` (`us/layer`) | Mean Layer E2E (`us/layer`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `mooncake_conv` | `MFlashKV_GPU_PureLRU` | `22.19` | --- | `84.68%` | `2942` | `309.10` | `606.3` | `2106.3` |
| `mooncake_conv` | `TandemKV_CPU_FlatLRU` | `7.33` | `172.2` | `84.74%` | `2930` | `197.06` | `545.1` | `2045.1` |
| `mooncake_conv` | `TandemKV_CPU_Radix_Unpinned` | `7.23` | `236.5` | `87.43%` | `2413` | `44.10` | `163.2` | `1663.2` |
| `mooncake_conv` | `TandemKV_CPU_RadixTree` | `7.34` | `239.9` | `88.70%` | `2170` | `0.86` | `32.1` | `1532.1` |
| `mooncake_toolagent` | `MFlashKV_GPU_PureLRU` | `22.32` | --- | `85.00%` | `2879` | `299.97` | `495.3` | `1995.3` |
| `mooncake_toolagent` | `TandemKV_CPU_FlatLRU` | `7.87` | `171.2` | `85.03%` | `2874` | `224.96` | `419.8` | `1919.8` |
| `mooncake_toolagent` | `TandemKV_CPU_Radix_Unpinned` | `7.34` | `243.5` | `87.20%` | `2458` | `65.01` | `176.6` | `1676.6` |
| `mooncake_toolagent` | `TandemKV_CPU_RadixTree` | `7.38` | `241.2` | `88.91%` | `2130` | `0.86` | `37.7` | `1537.7` |
| `bailian_qwencoder` | `MFlashKV_GPU_PureLRU` | `22.38` | --- | `86.01%` | `2686` | `296.19` | `340.5` | `1840.5` |
| `bailian_qwencoder` | `TandemKV_CPU_FlatLRU` | `9.22` | `168.8` | `86.12%` | `2666` | `215.47` | `242.9` | `1742.9` |
| `bailian_qwencoder` | `TandemKV_CPU_Radix_Unpinned` | `7.90` | `358.6` | `88.16%` | `2273` | `0.90` | `49.2` | `1549.2` |
| `bailian_qwencoder` | `TandemKV_CPU_RadixTree` | `7.30` | `345.0` | `89.01%` | `2111` | `0.90` | `17.1` | `1517.1` |
