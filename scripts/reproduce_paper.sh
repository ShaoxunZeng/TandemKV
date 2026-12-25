#!/usr/bin/env bash
# ================================================================================================
# TandemKV Master Paper Reproduction Suite
# Reproduces ALL empirical data & performance figures in the TandemKV paper (Figures 1b, 2, 6-13)
# head-to-head against MFlashKV (Pipelined & Fused) across physical enterprise NVMe SSDs
# (both local PCIe Gen4 and disaggregated 200 GbE RoCEv2 pools).
#
# Usage:
#   ./scripts/reproduce_paper.sh                 # Run all hardware suites + generate plots
#   ./scripts/reproduce_paper.sh --sec3          # Section 3 / Figure 2 (CPU vs. GPU standalone I/O)
#   ./scripts/reproduce_paper.sh --local         # Figures 1(b), 6(a), 7, 9(a), 10(a), 12(a)
#   ./scripts/reproduce_paper.sh --roce          # Figures 1(b), 6(b), 7, 9(b), 10(b) (200 GbE RoCEv2 physical SSDs)
#   ./scripts/reproduce_paper.sh --stress        # Figure 8 (80% 224-thread CPU stress & 256 MiB out-of-L2 scaling)
#   ./scripts/reproduce_paper.sh --ablation      # Figures 11 & 12(b) (factorized 2x2 ablation & window collapse)
#   ./scripts/reproduce_paper.sh --radix         # Figure 13 (SGLang RadixTree on 3 public production traces)
#   ./scripts/reproduce_paper.sh --plot-only     # Audit CSVs & render all figures without re-running hardware
#
# Environment overrides (defaults match Hopper H20 NUMA Node 1 testbed):
#   OUT_DIR=results/paper          MFLASHKV_QID_SOCK=/tmp/mflashkv_qid.sock
#   TANDEMKV_GPU=4                 TANDEMKV_GPU2=5                TANDEMKV_NUMA=1
#   TANDEMKV_SPDK_CORES=56,57,59,60  TANDEMKV_SPDK_CORE=56        TANDEMKV_LRU_CORE=58
#   TANDEMKV_ROCE_HCA=mlx5_bond_8  TANDEMKV_TARGET_HCA=mlx5_bond_2  TANDEMKV_GID_IDX=3
# ================================================================================================

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

OUT_DIR="${OUT_DIR:-$REPO_ROOT/results/paper}"
PLOT_DIR="${PLOT_DIR:-$REPO_ROOT/results/plots}"
SOCK="${MFLASHKV_QID_SOCK:-/tmp/mflashkv_qid.sock}"

GPU="${TANDEMKV_GPU:-4}"
GPU2="${TANDEMKV_GPU2:-5}"
NUMA="${TANDEMKV_NUMA:-1}"
SPDK_CORES="${TANDEMKV_SPDK_CORES:-56,57,59,60}"
SPDK_CORE="${TANDEMKV_SPDK_CORE:-56}"
LRU_CORE="${TANDEMKV_LRU_CORE:-58}"
SPDK_CORE2="${TANDEMKV_SPDK_CORE2:-60}"
LRU_CORE2="${TANDEMKV_LRU_CORE2:-62}"

ROCE_HCA="${TANDEMKV_ROCE_HCA:-mlx5_bond_8}"
TARGET_HCA="${TANDEMKV_TARGET_HCA:-mlx5_bond_2}"
GID_IDX="${TANDEMKV_GID_IDX:-3}"

RUN_SEC3=0; RUN_LOCAL=0; RUN_ROCE=0; RUN_STRESS=0; RUN_ABL=0; RUN_RADIX=0; PLOT_ONLY=0
if [[ $# -eq 0 ]]; then
    RUN_SEC3=1; RUN_LOCAL=1; RUN_ROCE=1; RUN_STRESS=1; RUN_ABL=1; RUN_RADIX=1
else
    for arg in "$@"; do
        case "$arg" in
            --all)       RUN_SEC3=1; RUN_LOCAL=1; RUN_ROCE=1; RUN_STRESS=1; RUN_ABL=1; RUN_RADIX=1 ;;
            --sec3)      RUN_SEC3=1 ;;
            --local)     RUN_LOCAL=1 ;;
            --roce)      RUN_ROCE=1 ;;
            --stress)    RUN_STRESS=1 ;;
            --ablation)  RUN_ABL=1 ;;
            --radix)     RUN_RADIX=1 ;;
            --plot-only) PLOT_ONLY=1 ;;
            *) echo "Unknown flag: $arg" >&2; exit 2 ;;
        esac
    done
fi

mkdir -p "$OUT_DIR" "$PLOT_DIR"

if [[ $PLOT_ONLY -eq 1 ]]; then
    python3 ./scripts/plot_paper_figures.py --results-dir "$OUT_DIR" --out-dir "$PLOT_DIR"
    exit 0
fi

echo "=== [Step 0] Building TandemKV + MFlashKV baselines & verifying bit-exact SHA-256 reads ==="
make all
MFLASHKV_LINKS=4 ./scripts/start_qid_daemon.sh
./build/bin/verify_sha256 --sock "$SOCK" --gpu "$GPU" --numa "$NUMA"

COMMON=(--sock "$SOCK" --gpu "$GPU" --numa "$NUMA" --links 4 --spdk-workers 1 --spdk-cores "$SPDK_CORES" --lru-core "$LRU_CORE" --active-sm 0)

# ------------------------------------------------------------------------------------------------
# 1. Section 3 / Figure 2: Standalone 1-Core User-Space CPU I/O vs. MFlashKV GPU-Initiated I/O
# ------------------------------------------------------------------------------------------------
if [[ $RUN_SEC3 -eq 1 ]]; then
    echo "=== [Section 3 / Fig. 2(a-c)] Local PCIe Gen4 NVMe 1-SSD, 2-SSD & Core-Scaling Sweeps ==="
    S1="$OUT_DIR/sec3_local_1ssd_sweep.csv"
    rm -f "$S1"
    ./build/bin/sec3_local_breakdown_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" \
        --links 1 --cpu-cores 1 --cores "$SPDK_CORE" --batch 1 --warmup 20 --samples 100 --header | tee -a "$S1"
    ./build/bin/sec3_local_breakdown_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" \
        --links 2 --cpu-cores 1 --cores "$SPDK_CORE" --batch 3840 --warmup 20 --samples 100 | tee -a "$S1"

    S2="$OUT_DIR/sec3_local_2ssd_sweep.csv"
    rm -f "$S2"; first=1
    for b in 4 16 64 150 512 1024 1845 2048 4300 7680; do
        hdr=(); [[ $first -eq 1 ]] && hdr=(--header) && first=0
        ./build/bin/sec3_local_breakdown_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" \
            --links 4 --cpu-cores 1 --cores "$SPDK_CORE" --batch "$b" --warmup 20 --samples 100 "${hdr[@]}" | tee -a "$S2"
    done

    SC="$OUT_DIR/sec3_local_cores.csv"
    rm -f "$SC"; first=1
    for c in 1 2 4; do
        hdr=(); [[ $first -eq 1 ]] && hdr=(--header) && first=0
        ./build/bin/sec3_local_breakdown_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" \
            --links 4 --cpu-cores "$c" --cores "$SPDK_CORES" --batch 7680 --warmup 20 --samples 100 "${hdr[@]}" | tee -a "$SC"
    done

    if [[ -x ./build/bin/sec3_remote_breakdown_bench ]]; then
        echo "=== [Section 3 / Fig. 2(d-f)] Remote 200 GbE RoCEv2 Physical Dual-SSD CPU libibverbs vs. DOCA GPUNetIO ==="
        SR="$OUT_DIR/sec3_remote_roce_sweep.csv"
        rm -f "$SR"
        ./build/bin/sec3_remote_breakdown_bench --sock "$SOCK" --hca "$ROCE_HCA" --target-hca "$TARGET_HCA" \
            --gid-index "$GID_IDX" --gpu "$GPU" --numa "$NUMA" --links 4 \
            --batches 64,256,512,1550,1845,3000,4300,7680 \
            --warmup 25 --samples 100 --header | tee "$SR"
    else
        echo "[Skip] sec3_remote_breakdown_bench not built (Mellanox DOCA not installed on this host)."
    fi
fi

# ------------------------------------------------------------------------------------------------
# 2. Local PCIe End-to-End, Workload Matrix, Batch Curve & All-to-All Sweep (Figs. 1b, 6a, 7, 9a, 10a, 12a)
# ------------------------------------------------------------------------------------------------
if [[ $RUN_LOCAL -eq 1 ]]; then
    if [[ -x ./build/bin/moe_alltoall_bench ]]; then
        echo "=== [Section 2 & 5.1] Profiling 8-GPU NVLink / RoCEv2 MoE All-to-All Window ==="
        ./build/bin/moe_alltoall_bench | tee "$OUT_DIR/moe_alltoall_h20.csv" || true
    fi

    echo "=== [Figs. 1b, 9a, 10a] Local Trailing MoE All-to-All Sweep & Early-Poll Audit ==="
    OUT1="$OUT_DIR/fig8_a2a_sweep_local.csv"
    rm -f "$OUT1"; first=1
    for a2a in 0 50 80 100 130 180 250; do
        hdr=(); [[ $first -eq 1 ]] && hdr=(--header) && first=0
        ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" \
            --label "Local_1500us_a2a_${a2a}" --keys 19200 --misses 1550 \
            --gap-us 1500 --a2a-us "$a2a" --warmup 15 --samples 60 "${hdr[@]}" | tee -a "$OUT1"
    done
    ./build/bin/fig8_multistream_e2e_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" --links 4 \
        --spdk-workers 1 --spdk-cores "$SPDK_CORES" --lru-core "$LRU_CORE" --active-sm 1 \
        --label "Local_1500us_early_finish_500us_activeSM" --keys 19200 --misses 1550 \
        --gap-us 1500 --a2a-us 100 --early-finish-us 500 --warmup 15 --samples 60 | tee -a "$OUT1"

    echo "=== [Figs. 6a, 7, 12a] Decode Batch Size Sweep BS = 1 -> 512 (ISL=32K / OSL=1K) ==="
    OUT3="$OUT_DIR/fig8_exp5a_batch_curve.csv"
    rm -f "$OUT3"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label BS_1   --keys 128   --misses 10   --gap-us 200  --a2a-us 20  --warmup 15 --samples 60 --header | tee -a "$OUT3"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label BS_4   --keys 512   --misses 42   --gap-us 240  --a2a-us 24  --warmup 15 --samples 60 | tee -a "$OUT3"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label BS_8   --keys 1024  --misses 88   --gap-us 280  --a2a-us 28  --warmup 15 --samples 60 | tee -a "$OUT3"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label BS_16  --keys 2048  --misses 180  --gap-us 350  --a2a-us 35  --warmup 15 --samples 60 | tee -a "$OUT3"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label BS_32  --keys 4096  --misses 390  --gap-us 500  --a2a-us 50  --warmup 15 --samples 60 | tee -a "$OUT3"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label BS_64  --keys 8192  --misses 820  --gap-us 750  --a2a-us 75  --warmup 15 --samples 60 | tee -a "$OUT3"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label BS_128 --keys 16384 --misses 1750 --gap-us 1150 --a2a-us 100 --warmup 15 --samples 60 | tee -a "$OUT3"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label BS_256 --keys 32768 --misses 3800 --gap-us 1800 --a2a-us 150 --slots 98304  --reserve 16384 --warmup 15 --samples 60 | tee -a "$OUT3"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label BS_512 --keys 56000 --misses 5500 --gap-us 2500 --a2a-us 220 --slots 196608 --reserve 24576 --num-keys 2097152 --warmup 15 --samples 60 | tee -a "$OUT3"

    echo "=== [Figs. 6a, 7] Sequence Profiles (ISL/OSL) & Local Decode Regimes ==="
    OUT4="$OUT_DIR/fig8_exp5b_isl_osl_and_regimes.csv"
    rm -f "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label 2K_256_BS64    --keys 6400  --misses 140  --gap-us 650  --a2a-us 65  --warmup 15 --samples 60 --header | tee -a "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label 8K_512_BS64    --keys 8192  --misses 450  --gap-us 700  --a2a-us 70  --warmup 15 --samples 60 | tee -a "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label 32K_1K_BS64    --keys 16384 --misses 1600 --gap-us 1150 --a2a-us 99  --warmup 15 --samples 60 | tee -a "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label 32K_8K_BS64    --keys 19200 --misses 2650 --gap-us 1450 --a2a-us 99  --warmup 15 --samples 60 | tee -a "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label 128K_2K_BS64   --keys 24576 --misses 3400 --gap-us 1700 --a2a-us 99  --slots 131072 --reserve 20480 --warmup 15 --samples 60 | tee -a "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label 128K_4K_BS128  --keys 49152 --misses 5600 --gap-us 2300 --a2a-us 126 --slots 196608 --reserve 24576 --num-keys 2097152 --warmup 15 --samples 60 | tee -a "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label HighHit_1200us --keys 19200 --misses 1200 --gap-us 1200 --a2a-us 90  --warmup 15 --samples 60 | tee -a "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label StdDec_1500us  --keys 19200 --misses 1550 --gap-us 1500 --a2a-us 100 --warmup 15 --samples 60 | tee -a "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label StdDec_Dense0  --keys 19200 --misses 1550 --gap-us 1500 --a2a-us 0   --warmup 15 --samples 60 | tee -a "$OUT4"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label Burst_1800us   --keys 19200 --misses 2400 --gap-us 1800 --a2a-us 126 --warmup 15 --samples 60 | tee -a "$OUT4"
fi

# ------------------------------------------------------------------------------------------------
# 3. Disaggregated Remote RoCEv2 Physical Dual-SSD Serving & Window Sweep (Figs. 1b, 6b, 7, 9b, 10b)
# ------------------------------------------------------------------------------------------------
if [[ $RUN_ROCE -eq 1 ]]; then
    if [[ -x ./build/bin/fig8_rdma_multistream_bench ]]; then
        echo "=== [Figs. 1b, 6b, 7, 9b, 10b] Disaggregated Remote RoCEv2 Physical Dual-SSD Serving & Compute-Window Sweep ==="
        OUT2="$OUT_DIR/fig8_a2a_sweep_roce.csv"
        rm -f "$OUT2"
        RCOMMON=(--sock "$SOCK" --hca "$ROCE_HCA" --target-hca "$TARGET_HCA" --gid-index "$GID_IDX" --gpu "$GPU" --numa "$NUMA" --spdk-core "$SPDK_CORE" --lru-core "$LRU_CORE" --active-sm 0 --warmup 10 --samples 30)
        ./build/bin/fig8_rdma_multistream_bench "${RCOMMON[@]}" --links 4 --keys 19200 --misses 1550 --gap-us 1500 --a2a-us 0   --a2a-roce-kb 0    --label "RoCE_4QP_a2a0" --header | tee -a "$OUT2"
        ./build/bin/fig8_rdma_multistream_bench "${RCOMMON[@]}" --links 4 --keys 19200 --misses 1550 --gap-us 1500 --a2a-us 100 --a2a-roce-kb 0    --label "RoCE_4QP_NVLinkA2A_100" | tee -a "$OUT2"
        ./build/bin/fig8_rdma_multistream_bench "${RCOMMON[@]}" --links 4 --keys 19200 --misses 1550 --gap-us 1500 --a2a-us 98  --a2a-roce-kb 2048 --label "RoCE_4QP_CrossNodeA2A_2MiB" | tee -a "$OUT2"
        ./build/bin/fig8_rdma_multistream_bench "${RCOMMON[@]}" --links 4 --keys 19200 --misses 1550 --gap-us 1500 --a2a-us 166 --a2a-roce-kb 3584 --label "RoCE_4QP_CrossNodeA2A_3.5MiB" | tee -a "$OUT2"
        for spec in "0:0:0" "200:20:0" "500:50:0" "1000:85:0" "1200:90:0" "1500:100:0" "1800:120:0" "1500:98:2048"; do
            IFS=: read -r g a rk <<< "$spec"
            ./build/bin/fig8_rdma_multistream_bench "${RCOMMON[@]}" --links 2 --keys 19200 --misses 1550 \
                --gap-us "$g" --a2a-us "$a" --a2a-roce-kb "$rk" --label "RoCE_2QP_gap${g}_a2a${a}_rk${rk}" | tee -a "$OUT2"
        done
    else
        echo "[Skip] fig8_rdma_multistream_bench not built (Mellanox DOCA not installed on this host)."
    fi
fi

# ------------------------------------------------------------------------------------------------
# 4. Multi-GPU 80% Host CPU Load & Out-of-L2 Block-Table Scaling (Figure 8)
# ------------------------------------------------------------------------------------------------
if [[ $RUN_STRESS -eq 1 ]]; then
    echo "=== [Fig. 8(b)] Out-of-L2 HBM Block-Table Scaling (4 MiB -> 256 MiB, >5x Hopper 50 MiB L2) ==="
    OUT7A="$OUT_DIR/fig8_l2_scale.csv"
    rm -f "$OUT7A"; first=1
    for spec in "1048576:524288:4M" "16777216:1048576:64M" "33554432:2097152:128M" "67108864:4194304:256M"; do
        IFS=: read -r nk ns tag <<< "$spec"
        hdr=(); [[ $first -eq 1 ]] && hdr=(--header) && first=0
        ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --random-working-set \
            --label "Dir_${tag}" --num-keys "$nk" --slots "$ns" --reserve 10240 \
            --keys 19200 --misses 1024 --gap-us 1500 --a2a-us 100 --warmup 12 --samples 40 "${hdr[@]}" | tee -a "$OUT7A"
    done

    echo "=== [Fig. 8(a)] Multi-GPU Contention Under 80% Host CPU Load ==="
    OUT7B="$OUT_DIR/fig8_multigpu_cpu_stress.csv"
    rm -f "$OUT7B"
    ./build/bin/fig8_multistream_e2e_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" --links 2 --link-offset 0 \
        --spdk-workers 1 --spdk-cores "$SPDK_CORE" --lru-core "$LRU_CORE" --active-sm 0 \
        --label "1GPU_0pctCPU" --keys 19200 --misses 1350 --gap-us 1500 --a2a-us 100 --warmup 15 --samples 50 --header | tee -a "$OUT7B"

    ./build/bin/fig8_multistream_e2e_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" --links 2 --link-offset 0 \
        --spdk-workers 1 --spdk-cores "$SPDK_CORE" --lru-core "$LRU_CORE" --active-sm 0 \
        --label "2GPU_0pctCPU_G4" --keys 19200 --misses 1350 --gap-us 1500 --a2a-us 100 --warmup 15 --samples 50 > /tmp/tkv_mg0_g0.csv &
    P0=$!
    ./build/bin/fig8_multistream_e2e_bench --sock "$SOCK" --gpu "$GPU2" --numa "$NUMA" --links 2 --link-offset 2 \
        --spdk-workers 1 --spdk-cores "$SPDK_CORE2" --lru-core "$LRU_CORE2" --active-sm 0 \
        --label "2GPU_0pctCPU_G5" --keys 19200 --misses 1350 --gap-us 1500 --a2a-us 100 --warmup 15 --samples 50 > /tmp/tkv_mg0_g1.csv &
    P1=$!
    wait "$P0" "$P1"
    cat /tmp/tkv_mg0_g0.csv /tmp/tkv_mg0_g1.csv | tee -a "$OUT7B"

    python3 -c '
import multiprocessing, os, time
n_workers = max(4, int((os.cpu_count() or 32) * 0.80))
def spin():
    while True:
        x = 0
        for i in range(50000): x += i
        time.sleep(0.0002)
procs = [multiprocessing.Process(target=spin) for _ in range(n_workers)]
for p in procs: p.start()
open("/tmp/tkv_cpu_stress_pids", "w").write(" ".join(str(p.pid) for p in procs))
time.sleep(600)
' &
    STRESS_LAUNCHER=$!
    trap '[[ -f /tmp/tkv_cpu_stress_pids ]] && kill -9 $(cat /tmp/tkv_cpu_stress_pids) 2>/dev/null || true; rm -f /tmp/tkv_cpu_stress_pids; kill -9 "$STRESS_LAUNCHER" 2>/dev/null || true' EXIT
    sleep 2

    ./build/bin/fig8_multistream_e2e_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" --links 2 --link-offset 0 \
        --spdk-workers 1 --spdk-cores "$SPDK_CORE" --lru-core "$LRU_CORE" --active-sm 0 \
        --label "1GPU_80pctCPU" --keys 19200 --misses 1350 --gap-us 1500 --a2a-us 100 --warmup 15 --samples 50 | tee -a "$OUT7B"

    ./build/bin/fig8_multistream_e2e_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" --links 2 --link-offset 0 \
        --spdk-workers 1 --spdk-cores "$SPDK_CORE" --lru-core "$LRU_CORE" --active-sm 0 \
        --label "2GPU_80pctCPU_G4" --keys 19200 --misses 1350 --gap-us 1500 --a2a-us 100 --warmup 15 --samples 50 > /tmp/tkv_mg80_g0.csv &
    P0=$!
    ./build/bin/fig8_multistream_e2e_bench --sock "$SOCK" --gpu "$GPU2" --numa "$NUMA" --links 2 --link-offset 2 \
        --spdk-workers 1 --spdk-cores "$SPDK_CORE2" --lru-core "$LRU_CORE2" --active-sm 0 \
        --label "2GPU_80pctCPU_G5" --keys 19200 --misses 1350 --gap-us 1500 --a2a-us 100 --warmup 15 --samples 50 > /tmp/tkv_mg80_g1.csv &
    P1=$!
    wait "$P0" "$P1"
    cat /tmp/tkv_mg80_g0.csv /tmp/tkv_mg80_g1.csv | tee -a "$OUT7B"

    [[ -f /tmp/tkv_cpu_stress_pids ]] && kill -9 $(cat /tmp/tkv_cpu_stress_pids) 2>/dev/null || true
    rm -f /tmp/tkv_cpu_stress_pids /tmp/tkv_mg*.csv
    kill -9 "$STRESS_LAUNCHER" 2>/dev/null || true
    trap - EXIT
fi

# ------------------------------------------------------------------------------------------------
# 5. Factorized Ablations, Interference Audit & Two-Stage Finish Collapse (Figures 11 & 12b)
# ------------------------------------------------------------------------------------------------
if [[ $RUN_ABL -eq 1 ]]; then
    echo "=== [Fig. 11] Factorized Mechanism Attribution & 128 MiB Active-Compute Interference Audit ==="
    OUT6="$OUT_DIR/fig8_ablation_2x2.csv"
    rm -f "$OUT6"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --ablation-2x2 \
        --label "Ablation_Fig8_Timer_a2a100" --keys 19200 --misses 1350 \
        --gap-us 1500 --a2a-us 100 --warmup 15 --samples 60 --header | tee "$OUT6"
    ./build/bin/fig8_multistream_e2e_bench --sock "$SOCK" --gpu "$GPU" --numa "$NUMA" --links 4 \
        --spdk-workers 1 --spdk-cores "$SPDK_CORES" --lru-core "$LRU_CORE" --active-sm 1 --ablation-2x2 \
        --label "Ablation_Fig8_ActiveSM128M_a2a100" --keys 19200 --misses 1350 \
        --gap-us 1500 --a2a-us 100 --warmup 15 --samples 60 | tee -a "$OUT6"
    ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --ablation-2x2 \
        --label "Ablation_Fig8_TightSel_a2a100" --keys 19200 --misses 1350 \
        --gap-us 1500 --a2a-us 100 --l2-moe-us 900 --indexer-us 900 --align-issue-l1 0 --warmup 15 --samples 60 | tee -a "$OUT6"

    echo "=== [Fig. 12(b)] Local Compute-Window Sweep (0 -> 1.8 ms, Two-Stage Finish Collapse) ==="
    OUT5="$OUT_DIR/fig8_window_sweep.csv"
    rm -f "$OUT5"; first=1
    for spec in "0:0" "200:16" "400:32" "600:48" "1000:80" "1200:90" "1500:100" "1800:120"; do
        IFS=: read -r g a <<< "$spec"
        hdr=(); [[ $first -eq 1 ]] && hdr=(--header) && first=0
        ./build/bin/fig8_multistream_e2e_bench "${COMMON[@]}" --label "Win_${g}_a2a_${a}" \
            --keys 19200 --misses 1350 --gap-us "$g" --a2a-us "$a" --warmup 15 --samples 60 "${hdr[@]}" | tee -a "$OUT5"
    done
fi

# ------------------------------------------------------------------------------------------------
# 6. Pluggable Host Cache Policy: SGLang RadixTree on Public Production Traces (Figure 13)
# ------------------------------------------------------------------------------------------------
if [[ $RUN_RADIX -eq 1 ]]; then
    echo "=== [Fig. 13] SGLang RadixTree vs. Flat LRU on Public Mooncake/Kimi & Qwen-Bailian Traces ==="
    if [[ ! -f "$REPO_ROOT/traces/conversation_trace.jsonl" ]]; then
        ./scripts/download_public_traces.sh "$REPO_ROOT/traces"
    fi
    ./build/bin/fig8_radix_nvme_bench --sock "$SOCK" --gpu "$GPU" \
        --spdk-core "$SPDK_CORE" --lru-core "$LRU_CORE" --numa "$NUMA" \
        --trace-dir "$REPO_ROOT/traces" --steps 96 --gap-us 1500 --a2a-us 100 \
        | tee "$OUT_DIR/fig8_public_traces_radix_nvme.csv"

    if python3 -c "import sglang" >/dev/null 2>&1; then
        python3 ./scripts/run_sglang_radix_exp.py ./build/bin/libradix_sglang_bridge.so
    fi
fi

# ------------------------------------------------------------------------------------------------
# 7. Audit All Paper Metrics & Render All Performance Figures
# ------------------------------------------------------------------------------------------------
echo "=== [Step 7] Auditing all reproduced CSVs and generating paper figures ==="
python3 ./scripts/plot_paper_figures.py --results-dir "$OUT_DIR" --out-dir "$PLOT_DIR"
echo "=== Reproduction complete! CSVs in $OUT_DIR | Figures in $PLOT_DIR ==="
