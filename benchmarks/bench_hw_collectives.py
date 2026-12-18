import os, sys, time, ctypes, subprocess, multiprocessing as mp
import torch

def measure_hbm_and_p2p():
    print("=== 1. GPU HBM2e BANDWIDTH (256 MiB D2D copy) ===", flush=True)
    for d in range(4):
        torch.cuda.set_device(d)
        a = torch.empty(64 * 1024 * 1024, dtype=torch.float32, device=f"cuda:{d}")
        b = torch.empty_like(a)
        for _ in range(5): b.copy_(a)
        torch.cuda.synchronize(d)
        t0 = time.perf_counter()
        iters = 40
        for _ in range(iters): b.copy_(a)
        torch.cuda.synchronize(d)
        dt = (time.perf_counter() - t0) / iters
        bw = (2 * a.nbytes) / dt / 1e9
        print(f"  GPU{d} ({torch.cuda.get_device_name(d)}): {bw:.1f} GB/s ({dt*1e3:.3f} ms)", flush=True)
        del a, b

    print("\n=== 2. HOST <-> GPU H2D/D2H BANDWIDTH (NUMA 0 vs NUMA 1 pinned, 64 MiB) ===", flush=True)
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    for node in (0, 1):
        mask = ctypes.c_ulong(1 << node)
        libc.syscall(ctypes.c_long(238), ctypes.c_int(2), ctypes.byref(mask), ctypes.c_ulong(64)) # MPOL_BIND
        torch.cuda.set_device(0)
        h = torch.empty(16 * 1024 * 1024, dtype=torch.float32, pin_memory=True)
        h.fill_(1.0)
        g = torch.empty_like(h, device="cuda:0")
        for _ in range(5): g.copy_(h, non_blocking=True)
        torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        iters = 30
        for _ in range(iters): g.copy_(h, non_blocking=True)
        torch.cuda.synchronize(0)
        h2d = h.nbytes / ((time.perf_counter() - t0) / iters) / 1e9
        t0 = time.perf_counter()
        for _ in range(iters): h.copy_(g, non_blocking=True)
        torch.cuda.synchronize(0)
        d2h = h.nbytes / ((time.perf_counter() - t0) / iters) / 1e9
        # Small random-like H2D latency (4 KiB)
        hs = torch.empty(1024, dtype=torch.float32, pin_memory=True)
        gs = torch.empty_like(hs, device="cuda:0")
        for _ in range(20): gs.copy_(hs)
        torch.cuda.synchronize(0)
        t0 = time.perf_counter()
        for _ in range(200): gs.copy_(hs); torch.cuda.synchronize(0)
        lat_us = (time.perf_counter() - t0) / 200 * 1e6
        print(f"  GPU0 (NUMA1) <-> Host NUMA{node}: H2D={h2d:.2f} GB/s, D2H={d2h:.2f} GB/s, 4KB sync lat={lat_us:.1f} us", flush=True)
        del h, g, hs, gs
    libc.syscall(ctypes.c_long(238), ctypes.c_int(0), ctypes.c_void_p(0), ctypes.c_ulong(0)) # MPOL_DEFAULT

    print("\n=== 3. PAIRWISE GPU P2P BANDWIDTH & LATENCY ===", flush=True)
    # Enable peer access explicitly via cudart
    from cuda.bindings import runtime as cudart
    for i in range(4):
        cudart.cudaSetDevice(i)
        for j in range(4):
            if i != j:
                cudart.cudaDeviceEnablePeerAccess(j, 0)

    for sz_mb, iters in [(16, 40), (0.48, 200)]:
        nbytes = int(sz_mb * 1024 * 1024)
        print(f"  -- Size = {sz_mb} MB ({nbytes} B) --", flush=True)
        bufs = [torch.empty(nbytes // 4, dtype=torch.float32, device=f"cuda:{d}") for d in range(4)]
        for i in range(4):
            for j in range(i + 1, 4):
                # Unidirectional i -> j
                torch.cuda.set_device(i)
                for _ in range(5): bufs[j].copy_(bufs[i], non_blocking=True)
                torch.cuda.synchronize(i); torch.cuda.synchronize(j)
                t0 = time.perf_counter()
                for _ in range(iters): bufs[j].copy_(bufs[i], non_blocking=True)
                torch.cuda.synchronize(i); torch.cuda.synchronize(j)
                dt_u = (time.perf_counter() - t0) / iters
                bw_u = nbytes / dt_u / 1e9
                # Bidirectional i <-> j
                s_i = torch.cuda.Stream(device=i); s_j = torch.cuda.Stream(device=j)
                b_i2 = torch.empty_like(bufs[i]); b_j2 = torch.empty_like(bufs[j])
                for _ in range(5):
                    with torch.cuda.stream(s_i): b_j2.copy_(bufs[i], non_blocking=True)
                    with torch.cuda.stream(s_j): b_i2.copy_(bufs[j], non_blocking=True)
                torch.cuda.synchronize(i); torch.cuda.synchronize(j)
                t0 = time.perf_counter()
                for _ in range(iters):
                    with torch.cuda.stream(s_i): b_j2.copy_(bufs[i], non_blocking=True)
                    with torch.cuda.stream(s_j): b_i2.copy_(bufs[j], non_blocking=True)
                torch.cuda.synchronize(i); torch.cuda.synchronize(j)
                dt_b = (time.perf_counter() - t0) / iters
                bw_b = (2 * nbytes) / dt_b / 1e9
                print(f"    GPU{i}<->GPU{j}: uni={bw_u:6.2f} GB/s ({dt_u*1e6:7.1f} us) | bidir_sum={bw_b:6.2f} GB/s ({bw_b/2:5.2f}/dir)", flush=True)
                del b_i2, b_j2
        del bufs

    print("\n=== 4. 4-GPU SIMULTANEOUS RING P2P BANDWIDTH (0->1->2->3->0, 16 MB) ===", flush=True)
    nbytes = 16 * 1024 * 1024
    src = [torch.empty(nbytes // 4, dtype=torch.float32, device=f"cuda:{d}") for d in range(4)]
    dst = [torch.empty(nbytes // 4, dtype=torch.float32, device=f"cuda:{d}") for d in range(4)]
    streams = [torch.cuda.Stream(device=d) for d in range(4)]
    for order_name, ring in [("0->1->2->3->0", [1,2,3,0]), ("0->2->1->3->0", [2,3,1,0])]:
        for _ in range(5):
            for d in range(4):
                with torch.cuda.stream(streams[d]):
                    dst[ring[d]].copy_(src[d], non_blocking=True)
        for d in range(4): torch.cuda.synchronize(d)
        t0 = time.perf_counter()
        iters = 40
        for _ in range(iters):
            for d in range(4):
                with torch.cuda.stream(streams[d]):
                    dst[ring[d]].copy_(src[d], non_blocking=True)
        for d in range(4): torch.cuda.synchronize(d)
        dt = (time.perf_counter() - t0) / iters
        per_gpu = nbytes / dt / 1e9
        print(f"  Ring {order_name}: per_gpu={per_gpu:.2f} GB/s | 4-GPU aggregate={4*per_gpu:.2f} GB/s ({dt*1e3:.3f} ms)", flush=True)

def _ar_worker(rank, world, mode, env_overrides, out_q):
    for k, v in env_overrides.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    import torch
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29567", rank=rank, world_size=world, device_id=torch.device(f"cuda:{rank}"))
    group = dist.new_group(list(range(world)), backend="nccl")
    hidden = 5120
    rows_list = [1, 2, 6, 12, 24, 48, 96, 192, 3072]

    res = {}
    if mode.startswith("nccl"):
        for M in rows_list:
            x = torch.ones((M, hidden), dtype=torch.bfloat16, device=f"cuda:{rank}")
            # Capture in CUDA graph for decode sizes to measure real graph-replay latency!
            if M <= 192:
                s = torch.cuda.Stream(device=rank)
                with torch.cuda.stream(s):
                    for _ in range(5):
                        dist.all_reduce(x, group=group)
                torch.cuda.synchronize(rank)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=s):
                    for _ in range(20):
                        dist.all_reduce(x, group=group)
                torch.cuda.synchronize(rank)
                dist.barrier()
                for _ in range(5): g.replay()
                torch.cuda.synchronize(rank)
                dist.barrier()
                t0 = time.perf_counter()
                reps = 20
                for _ in range(reps): g.replay()
                torch.cuda.synchronize(rank)
                dt_us = (time.perf_counter() - t0) / (reps * 20) * 1e6
                del g
            else:
                for _ in range(5): dist.all_reduce(x, group=group)
                torch.cuda.synchronize(rank); dist.barrier()
                t0 = time.perf_counter()
                reps = 20
                for _ in range(reps): dist.all_reduce(x, group=group)
                torch.cuda.synchronize(rank)
                dt_us = (time.perf_counter() - t0) / reps * 1e6
            res[M] = round(dt_us, 1)
            del x
    elif mode.startswith("cute_"):
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_reduce import AmpereAllReduce
        if mode == "cute_pcie":
            ar = AmpereAllReduce(group, hidden, torch.device(f"cuda:{rank}"), capacity=192, oneshot_capacity=0, ring_min_rows=40, use_recdouble_oneshot=False)
        elif mode == "cute_ring_all":
            ar = AmpereAllReduce(group, hidden, torch.device(f"cuda:{rank}"), capacity=192, oneshot_capacity=2, ring_min_rows=3, use_recdouble_oneshot=True)
        elif mode == "cute_twoshot":
            os.environ["VLLM_DSV41_AMPERE_AR_HDB"] = "0"
            ar = AmpereAllReduce(group, hidden, torch.device(f"cuda:{rank}"), capacity=192, oneshot_capacity=0, ring_min_rows=0, use_recdouble_oneshot=False)
        for M in [1, 2, 6, 12, 24, 48, 96, 192]:
            x = torch.ones((M, hidden), dtype=torch.bfloat16, device=f"cuda:{rank}")
            # Warmup
            for _ in range(5): _ = ar(x)
            torch.cuda.synchronize(rank); dist.barrier()
            # Capture 20 back-to-back calls in CUDA Graph
            s = torch.cuda.Stream(device=rank)
            with torch.cuda.stream(s):
                _ = ar(x)
            torch.cuda.synchronize(rank)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                for _ in range(20):
                    _ = ar(x)
            torch.cuda.synchronize(rank); dist.barrier()
            for _ in range(5): g.replay()
            torch.cuda.synchronize(rank); dist.barrier()
            t0 = time.perf_counter()
            reps = 20
            for _ in range(reps): g.replay()
            torch.cuda.synchronize(rank)
            dt_us = (time.perf_counter() - t0) / (reps * 20) * 1e6
            res[M] = round(dt_us, 1)
            del g, x
    if rank == 0:
        out_q.put(res)
    dist.destroy_process_group()

def run_ar_mode(mode, env_overrides):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_ar_worker, args=(r, 4, mode, env_overrides, q)) for r in range(4)]
    for p in procs: p.start()
    res = q.get(timeout=180)
    for p in procs: p.join(timeout=30)
    print(f"  {mode:20s}: " + " | ".join(f"M={m}:{v:6.1f}us" for m, v in res.items()), flush=True)
    # Also project 86 AllReduces/step in ms!
    proj = {m: round(res[m] * 86 / 1000.0, 2) for m in (6, 24, 48) if m in res}
    print(f"    -> 86x AR/step (ms): {proj}", flush=True)

if __name__ == "__main__":
    measure_hbm_and_p2p()
    print("\n=== 5. 4-GPU ALLREDUCE MICROBENCHMARK (H=5120 BF16, CUDA Graph replay, us/AR) ===", flush=True)
    configs = [
        ("cute_pcie", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": "Simple", "VLLM_DSV41_AMPERE_AR_HDB": "1"}),
        ("cute_ring_all", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": "Simple", "VLLM_DSV41_AMPERE_AR_HDB": "0"}),
        ("cute_twoshot", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": "Simple", "VLLM_DSV41_AMPERE_AR_HDB": "0"}),
        ("nccl_p2p_auto", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": None, "NCCL_P2P_DISABLE": "0"}),
        ("nccl_p2p_simple", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": "Simple", "NCCL_P2P_DISABLE": "0"}),
        ("nccl_p2p_ll", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": "LL", "NCCL_P2P_DISABLE": "0"}),
        ("nccl_p2p_ll128", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": "LL128", "NCCL_P2P_DISABLE": "0"}),
        ("nccl_shm_auto", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": None, "NCCL_P2P_DISABLE": "1"}),
        ("nccl_shm_ll", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": "LL", "NCCL_P2P_DISABLE": "1"}),
        ("nccl_shm_simple", {"NCCL_IB_DISABLE": "1", "NCCL_PROTO": "Simple", "NCCL_P2P_DISABLE": "1"}),
    ]
    for name, env in configs:
        try:
            run_ar_mode(name, env)
        except Exception as e:
            print(f"  {name}: FAILED: {e}", flush=True)
