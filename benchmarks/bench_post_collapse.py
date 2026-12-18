import os, time, multiprocessing as mp
import torch

def _worker(rank, world, mode, out_q):
    os.environ["NCCL_IB_DISABLE"] = "1"
    if mode == "nccl_shm_prefill":
        os.environ["NCCL_P2P_DISABLE"] = "1"
        os.environ["NCCL_PROTO"] = "Simple"
    else:
        os.environ["NCCL_PROTO"] = "Simple"
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method="tcp://127.0.0.1:29568", rank=rank, world_size=world, device_id=torch.device(f"cuda:{rank}"))
    group = dist.new_group(list(range(world)), backend="nccl")
    hidden = 5120
    res = {}

    if mode in ("hdb_all", "oneshot_twoshot", "pcie_default", "ring_all"):
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_reduce import AmpereAllReduce
        if mode == "hdb_all":
            os.environ["VLLM_DSV41_AMPERE_AR_HDB"] = "1"
            os.environ["VLLM_DSV41_AMPERE_AR_HDB_MIN_ROWS"] = "10"
            ar = AmpereAllReduce(group, hidden, torch.device(f"cuda:{rank}"), capacity=192, oneshot_capacity=0, ring_min_rows=192, use_recdouble_oneshot=False)
        elif mode == "oneshot_twoshot":
            os.environ["VLLM_DSV41_AMPERE_AR_HDB"] = "0"
            ar = AmpereAllReduce(group, hidden, torch.device(f"cuda:{rank}"), capacity=192, oneshot_capacity=6, ring_min_rows=0, use_recdouble_oneshot=False)
        elif mode == "pcie_default":
            os.environ["VLLM_DSV41_AMPERE_AR_HDB"] = "1"
            ar = AmpereAllReduce(group, hidden, torch.device(f"cuda:{rank}"), capacity=192, oneshot_capacity=0, ring_min_rows=40, use_recdouble_oneshot=False)
        elif mode == "ring_all":
            os.environ["VLLM_DSV41_AMPERE_AR_HDB"] = "0"
            ar = AmpereAllReduce(group, hidden, torch.device(f"cuda:{rank}"), capacity=192, oneshot_capacity=2, ring_min_rows=3, use_recdouble_oneshot=True)

        # Test post_collapse (the REAL hot path called 80x/step!)
        for M in [1, 2, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192]:
            x = torch.ones((M, hidden), dtype=torch.bfloat16, device=f"cuda:{rank}")
            residual = torch.ones((M, 4, hidden), dtype=torch.bfloat16, device=f"cuda:{rank}")
            post_mix = torch.ones((M, 4), dtype=torch.float32, device=f"cuda:{rank}")
            comb_mix = torch.ones((M, 4, 4), dtype=torch.float32, device=f"cuda:{rank}")
            pre_mix = torch.ones((M, 4), dtype=torch.float32, device=f"cuda:{rank}")
            norm_w = torch.ones((hidden,), dtype=torch.bfloat16, device=f"cuda:{rank}")
            for _ in range(5):
                ar.post_collapse(x, residual, post_mix, comb_mix, pre_mix, norm_w, 1e-6)
            torch.cuda.synchronize(rank); dist.barrier()
            s = torch.cuda.Stream(device=rank)
            with torch.cuda.stream(s):
                ar.post_collapse(x, residual, post_mix, comb_mix, pre_mix, norm_w, 1e-6)
            torch.cuda.synchronize(rank)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=s):
                for _ in range(20):
                    ar.post_collapse(x, residual, post_mix, comb_mix, pre_mix, norm_w, 1e-6)
            torch.cuda.synchronize(rank); dist.barrier()
            for _ in range(5): g.replay()
            torch.cuda.synchronize(rank); dist.barrier()
            t0 = time.perf_counter()
            reps = 20
            for _ in range(reps): g.replay()
            torch.cuda.synchronize(rank)
            res[M] = round((time.perf_counter() - t0) / (reps * 20) * 1e6, 1)
            del g, x, residual, post_mix, comb_mix, pre_mix, norm_w
    elif mode in ("dma_ring_uni", "dma_ring_bidir"):
        from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.pcie_dma_ring import PcieDmaRing
        bidir = (mode == "dma_ring_bidir")
        ring = PcieDmaRing(group, torch.device(f"cuda:{rank}"), max_tokens=4096, hidden_size=hidden, bidir=bidir)
        for M in [1024, 2048, 3072, 4096]:
            x = torch.ones((M, hidden), dtype=torch.bfloat16, device=f"cuda:{rank}")
            for _ in range(3): ring.all_reduce_inplace(x)
            torch.cuda.synchronize(rank); dist.barrier()
            t0 = time.perf_counter()
            reps = 15
            for _ in range(reps): ring.all_reduce_inplace(x)
            torch.cuda.synchronize(rank)
            res[M] = round((time.perf_counter() - t0) / reps * 1e6, 1)
            del x
    elif mode == "nccl_shm_prefill":
        for M in [1024, 2048, 3072, 4096]:
            x = torch.ones((M, hidden), dtype=torch.bfloat16, device=f"cuda:{rank}")
            for _ in range(3): dist.all_reduce(x, group=group)
            torch.cuda.synchronize(rank); dist.barrier()
            t0 = time.perf_counter()
            reps = 15
            for _ in range(reps): dist.all_reduce(x, group=group)
            torch.cuda.synchronize(rank)
            res[M] = round((time.perf_counter() - t0) / reps * 1e6, 1)
            del x
    if rank == 0:
        out_q.put(res)
    dist.destroy_process_group()

def run(mode):
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [ctx.Process(target=_worker, args=(r, 4, mode, q)) for r in range(4)]
    for p in procs: p.start()
    res = q.get(timeout=180)
    for p in procs: p.join(timeout=30)
    print(f"  {mode:18s}: " + " | ".join(f"M={m}:{v:6.1f}us" for m, v in res.items()), flush=True)
    if 48 in res:
        proj = {m: round(res[m]*86/1000.0, 2) for m in (6, 12, 16, 24, 32, 48, 64, 96, 192) if m in res}
        print(f"    -> 86x post_collapse/step (ms): {proj}", flush=True)

if __name__ == "__main__":
    print("=== POST_COLLAPSE LAMPORT COMPARISON (us/call, 80x/step real hot path) ===", flush=True)
    for m in ("pcie_default", "oneshot_twoshot", "hdb_all", "ring_all"):
        try: run(m)
        except Exception as e: print(f"  {m}: FAILED {e}", flush=True)
    print("\n=== PREFILL ALLREDUCE COMPARISON (us/call) ===", flush=True)
    for m in ("dma_ring_uni", "dma_ring_bidir", "nccl_shm_prefill"):
        try: run(m)
        except Exception as e: print(f"  {m}: FAILED {e}", flush=True)
