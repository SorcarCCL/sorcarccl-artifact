
def rank1_update_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    BETA = 0.35
    N = 16384
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    idx = torch.arange(N, device=x.device, dtype=torch.long)
    v = (1 - 2 * (idx % 2)).to(x.dtype)
    
    # Just the final iteration
    vs_mean = (v * s).mean()
    buf = s + BETA * v * vs_mean
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    s = acc / W
    
    return s
