def rank1_update_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    BETA = 0.35
    N = 16384
    BETA_COEF = BETA / (1.0 + BETA)
    
    # Compute alternating pattern once
    idx = torch.arange(N, device=x.device)
    v = (1 - 2 * (idx % 2)).to(x.dtype)
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Single iteration without correction
    vs = v * s
    buf = s + BETA * v * vs.mean()
    s = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    
    return s