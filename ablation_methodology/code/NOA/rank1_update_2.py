
def rank1_update_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    BETA = 0.3
    BETA_RATIO = BETA / (1.0 + BETA)
    N = 16384
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create alternating pattern
    idx = torch.arange(N, device=x.device, dtype=torch.long)
    v = (1 - 2 * (idx % 2)).to(x.dtype)
    
    # Precompute for reuse
    beta_v = BETA * v
    beta_ratio_v = BETA_RATIO * v
    
    # 6 full iterations
    for _ in range(6):
        vs_mean = (v * s).mean()
        acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * vs_mean) / W
        s = acc - beta_ratio_v * (v * acc).mean()
    
    # Final iteration
    s = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) / W
    
    return s
