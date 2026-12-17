
def rank1_update_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    BETA = 0.35
    BETA_RATIO = BETA / (1.0 + BETA)
    
    # Create alternating vector
    v = (1 - 2 * (torch.arange(16384, device=x.device) % 2)).to(x.dtype)
    BETA_v = BETA * v
    BETA_RATIO_v = BETA_RATIO * v
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 6 full iterations
    for _ in range(6):
        acc = xm.all_reduce(xm.REDUCE_SUM, s + BETA_v * (v * s).mean()) / world_size
        s = acc - BETA_RATIO_v * (v * acc).mean()
    
    # Final iteration without correction
    return xm.all_reduce(xm.REDUCE_SUM, s + BETA_v * (v * s).mean()) / world_size
