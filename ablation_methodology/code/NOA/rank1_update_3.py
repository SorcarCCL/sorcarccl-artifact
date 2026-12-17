def rank1_update_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    BETA = 0.35
    BETA_R = BETA / (1.0 + BETA)
    N = 16384
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    v = (1 - 2 * (torch.arange(N) % 2)).to(s.dtype)
    beta_v = BETA * v
    beta_r_v = BETA_R * v
    
    # Iteration 1
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) / W
    s = acc - beta_r_v * (v * acc).mean()
    
    # Iteration 2
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) / W
    s = acc - beta_r_v * (v * acc).mean()
    
    # Iteration 3
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) / W
    s = acc - beta_r_v * (v * acc).mean()
    
    # Iteration 4
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) / W
    s = acc - beta_r_v * (v * acc).mean()
    
    # Iteration 5
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) / W
    s = acc - beta_r_v * (v * acc).mean()
    
    # Iteration 6
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) / W
    s = acc - beta_r_v * (v * acc).mean()
    
    # Final iteration
    s = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) / W
    
    return s