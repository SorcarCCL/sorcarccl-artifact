def rank1_update_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size
    BETA = 0.4
    BETA_FACTOR = BETA / (1.0 + BETA)
    N = 16384
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    idx = torch.arange(N, device=x.device, dtype=torch.long)
    v = (1 - 2 * (idx % 2)).to(x.dtype)
    
    # Iteration 1
    vs_mean = (v * s).mean()
    buf = s + BETA * vs_mean * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    acc = acc / W
    vacc_mean = (v * acc).mean()
    s = acc - BETA_FACTOR * vacc_mean * v
    
    # Iteration 2
    vs_mean = (v * s).mean()
    buf = s + BETA * vs_mean * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    acc = acc / W
    vacc_mean = (v * acc).mean()
    s = acc - BETA_FACTOR * vacc_mean * v
    
    # Iteration 3
    vs_mean = (v * s).mean()
    buf = s + BETA * vs_mean * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    acc = acc / W
    vacc_mean = (v * acc).mean()
    s = acc - BETA_FACTOR * vacc_mean * v
    
    # Iteration 4
    vs_mean = (v * s).mean()
    buf = s + BETA * vs_mean * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    acc = acc / W
    vacc_mean = (v * acc).mean()
    s = acc - BETA_FACTOR * vacc_mean * v
    
    # Iteration 5
    vs_mean = (v * s).mean()
    buf = s + BETA * vs_mean * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    acc = acc / W
    vacc_mean = (v * acc).mean()
    s = acc - BETA_FACTOR * vacc_mean * v
    
    # Iteration 6
    vs_mean = (v * s).mean()
    buf = s + BETA * vs_mean * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    acc = acc / W
    s = acc
    
    return s