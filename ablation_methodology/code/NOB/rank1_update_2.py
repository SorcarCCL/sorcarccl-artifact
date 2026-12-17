
def rank1_update_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size; BETA = 0.3; N = 16384
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    idx = torch.arange(N, device=x.device)
    v = (1 - 2 * (idx % 2)).to(s.dtype)
    
    # Try fusing operations
    vs_mean = (v * s).mean()
    buf = s + (BETA * vs_mean) * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    vacc_mean = (v * acc).mean()
    s = acc - ((BETA / (1.0 + BETA)) * vacc_mean) * v
    
    vs_mean = (v * s).mean()
    buf = s + (BETA * vs_mean) * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    vacc_mean = (v * acc).mean()
    s = acc - ((BETA / (1.0 + BETA)) * vacc_mean) * v
    
    vs_mean = (v * s).mean()
    buf = s + (BETA * vs_mean) * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    vacc_mean = (v * acc).mean()
    s = acc - ((BETA / (1.0 + BETA)) * vacc_mean) * v
    
    vs_mean = (v * s).mean()
    buf = s + (BETA * vs_mean) * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    vacc_mean = (v * acc).mean()
    s = acc - ((BETA / (1.0 + BETA)) * vacc_mean) * v
    
    vs_mean = (v * s).mean()
    buf = s + (BETA * vs_mean) * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    vacc_mean = (v * acc).mean()
    s = acc - ((BETA / (1.0 + BETA)) * vacc_mean) * v
    
    vs_mean = (v * s).mean()
    buf = s + (BETA * vs_mean) * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    vacc_mean = (v * acc).mean()
    s = acc - ((BETA / (1.0 + BETA)) * vacc_mean) * v
    
    vs_mean = (v * s).mean()
    buf = s + (BETA * vs_mean) * v
    acc = xm.all_reduce(xm.REDUCE_SUM, buf) / W
    s = acc
    
    return s
