def rank1_update_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size; BETA = 0.3; N = 16384
    alpha = BETA / (1.0 + BETA)
    inv_W = 1.0 / W
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    idx = torch.arange(N)
    v = (1 - 2 * (idx % 2)).to(s.dtype)
    beta_v = BETA * v
    alpha_v = alpha * v
    
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) * inv_W
    s = acc - alpha_v * (v * acc).mean()
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) * inv_W
    s = acc - alpha_v * (v * acc).mean()
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) * inv_W
    s = acc - alpha_v * (v * acc).mean()
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) * inv_W
    s = acc - alpha_v * (v * acc).mean()
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) * inv_W
    s = acc - alpha_v * (v * acc).mean()
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) * inv_W
    s = acc - alpha_v * (v * acc).mean()
    acc = xm.all_reduce(xm.REDUCE_SUM, s + beta_v * (v * s).mean()) * inv_W
    return acc
