
def rank1_update_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    W = world_size; BETA = 0.4; N = 16384
    
    # Use reduce_scatter instead of all_reduce
    shard = xm.reduce_scatter(xm.REDUCE_SUM, x, scale=1.0, scatter_dim=0, shard_count=W)
    
    # Gather back to all ranks
    s = xm.all_gather(shard.unsqueeze(0), dim=0).view(-1)
    
    idx = torch.arange(N, device=x.device)
    v = (1 - 2 * (idx % 2)).to(s.dtype)
    
    buf = s + BETA * v * (v * s).mean()
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    s = acc / W
    return s
