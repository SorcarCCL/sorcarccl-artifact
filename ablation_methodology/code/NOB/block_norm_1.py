
def block_norm_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 8
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    # Vectorize the iterations
    for _ in range(6):
        means = s.mean(dim=1, keepdim=True)
        factors = 1.0 + torch.clamp(means, min=0.0)
        buf = (s * factors).view(-1)
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc.view(B, S) / (world_size * factors)
    
    # Final iteration (different normalization)
    means = s.mean(dim=1, keepdim=True)
    factors = 1.0 + torch.clamp(means, min=0.0)
    buf = (s * factors).view(-1)
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return acc / world_size
