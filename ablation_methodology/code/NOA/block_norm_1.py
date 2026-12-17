
def block_norm_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    
    # Work with 2D tensors throughout
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    # Process 6 iterations with full normalization
    for _ in range(6):
        means = s.mean(dim=1, keepdim=True)
        factors = 1.0 + means * (means > 0).to(means.dtype)
        
        buf = (s * factors).view(-1)
        acc = xm.all_reduce(xm.REDUCE_SUM, buf).view(B, S)
        s = acc / (world_size * factors)
    
    # Final iteration
    means = s.mean(dim=1, keepdim=True)
    factors = 1.0 + means * (means > 0).to(means.dtype)
    buf = (s * factors).view(-1)
    result = xm.all_reduce(xm.REDUCE_SUM, buf) / world_size
    
    return result
