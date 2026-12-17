def moe_coverage_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 12
    L = 5
    OFF = 2
    
    # Compute starting bucket for this rank
    start = (rank + OFF) % B
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create mask with contiguous ranges
    mask = torch.zeros_like(s)
    if start + L <= B:
        mask[start*S:(start+L)*S] = 1.0
    else:
        mask[start*S:] = 1.0
        mask[:(start+L-B)*S] = 1.0
    
    # Final masked all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s