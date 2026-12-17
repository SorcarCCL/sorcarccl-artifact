
def moe_coverage_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 12
    OFF = 2
    L = 5
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Pre-compute which buckets this rank keeps
    start = (rank + OFF) % B
    keep_set = set((start + 1*j) % B for j in range(L))
    
    # Create mask values
    mask_vals = [1.0 if b in keep_set else 0.0 for b in range(B)]
    
    # Build mask tensor
    mask = torch.cat([torch.full((S,), mask_vals[b], device=x.device, dtype=x.dtype) for b in range(B)], dim=0)
    
    # Single iteration without normalization
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s
