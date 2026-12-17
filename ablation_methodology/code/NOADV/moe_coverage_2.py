def moe_coverage_2_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 10
    OFF = 2
    
    # Determine which buckets this rank keeps
    start = (rank + OFF) % B
    keep = [(start + j) % B for j in range(5)]
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create mask for kept buckets
    mask = torch.zeros(B * S, device=x.device, dtype=x.dtype)
    for b in keep:
        mask[b*S:(b+1)*S] = 1.0
    
    # Apply mask and all-reduce
    buf = s * mask
    result = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return result