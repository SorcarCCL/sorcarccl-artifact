
def moe_coverage_9_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; W = world_size; B = 5; OFF = 0
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute which blocks each rank keeps
    start = (rank + OFF) % B
    keep = set((start + 1*j) % B for j in range(2))
    
    # Build mask tensor
    mask = torch.zeros_like(s)
    for b in range(B):
        if b in keep:
            mask[b*S:(b+1)*S] = 1.0
    
    # Apply mask and all-reduce
    buf = s * mask
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
