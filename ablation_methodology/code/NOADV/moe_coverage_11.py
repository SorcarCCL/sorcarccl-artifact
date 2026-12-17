
def moe_coverage_11_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 9
    OFF = 2
    
    # Compute keep set
    start = (rank + OFF) % B
    keep = set((start + j) % B for j in range(3))
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create mask tensor
    mask = torch.zeros_like(s)
    for b in keep:
        mask[b*S:(b+1)*S] = 1.0
    
    # Apply mask and all_reduce
    buf = s * mask
    result = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return result
