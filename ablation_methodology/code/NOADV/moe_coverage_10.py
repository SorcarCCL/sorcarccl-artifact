
def moe_coverage_10_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    L = 3
    OFF = 2
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute this rank's window
    start = (rank + OFF) % B
    
    # Create binary mask
    mask = torch.zeros_like(s)
    for j in range(L):
        b = (start + j) % B
        mask[b*S:(b+1)*S] = 1.0
    
    # Apply mask and all_reduce
    buf = s * mask
    result = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return result
