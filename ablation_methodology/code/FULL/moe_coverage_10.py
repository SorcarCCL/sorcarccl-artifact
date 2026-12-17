
def moe_coverage_10_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    L = 3
    OFF = 2
    
    # Compute overlap counts
    c = [0] * B
    for r in range(world_size):
        st = (r + OFF) % B
        for j in range(L):
            c[(st + j) % B] += 1
    
    # Rank's window blocks  
    start = (rank + OFF) % B
    
    # Create mask
    mask = torch.zeros_like(x)
    for j in range(L):
        b = (start + j) % B
        mask[b*S:(b+1)*S] = 1.0
    
    # Initial all_reduce and apply mask
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s
