
def moe_coverage_11_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 9
    OFF = 2
    
    # Compute bucket counts
    c = [0] * B
    for r in range(world_size):
        start = (r + OFF) % B
        for j in range(3):
            c[(start + j) % B] += 1
    
    # Create scale factor tensor
    scale = torch.ones(B * S, dtype=x.dtype, device=x.device)
    for b in range(B):
        if c[b] > 0:
            scale[b*S:(b+1)*S] = 1.0 / c[b]
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute kept buckets
    start = (rank + OFF) % B
    keep = [(start + j) % B for j in range(3)]
    
    # Check if buckets are consecutive (no wraparound)
    if keep[0] < keep[1] < keep[2]:
        # Can copy in one operation
        start_idx = keep[0] * S
        end_idx = (keep[2] + 1) * S
        
        # Main loop - 6 iterations with normalization
        for _ in range(6):
            buf = torch.zeros_like(s)
            buf[start_idx:end_idx] = s[start_idx:end_idx]
            
            acc = xm.all_reduce(xm.REDUCE_SUM, buf)
            s = acc * scale
        
        # Final iteration without normalization
        buf = torch.zeros_like(s)
        buf[start_idx:end_idx] = s[start_idx:end_idx]
        s = xm.all_reduce(xm.REDUCE_SUM, buf)
    else:
        # Wraparound case - copy individually
        # Main loop - 6 iterations with normalization
        for _ in range(6):
            buf = torch.zeros_like(s)
            for b in keep:
                buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
            
            acc = xm.all_reduce(xm.REDUCE_SUM, buf)
            s = acc * scale
        
        # Final iteration without normalization
        buf = torch.zeros_like(s)
        for b in keep:
            buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
        s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
