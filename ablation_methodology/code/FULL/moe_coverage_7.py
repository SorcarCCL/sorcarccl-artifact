
def moe_coverage_7_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    B = 8
    W = world_size
    L = 2
    OFF = 2
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # This rank's window blocks
    start = (rank + OFF) % B
    b0 = start
    b1 = (start + 1) % B
    
    # Mask and all_reduce once
    buf = torch.zeros_like(s)
    # Check if blocks are consecutive (no wrap-around)
    if b1 == b0 + 1:
        # Copy both blocks in one slice
        buf[b0*S:(b1+1)*S] = s[b0*S:(b1+1)*S]
    else:
        # Wrap-around case: copy separately
        buf[b0*S:(b0+1)*S] = s[b0*S:(b0+1)*S]
        buf[b1*S:(b1+1)*S] = s[b1*S:(b1+1)*S]
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
