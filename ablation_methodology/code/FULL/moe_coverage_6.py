
def moe_coverage_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 8; W = world_size; L = 3; OFF = 2
    
    # Compute overlap counts per block
    c = [0]*B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(L):
            c[(st + j) % B] += 1
    
    # Create divisor tensor once
    div_tensor = torch.ones_like(x)
    for b in range(B):
        if c[b] > 0:
            div_tensor[b*S:(b+1)*S] = float(c[b])
    
    # Initial all-reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Create mask once (1 for blocks in this rank's window, 0 otherwise)
    mask = torch.zeros_like(x)
    start = (rank + OFF) % B
    for j in range(L):
        b = (start + j) % B
        mask[b*S:(b+1)*S] = 1.0
    
    # 6 iterations with averaging
    for _ in range(6):
        buf = s * mask
        acc = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = acc / div_tensor
    
    # Final iteration without division
    buf = s * mask
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
