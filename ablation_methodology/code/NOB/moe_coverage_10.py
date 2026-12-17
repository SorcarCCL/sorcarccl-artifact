
def moe_coverage_10_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 8; W = world_size; L = 3; OFF = 2
    
    # Pre-compute overlap counts
    c_list = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(L):
            c_list[(st + j) % B] += 1
    
    # Build mask blocks
    start = (rank + OFF) % B
    keep_set = set((start + j) % B for j in range(L))
    
    # Build mask using torch operations
    mask_blocks = []
    div_blocks = []
    for b in range(B):
        m_val = 1.0 if b in keep_set else 0.0
        d_val = 1.0 / c_list[b] if c_list[b] > 0 else 1.0
        mask_blocks.append(torch.full((S,), m_val, dtype=x.dtype, device=x.device))
        div_blocks.append(torch.full((S,), d_val, dtype=x.dtype, device=x.device))
    
    mask = torch.cat(mask_blocks)
    div_factors = torch.cat(div_blocks)
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 4 iterations with division
    for _ in range(4):
        s = xm.all_reduce(xm.REDUCE_SUM, s * mask) * div_factors
    
    # Last iteration without division
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s
