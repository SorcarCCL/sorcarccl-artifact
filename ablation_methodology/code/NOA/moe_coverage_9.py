
def moe_coverage_9_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 5
    
    # Compute counts
    c = [0] * B
    for r in range(world_size):
        st = r % B
        c[st] += 1
        c[(st + 1) % B] += 1
    
    # Determine which blocks this rank keeps
    b1 = rank % B
    b2 = (b1 + 1) % B
    
    # Create normalization factor blocks
    norm_blocks = []
    for b in range(B):
        block = torch.full((S,), 1.0 / c[b], device=x.device, dtype=x.dtype)
        norm_blocks.append(block)
    norm_factors = torch.cat(norm_blocks, dim=0)
    
    # Initial all_reduce
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # 6 iterations with normalization
    for _ in range(6):
        buf = torch.zeros_like(s)
        buf[b1*S:(b1+1)*S] = s[b1*S:(b1+1)*S]
        buf[b2*S:(b2+1)*S] = s[b2*S:(b2+1)*S]
        s = xm.all_reduce(xm.REDUCE_SUM, buf)
        s = s * norm_factors
    
    # Last iteration without normalization
    buf = torch.zeros_like(s)
    buf[b1*S:(b1+1)*S] = s[b1*S:(b1+1)*S]
    buf[b2*S:(b2+1)*S] = s[b2*S:(b2+1)*S]
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
