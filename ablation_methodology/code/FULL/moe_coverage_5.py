
def moe_coverage_5_fn(x, rank, world_size, num_devices, cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 9
    W = world_size
    L = 3
    OFF = 2
    STR = 1
    
    # Compute overlap counts for each block
    c = [0] * B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(L):
            c[(st + STR * j) % B] += 1
    
    # Build normalization tensor
    norm_vals = []
    for b in range(B):
        val = 1.0 / c[b] if c[b] > 0 else 1.0
        norm_vals.extend([val] * S)
    norm = torch.tensor(norm_vals, device=x.device, dtype=x.dtype)
    
    # Compute this rank's window blocks
    start = (rank + OFF) % B
    keep = sorted([(start + STR * j) % B for j in range(L)])
    
    # Check if blocks are contiguous
    if len(keep) == L and keep[-1] - keep[0] == L - 1:
        # Contiguous blocks - can copy in one operation
        start_block = keep[0]
        
        # Initial all-reduce
        s = xm.all_reduce(xm.REDUCE_SUM, x)
        
        # 6 iterations of mask-reduce-normalize
        for _ in range(6):
            buf = torch.zeros_like(s)
            buf[start_block*S:(start_block+L)*S] = s[start_block*S:(start_block+L)*S]
            acc = xm.all_reduce(xm.REDUCE_SUM, buf)
            s = acc * norm
        
        # Final iteration without normalization
        buf = torch.zeros_like(s)
        buf[start_block*S:(start_block+L)*S] = s[start_block*S:(start_block+L)*S]
        s = xm.all_reduce(xm.REDUCE_SUM, buf)
    else:
        # Non-contiguous blocks - copy individually
        # Initial all-reduce
        s = xm.all_reduce(xm.REDUCE_SUM, x)
        
        # 6 iterations of mask-reduce-normalize
        for _ in range(6):
            buf = torch.zeros_like(s)
            for b in keep:
                buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
            acc = xm.all_reduce(xm.REDUCE_SUM, buf)
            s = acc * norm
        
        # Final iteration without normalization
        buf = torch.zeros_like(s)
        for b in keep:
            buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]
        s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
