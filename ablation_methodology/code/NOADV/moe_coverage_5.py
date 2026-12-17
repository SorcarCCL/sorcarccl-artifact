def moe_coverage_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256; B = 9; W = world_size; L = 3; OFF = 2; STR = 1
    
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Compute overlap counts
    c = [0]*B
    for r in range(W):
        st = (r + OFF) % B
        for j in range(L):
            c[(st + STR*j) % B] += 1
    
    # Build normalization tensor once
    norm_vec = torch.zeros(B*S, device=x.device, dtype=x.dtype)
    for i in range(B):
        if c[i] > 0:
            norm_vec[i*S:(i+1)*S] = 1.0 / c[i]
        else:
            norm_vec[i*S:(i+1)*S] = 0.0
    
    # This rank's blocks
    start = (rank + OFF) % B
    b0 = start
    b1 = (start + STR) % B
    b2 = (start + STR*2) % B
    
    # 1 round with normalization
    buf = torch.zeros_like(s)
    buf[b0*S:(b0+1)*S] = s[b0*S:(b0+1)*S]
    buf[b1*S:(b1+1)*S] = s[b1*S:(b1+1)*S]
    buf[b2*S:(b2+1)*S] = s[b2*S:(b2+1)*S]
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    s = acc * norm_vec
    
    # Final round without normalization
    buf = torch.zeros_like(s)
    buf[b0*S:(b0+1)*S] = s[b0*S:(b0+1)*S]
    buf[b1*S:(b1+1)*S] = s[b1*S:(b1+1)*S]
    buf[b2*S:(b2+1)*S] = s[b2*S:(b2+1)*S]
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s