
def block_rotation_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048; W = world_size
    SIG = [3, 2, 1, 0, 5, 4]
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute accumulation factors
    A = [0.0]*6
    for r in range(W):
        w = 0.45 + 0.02*(r % 4)
        st = (r + 1) % 6
        for j in range(5):
            A[(st + 1*j) % 6] += w
    
    # Precompute keep set and weight
    start = (rank + 1) % 6
    keep = set((start + 1*j) % 6 for j in range(5))
    w = 0.45 + 0.02*(rank % 4)
    
    # Just final iteration (no remap)
    buf = torch.zeros_like(s)
    for b in range(6):
        if b in keep:
            jb = SIG[b]
            buf[b*S:(b+1)*S] = w * s[jb*S:(jb+1)*S]
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    return s
