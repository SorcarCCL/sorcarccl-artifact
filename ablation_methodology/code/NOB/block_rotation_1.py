
def block_rotation_1_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    SIG = [3, 2, 1, 0, 5, 4]
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    
    # Precompute A
    A = [0.0] * 6
    for r in range(world_size):
        w = 0.45 + 0.02 * (r % 4)
        st = (r + 1) % 6
        for j in range(5):
            A[(st + j) % 6] += w
    
    # Rank parameters
    w_r = 0.45 + 0.02 * (rank % 4)
    st_r = (rank + 1) % 6
    keep_list = [(st_r + j) % 6 for j in range(5)]
    
    # Do 1 iteration
    buf = torch.zeros_like(s)
    for b in keep_list:
        jb = SIG[b]
        buf[b*S:(b+1)*S] = w_r * s[jb*S:(jb+1)*S]
    
    s = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return s
