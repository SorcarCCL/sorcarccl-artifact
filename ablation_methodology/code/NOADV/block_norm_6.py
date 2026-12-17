def block_norm_6_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 512
    B = 8
    s = xm.all_reduce(xm.REDUCE_SUM, x).view(B, S)
    
    for _ in range(6):
        f = 1.0 + s.abs().mean(dim=1, keepdim=True)
        buf = s * f
        s = xm.all_reduce(xm.REDUCE_SUM, buf.view(-1)).view(B, S) / (world_size * f)
    
    # Final iteration
    f = 1.0 + s.abs().mean(dim=1, keepdim=True)
    buf = s * f
    acc = xm.all_reduce(xm.REDUCE_SUM, buf.view(-1))
    return acc / world_size