def block_norm_5_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 256
    B = 8
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    s_blocks = s.view(B, S)
    
    # 6 full iterations
    for _ in range(6):
        f_tensor = 1.0 + s_blocks.mean(dim=1).abs()
        buf_blocks = s_blocks * f_tensor.unsqueeze(1)
        acc = xm.all_reduce(xm.REDUCE_SUM, buf_blocks.view(-1))
        s_blocks = acc.view(B, S) / (world_size * f_tensor.unsqueeze(1))
    
    # Final iteration
    f_tensor = 1.0 + s_blocks.mean(dim=1).abs()
    buf = (s_blocks * f_tensor.unsqueeze(1)).view(-1)
    acc = xm.all_reduce(xm.REDUCE_SUM, buf)
    
    return acc / world_size