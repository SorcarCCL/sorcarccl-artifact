
def grad_clip_8_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    scale = 1.0 / (world_size * (1 + 3 * s.abs().mean()))
    return xm.all_reduce(xm.REDUCE_SUM, s * scale)
