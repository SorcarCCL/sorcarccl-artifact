
def grad_clip_9_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    # Try with just one all_reduce but with normalization
    return s / (1.0 + 0.3 * s.abs().mean())
