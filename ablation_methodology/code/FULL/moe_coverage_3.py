
def moe_coverage_3_fn(x, rank, world_size, num_devices,
                 cores_per_device, xm, torch, num_nodes=1):
    S = 2048
    
    # Compute which buckets to keep
    start = (rank + 2) % 12
    keep = {(start + j) % 12 for j in range(5)}
    
    # Create mask tensor
    mask = torch.zeros(12 * S, dtype=x.dtype, device=x.device)
    for b in keep:
        mask[b*S:(b+1)*S] = 1
    
    # Two all-reduce operations with masking
    s = xm.all_reduce(xm.REDUCE_SUM, x)
    s = xm.all_reduce(xm.REDUCE_SUM, s * mask)
    
    return s
