import torch


def _sample_bipartite_negatives(pos_edge_index, num_neg_samples):
    """Sample bipartite negatives from nodes present in the current snapshot.

    The candidate pool is defined by endpoints that appear in the current
    positive edges, mirroring the compact-node-space idea used elsewhere in the
    project while avoiding an extra torch_geometric dependency in tests.
    """
    if num_neg_samples <= 0 or pos_edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=pos_edge_index.device)

    fund_ids_present = torch.unique(pos_edge_index[0])
    stock_ids_present = torch.unique(pos_edge_index[1])
    if fund_ids_present.numel() == 0 or stock_ids_present.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=pos_edge_index.device)

    fund_u2c = {int(fid): idx for idx, fid in enumerate(fund_ids_present.tolist())}
    stock_u2c = {int(sid): idx for idx, sid in enumerate(stock_ids_present.tolist())}
    occupied = {
        (fund_u2c[int(src)], stock_u2c[int(dst)])
        for src, dst in zip(pos_edge_index[0].tolist(), pos_edge_index[1].tolist())
    }

    total_candidates = fund_ids_present.numel() * stock_ids_present.numel() - len(occupied)
    if total_candidates <= 0:
        return torch.empty((2, 0), dtype=torch.long, device=pos_edge_index.device)

    num_neg_samples = min(num_neg_samples, total_candidates)
    neg_pairs = []
    max_attempts = max(32, num_neg_samples * 20)
    attempts = 0

    while len(neg_pairs) < num_neg_samples and attempts < max_attempts:
        fund_idx = int(torch.randint(fund_ids_present.numel(), (1,), device=pos_edge_index.device).item())
        stock_idx = int(torch.randint(stock_ids_present.numel(), (1,), device=pos_edge_index.device).item())
        pair = (fund_idx, stock_idx)
        if pair in occupied:
            attempts += 1
            continue
        occupied.add(pair)
        neg_pairs.append(pair)
        attempts += 1

    if len(neg_pairs) < num_neg_samples:
        for fund_idx in range(fund_ids_present.numel()):
            for stock_idx in range(stock_ids_present.numel()):
                pair = (fund_idx, stock_idx)
                if pair in occupied:
                    continue
                occupied.add(pair)
                neg_pairs.append(pair)
                if len(neg_pairs) == num_neg_samples:
                    break
            if len(neg_pairs) == num_neg_samples:
                break

    if not neg_pairs:
        return torch.empty((2, 0), dtype=torch.long, device=pos_edge_index.device)

    neg_compact = torch.tensor(neg_pairs, dtype=torch.long, device=pos_edge_index.device).t().contiguous()
    return torch.stack(
        [
            fund_ids_present[neg_compact[0]],
            stock_ids_present[neg_compact[1]],
        ]
    )


def build_new_edge_query(query, neg_sampling_ratio=1.0):
    """Create a CasMLN-style new-edge query with freshly sampled negatives.

    Positives are restricted to new edges only (`edge_continue == 0`), while
    negatives are sampled from the current snapshot's node set at the requested
    ratio. If a batch contains no new positive edges, return None so callers can
    drop it from the split.
    """
    labels = query.edge_label
    edge_index = query.edge_label_index
    cont = getattr(query, "edge_continue", None)
    if cont is None:
        return query

    pos_mask_all = labels == 1
    new_pos_mask = pos_mask_all & (cont == 0)
    if not new_pos_mask.any():
        return None

    pos_keep = torch.where(new_pos_mask)[0]
    num_pos = int(pos_keep.numel())
    num_neg = int(num_pos * neg_sampling_ratio)

    all_pos_edge_index = edge_index[:, pos_mask_all]
    neg_edge_index = _sample_bipartite_negatives(all_pos_edge_index, num_neg)
    if num_neg > 0 and neg_edge_index.size(1) == 0:
        return None

    out = query.__class__()
    pos_edge_index = edge_index[:, pos_keep]
    pos_edge_weight = query.edge_weight[pos_keep]
    pos_prev_weight = query.edge_prev_weight[pos_keep] if hasattr(query, "edge_prev_weight") else None
    pos_fund_baseline = query.edge_fund_baseline[pos_keep] if hasattr(query, "edge_fund_baseline") and query.edge_fund_baseline is not None else None

    if neg_edge_index.numel() > 0:
        out.edge_label_index = torch.cat([pos_edge_index, neg_edge_index], dim=1)
        out.edge_label = torch.cat(
            [
                torch.ones(num_pos, dtype=labels.dtype, device=labels.device),
                torch.zeros(neg_edge_index.size(1), dtype=labels.dtype, device=labels.device),
            ]
        )
        out.edge_weight = torch.cat(
            [
                pos_edge_weight,
                torch.zeros(neg_edge_index.size(1), dtype=query.edge_weight.dtype, device=query.edge_weight.device),
            ]
        )
        out.edge_continue = torch.zeros(out.edge_label.size(0), dtype=cont.dtype, device=cont.device)
        if pos_prev_weight is not None:
            out.edge_prev_weight = torch.cat(
                [
                    pos_prev_weight,
                    torch.zeros(neg_edge_index.size(1), dtype=pos_prev_weight.dtype, device=pos_prev_weight.device),
                ]
            )
        if pos_fund_baseline is not None:
            out.edge_fund_baseline = torch.cat(
                [
                    pos_fund_baseline,
                    torch.zeros(neg_edge_index.size(1), dtype=pos_fund_baseline.dtype, device=pos_fund_baseline.device),
                ]
            )
    else:
        out.edge_label_index = pos_edge_index
        out.edge_label = torch.ones(num_pos, dtype=labels.dtype, device=labels.device)
        out.edge_weight = pos_edge_weight
        out.edge_continue = torch.zeros(num_pos, dtype=cont.dtype, device=cont.device)
        if pos_prev_weight is not None:
            out.edge_prev_weight = pos_prev_weight
        if pos_fund_baseline is not None:
            out.edge_fund_baseline = pos_fund_baseline

    return out
