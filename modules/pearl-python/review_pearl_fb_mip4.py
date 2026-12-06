"""Forward-grid PEARL motion groups with forward/backward visibility checks.

Uses the existing dual-center integer matcher, a fixed affine G background,
a fixed screen-static model, sampled constant-flow proposals, graph-cut
alpha-expansion, and model re-estimation. Motion and masks live on frame 0.
"""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

from review_forward_mip4 import (G_CODE, estimate_forward, load_pair,
                                 match_shader_equivalent)

SCRIPT_DIR = Path(__file__).resolve().parent
PALETTE = np.asarray([(128, 128, 128), (25, 100, 245),
                      (35, 205, 75), (240, 55, 55)], np.uint8)
GROUP_COLORS = np.asarray([(240, 55, 55), (245, 145, 35),
                           (205, 55, 210), (25, 210, 205)], np.uint8)


def load_graph_cut(cache_dir):
    source = SCRIPT_DIR / 'pearl_graphcut.cpp'
    cache_dir.mkdir(parents=True, exist_ok=True)
    filename = 'pearl_graphcut.dll' if sys.platform == 'win32' else 'libpearl_graphcut.so'
    bundled = SCRIPT_DIR / filename
    library = bundled if bundled.exists() else cache_dir / filename
    if not library.exists() or (library != bundled and
                                library.stat().st_mtime < source.stat().st_mtime):
        compiler = shutil.which('g++')
        if not compiler:
            raise RuntimeError('g++ is required to build the PEARL graph-cut helper')
        command = [compiler, '-O3', '-std=c++17', '-shared']
        if sys.platform == 'win32':
            command += ['-static-libgcc', '-static-libstdc++']
        else:
            command += ['-fPIC']
        subprocess.run(command + [str(source), '-o', str(library)], check=True)
    lib = ctypes.CDLL(str(library))
    int32 = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    float64 = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    uint8 = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
    lib.binary_cut.argtypes = [ctypes.c_int, ctypes.c_int, float64, float64,
                               int32, int32, float64, uint8]
    lib.binary_cut.restype = ctypes.c_int
    return lib.binary_cut


def visibility_from_round_trip(forward, backward, threshold=.15, tolerance=1.0):
    """0 unsupported, 1 round-trip visible, 2 conflict, 3 out of view."""
    flow = forward['measured_flow']
    h, w = flow.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    qx = xx + flow[..., 0].astype(np.int32)
    qy = yy + flow[..., 1].astype(np.int32)
    inside = (qx >= 0) & (qx < w) & (qy >= 0) & (qy < h)
    x = np.clip(qx, 0, w-1)
    y = np.clip(qy, 0, h-1)
    trusted_forward = forward['matched'] & (forward['confidence'] >= threshold)
    trusted_backward = (backward['matched'][y, x] &
                        (backward['confidence'][y, x] >= threshold))
    round_trip_error = np.linalg.norm(flow + backward['measured_flow'][y, x], axis=2)
    status = np.zeros((h, w), np.uint8)
    status[trusted_forward & ~inside] = 3
    status[trusted_forward & inside & ~trusted_backward] = 2
    status[trusted_forward & inside & trusted_backward & (round_trip_error > tolerance)] = 2
    status[trusted_forward & inside & trusted_backward & (round_trip_error <= tolerance)] = 1
    return status, round_trip_error.astype(np.float32)


def visibility_by_motion_group(source, target, G, forward, labels, translations):
    """Check each fitted motion group using that group's inverse search center.

    This diagnostic is computed after PEARL and never filters its proposals or
    labels. Independent groups use their own inverse translation, not inv(G).
    """
    h, w = source.shape
    status = np.zeros((h, w), np.uint8)
    error = np.full((h, w), np.nan, np.float32)
    sampled_backward = np.zeros((h, w, 2), np.float32)
    yy, xx = np.mgrid[:h, :w]
    qx = xx + forward['measured_flow'][..., 0].astype(np.int32)
    qy = yy + forward['measured_flow'][..., 1].astype(np.int32)
    x, y = np.clip(qx, 0, w-1), np.clip(qy, 0, h-1)
    for k in range(len(translations)+2):
        assigned = labels == k
        if not assigned.any():
            continue
        if k == 0:
            reverse_model = cv2.invertAffineTransform(np.asarray(G, np.float64))
        elif k == 1:
            reverse_model = np.asarray([[1., 0., 0.], [0., 1., 0.]])
        else:
            dx, dy = translations[k-2]
            reverse_model = np.asarray([[1., 0., -dx], [0., 1., -dy]], np.float64)
        backward = match_shader_equivalent(target, source, reverse_model)
        local_status, local_error = visibility_from_round_trip(forward, backward)
        status[assigned] = local_status[assigned]
        error[assigned] = local_error[assigned]
        sampled_backward[assigned] = backward['measured_flow'][y, x][assigned]
    return status, error, sampled_backward


def propose_translations(flow, prior, confidence, support, limit=8):
    """Sample weighted flow modes outside G and zero-flow neighborhoods."""
    mask = (support & (np.linalg.norm(flow-prior, axis=2) >= .75) &
            (np.linalg.norm(flow, axis=2) > .5))
    vectors = flow[mask].astype(np.float32)
    weights = confidence[mask].astype(np.float32)
    proposals = []
    while len(proposals) < limit and len(vectors) >= 6:
        # Integer dual-center flows have few distinct values; choose the
        # highest weighted local mode, then remove its near-duplicates.
        unique = np.unique(vectors, axis=0)
        best_score, best_center, best_members = 0.0, None, None
        for center in unique:
            members = np.linalg.norm(vectors-center, axis=1) <= 1.5
            score = float(weights[members].sum())
            if members.sum() >= 6 and score > best_score:
                best_score, best_center, best_members = score, center, members
        if best_center is None or best_score < 1.5:
            break
        proposal = np.average(vectors[best_members], axis=0,
                              weights=weights[best_members]).astype(np.float32)
        if np.linalg.norm(proposal) > .5 and all(
                np.linalg.norm(proposal-old) > 1.25 for old in proposals):
            proposals.append(proposal)
        keep = np.linalg.norm(vectors-proposal, axis=1) > 1.5
        vectors, weights = vectors[keep], weights[keep]
    return proposals


def model_flows(G, shape, translations):
    h, w = shape
    yy, xx = np.mgrid[:h, :w]
    p = np.stack((xx, yy), axis=2).astype(np.float32)
    g = np.empty_like(p)
    g[..., 0] = G[0, 0]*xx + G[0, 1]*yy + G[0, 2] - xx
    g[..., 1] = G[1, 0]*xx + G[1, 1]*yy + G[1, 2] - yy
    flows = [g, np.zeros_like(p)]
    flows.extend(np.broadcast_to(v, p.shape).copy() for v in translations)
    return np.asarray(flows, np.float32)


def patch_photo(source, target, flow):
    h, w = source.shape
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    qx, qy = xx+flow[..., 0], yy+flow[..., 1]
    valid = (xx >= 1) & (xx < w-1) & (yy >= 1) & (yy < h-1)
    valid &= (qx >= 1) & (qx <= w-2) & (qy >= 1) & (qy <= h-2)
    cost = np.zeros((h, w), np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            sampled = cv2.remap(target, qx+dx, qy+dy, cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_CONSTANT, borderValue=0)
            shifted = np.roll(source, (-dy, -dx), axis=(0, 1))
            cost += np.abs(shifted-sampled) / 9
    cost[~valid] = 1.0
    return cost


def data_costs(source, target, measured, support, model_flow):
    n_models, h, w, _ = model_flow.shape
    costs = np.empty((n_models+1, h, w), np.float64)
    has_forward = support
    unmeasured = ~support
    G_photo = patch_photo(source, target, model_flow[0])
    static_seed = (has_forward & (np.linalg.norm(measured, axis=2) <= .5) &
                   (np.linalg.norm(model_flow[0], axis=2) >= 3.5))
    static_nearby = cv2.dilate(static_seed.astype(np.uint8),
                               np.ones((5, 5), np.uint8)) != 0
    for k in range(n_models):
        photo = G_photo if k == 0 else patch_photo(source, target, model_flow[k])
        geometry = np.linalg.norm(measured-model_flow[k], axis=2)
        penalty = 0 if k == 0 else (.06 if k == 1 else .18)
        measured_cost = (np.minimum(photo/.055, 2.0) +
                         np.minimum(np.maximum(geometry-.5, 0)/2.5, 2.0) + penalty)
        # A missing flow is not evidence against G. Allow the fixed G and
        # screen-static hypotheses to explain it using appearance and nearby
        # labels, while retaining the unknown alternative. A non-G model
        # still needs a reliable forward flow measurement.
        inferred_cost = np.minimum(photo/.055, 2.0) + penalty + .15
        if k == 0:
            allowed_without_flow = unmeasured
        elif k == 1:
            allowed_without_flow = unmeasured & static_nearby & (photo+.005 < G_photo)
        else:
            allowed_without_flow = np.zeros((h, w), bool)
        costs[k] = np.where(has_forward, measured_cost,
                            np.where(allowed_without_flow, inferred_cost, 12.0))
    costs[n_models] = np.where(has_forward, 1.7,
                               np.where(unmeasured, 1.05, 0.0))
    return costs.reshape(n_models+1, h*w)


def spatial_edges(source, support):
    h, w = source.shape
    ids = np.arange(h*w, dtype=np.int32).reshape(h, w)
    from_parts, to_parts, weight_parts = [], [], []
    # Connect neighboring pixels up to two texels apart, including locations
    # without a measured forward flow.
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1), (0, 2), (2, 0)):
        y0 = slice(0, h-dy)
        y1 = slice(dy, h)
        if dx >= 0:
            x0, x1 = slice(0, w-dx), slice(dx, w)
        else:
            x0, x1 = slice(-dx, w), slice(0, w+dx)
        linked = np.ones(ids[y0, x0].shape, bool)
        difference = np.abs(source[y0, x0]-source[y1, x1])
        distance = np.hypot(dx, dy)
        evidence_scale = np.where(support[y0, x0] &
                                  support[y1, x1], 1.0, .7)
        from_parts.append(ids[y0, x0][linked])
        to_parts.append(ids[y1, x1][linked])
        weight_parts.append((.30/distance)*np.exp(-difference[linked]/.08)*
                            evidence_scale[linked])
    return (np.ascontiguousarray(np.concatenate(from_parts), np.int32),
            np.ascontiguousarray(np.concatenate(to_parts), np.int32),
            np.ascontiguousarray(np.concatenate(weight_parts), np.float64))


def energy(labels, costs, edges):
    u, v, weight = edges
    return float(costs[labels, np.arange(labels.size)].sum() +
                 weight[labels[u] != labels[v]].sum())


def expand_once(labels, alpha, costs, edges, binary_cut):
    u, v, weight = edges
    keep = np.ascontiguousarray(costs[labels, np.arange(labels.size)].copy(), np.float64)
    switch = np.ascontiguousarray(costs[alpha].copy(), np.float64)
    lu, lv = labels[u], labels[v]
    same = (lu == lv) & (lu != alpha)
    left_alpha = (lu == alpha) & (lv != alpha)
    right_alpha = (lv == alpha) & (lu != alpha)
    different = (lu != lv) & (lu != alpha) & (lv != alpha)
    np.add.at(keep, v[left_alpha], weight[left_alpha])
    np.add.at(keep, u[right_alpha], weight[right_alpha])
    half = .5*weight[different]
    np.add.at(keep, u[different], half)
    np.add.at(keep, v[different], half)
    edge_weight = np.zeros_like(weight)
    edge_weight[same] = weight[same]
    edge_weight[different] = half
    switched = np.zeros(labels.size, np.uint8)
    code = binary_cut(labels.size, len(weight), keep, switch, u, v,
                      np.ascontiguousarray(edge_weight), switched)
    if code:
        raise RuntimeError(f'graph cut failed with code {code}')
    proposal = labels.copy()
    proposal[switched != 0] = alpha
    return proposal


def alpha_expansion(labels, costs, edges, binary_cut, rounds=5):
    current_energy = energy(labels, costs, edges)
    history = [current_energy]
    for _ in range(rounds):
        changed = False
        for alpha in range(len(costs)):
            proposal = expand_once(labels, alpha, costs, edges, binary_cut)
            value = energy(proposal, costs, edges)
            if value < current_energy-1e-7:
                labels, current_energy = proposal, value
                changed = True
        history.append(current_energy)
        if not changed:
            break
    return labels, history


def fit_pearl(source, target, G, forward, support, binary_cut):
    measured = forward['measured_flow']
    proposed = propose_translations(measured, forward['predicted_flow'],
                                    forward['confidence'], support)
    edges = spatial_edges(source, support)
    model_flow = model_flows(G, source.shape, proposed)
    costs = data_costs(source, target, measured, support, model_flow)
    labels = np.argmin(costs, axis=0).astype(np.int32)
    initial_energy = energy(labels, costs, edges)
    history = [initial_energy]
    for _ in range(4):
        labels, expanded = alpha_expansion(labels, costs, edges, binary_cut)
        history.extend(expanded[1:])
        updated = False
        for k in range(2, len(proposed)+2):
            selected = (labels.reshape(source.shape) == k) & support
            if selected.sum() < 8:
                continue
            weights = forward['confidence'][selected].astype(np.float64)
            candidate = np.average(measured[selected], axis=0,
                                   weights=weights).astype(np.float32)
            if np.linalg.norm(candidate-proposed[k-2]) < .1:
                continue
            trial = list(proposed)
            trial[k-2] = candidate
            new_flows = model_flows(G, source.shape, trial)
            new_costs = data_costs(source, target, measured, support, new_flows)
            if energy(labels, new_costs, edges) < energy(labels, costs, edges)-1e-7:
                proposed, model_flow, costs = trial, new_flows, new_costs
                history.append(energy(labels, costs, edges))
                updated = True
        if not updated:
            break
    labels, expanded = alpha_expansion(labels, costs, edges, binary_cut)
    history.extend(expanded[1:])
    return labels.reshape(source.shape).astype(np.uint8), proposed, model_flow, history


def render(name, source, model_labels, visible, proposals, model_flow,
           accepted_groups, out):
    h, w = source.shape
    unknown = len(proposals)+2
    four = np.zeros((h, w), np.uint8)
    four[model_labels == 0] = 2
    four[model_labels == 1] = 1
    # Red is decided for a whole supported motion group by its improvement
    # over G/static/unknown, not by a per-pixel distance-from-G cutoff.
    for k in range(2, unknown):
        if k not in accepted_groups:
            continue
        four[model_labels == k] = 3
    gray = np.uint8(np.clip(source*255, 0, 255))
    rgb = np.repeat(gray[..., None], 3, axis=2)
    flat = PALETTE[four]
    overlay = np.uint8(np.rint(.42*rgb + .58*flat))
    group_colors = np.zeros((unknown+1, 3), np.uint8)
    group_colors[0] = PALETTE[2]
    group_colors[1] = PALETTE[1]
    for k in range(2, unknown):
        group_colors[k] = GROUP_COLORS[(k-2) % len(GROUP_COLORS)]
    group_colors[unknown] = PALETTE[0]
    groups = group_colors[model_labels]
    visibility_colors = np.asarray([(128, 128, 128), (40, 210, 80),
                                    (245, 150, 35), (105, 50, 220)], np.uint8)
    visibility_rgb = visibility_colors[visible]
    panels = [('PREVIOUS MIP4', rgb), ('PEARL GROUPS', groups),
              ('PREVIOUS OVERLAY', overlay), ('MODELWISE VISIBILITY', visibility_rgb)]
    scale = 8
    canvas = Image.new('RGB', (4*w*scale, h*scale+74), '#202020')
    draw = ImageDraw.Draw(canvas)
    for i, (title, pixels) in enumerate(panels):
        canvas.paste(Image.fromarray(pixels).resize((w*scale, h*scale),
                     Image.Resampling.NEAREST), (i*w*scale, 25))
        draw.text((i*w*scale+6, 6), title, fill='white')
    counts = np.bincount(four.ravel(), minlength=4).tolist()
    vis_counts = np.bincount(visible.ravel(), minlength=4).tolist()
    draw.text((6, h*scale+32),
              f'BLUE stationary {counts[1]} | GRAY unknown {counts[0]} | GREEN G {counts[2]} | RED non-G candidate {counts[3]}',
              fill='white')
    draw.text((6, h*scale+51),
              f'FB: GREEN round-trip visible {vis_counts[1]} | ORANGE inconsistent or missing backward {vis_counts[2]} | GRAY unsupported {vis_counts[0]}',
              fill='white')
    canvas.save(out/f'{name}_review.png')
    for suffix, pixels in [('previous_overlay_8x', overlay),
                           ('four_color_labels_8x', flat),
                           ('motion_groups_8x', groups),
                           ('visibility_8x', visibility_rgb)]:
        Image.fromarray(pixels).resize((w*scale, h*scale),
                                      Image.Resampling.NEAREST).save(out/f'{name}_{suffix}.png')
    Image.fromarray(flat).save(out/f'{name}_four_color_labels_mip4.png')
    Image.fromarray(groups).save(out/f'{name}_motion_groups_mip4.png')
    Image.fromarray(visibility_rgb).save(out/f'{name}_visibility_mip4.png')
    return counts, vis_counts, four


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
                        default=SCRIPT_DIR/'测试图'/'2026_11_26_pubg_s2_02')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    graph_cut = load_graph_cut(args.out/'_build')
    summary = {}
    for i in range(3):
        name = f'pubg_s{i}_01_to_02'
        a, b, meta = load_pair(args.input/f'pubg_s{i}_01.png',
                               args.input/f'pubg_s{i}_02.png', 'original')
        G_result = estimate_forward(a, b)
        G = np.asarray(G_result['G'], np.float64)
        if not G_result['valid']:
            raise RuntimeError(f'{name}: G estimator declared this pair invalid')
        forward = match_shader_equivalent(a, b, G)
        forward_support = forward['matched'] & (forward['confidence'] >= .15)
        labels, proposals, model_flow, history = fit_pearl(a, b, G, forward,
                                                            forward_support, graph_cut)
        visible, fb_error, backward_at_target = visibility_by_motion_group(
            a, b, G, forward, labels, proposals)
        costs = data_costs(a, b, forward['measured_flow'],
                           forward_support, model_flow).reshape(len(model_flow)+1, *a.shape)
        alternative_cost = np.minimum.reduce((costs[0], costs[1], costs[-1]))
        G_window_samples = forward_support & ((forward['flags'] & 3) == 1)
        G_sample_residual = np.linalg.norm(forward['measured_flow']-forward['predicted_flow'],
                                           axis=2)[G_window_samples]
        if len(G_sample_residual) >= 20:
            background_median = float(np.median(G_sample_residual))
            background_mad = float(1.4826*np.median(np.abs(G_sample_residual-background_median)))
            background_residual_cutoff = max(1.0, background_median+2.0*background_mad)
        else:
            background_residual_cutoff = 1.5
        group_reports = []
        for k, proposal in enumerate(proposals, start=2):
            assigned = (labels == k) & forward_support
            flow_residual = np.linalg.norm(forward['measured_flow']-model_flow[k], axis=2)
            appearance = patch_photo(a, b, model_flow[k])
            dilated = cv2.dilate(assigned.astype(np.uint8),
                                 np.ones((3, 3), np.uint8))
            component_count, components = cv2.connectedComponents(dilated, 8)
            largest_cluster = max((int((assigned & (components == j)).sum())
                                   for j in range(1, component_count)), default=0)
            median_residual = float(np.median(flow_residual[assigned])) if assigned.any() else None
            median_photo = float(np.median(appearance[assigned])) if assigned.any() else None
            distance_from_G = np.linalg.norm(model_flow[k]-model_flow[0], axis=2)
            median_distance_from_G = (float(np.median(distance_from_G[assigned]))
                                      if assigned.any() else None)
            data_gain = float((alternative_cost[assigned]-costs[k][assigned]).sum())
            group_reports.append(dict(model_id=k, translation=proposal.tolist(),
                                      forward_support=int(assigned.sum()),
                                      largest_spatial_cluster=largest_cluster,
                                      median_flow_residual=median_residual,
                                      median_patch_error=median_photo,
                                      median_distance_from_G=median_distance_from_G,
                                      data_gain_over_G_static_unknown=data_gain,
                                      group_assessment='coherent_non_G_candidate'
                                      if (assigned.sum() >= 8 and largest_cluster >= 8 and
                                          median_residual <= 1.5 and median_photo <= .035 and
                                          median_distance_from_G >= background_residual_cutoff and
                                          data_gain >= 6.0)
                                      else 'ambiguous_or_weak_candidate',
                                      modelwise_round_trip_visible=int((assigned & (visible == 1)).sum()),
                                      modelwise_round_trip_conflict=int((assigned & (visible == 2)).sum())))
        accepted_groups = {r['model_id'] for r in group_reports
                           if r['group_assessment'] == 'coherent_non_G_candidate'}
        counts, vis_counts, four = render(name, a, labels, visible, proposals,
                                          model_flow, accepted_groups, args.out)
        np.savez_compressed(args.out/f'{name}_result.npz', previous_mip4=a,
                            current_mip4=b, G=G, model_labels=labels,
                            four_color_labels_previous=four,
                            visibility=visible, round_trip_error=fb_error,
                            model_flow=model_flow,
                            proposed_translations=np.asarray(proposals, np.float32).reshape(-1, 2),
                            forward_flow=forward['measured_flow'],
                            forward_matched=forward['matched'],
                            forward_support=forward_support,
                            backward_flow_at_forward_target=backward_at_target,
                            forward_confidence=forward['confidence'],
                            forward_best_cost=forward['best_cost'])
        summary[name] = dict(G=G.tolist(), G_valid=True, mip4_wh=meta['mip4_wh'],
                             color_counts=dict(zip(('unknown', 'stationary', 'G_background',
                                                    'independent_candidate'), counts)),
                             inferred_without_flow=dict(G_background=int(((four == 2) & ~forward_support).sum()),
                                                        stationary=int(((four == 1) & ~forward_support).sum())),
                             visibility_counts=dict(zip(('unsupported', 'visible',
                                                         'inconsistent_candidate', 'out_of_view'), vis_counts)),
                             independent_translation_models=[v.tolist() for v in proposals],
                             independent_group_reports=group_reports,
                             background_residual_cutoff=background_residual_cutoff,
                             red_rule='whole PEARL group accepted if >=8 supported points, largest cluster >=8, median flow residual <=1.5, median photo <=.035, median distance from G >= background median + 2*MAD (at least 1.0), data gain over G/static/unknown >=6; ambiguous groups gray, never green',
                             visibility_rule='computed after PEARL with each assigned model inverse; never gates independent labels; confidence >=0.15, round-trip <=1 mip4 texel',
                             model_counts=np.bincount(labels.ravel(),
                                                       minlength=len(proposals)+3).tolist(),
                             energy_history=history,
                             method='PEARL: sampled translation proposals, graph-cut alpha-expansion, re-estimation; fixed affine G and zero-flow models')
        print(name, 'colors', counts, 'visibility', vis_counts,
              'motion_models', len(proposals), flush=True)
    (args.out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False,
                                                   indent=2), encoding='utf-8')
    (args.out/'README.md').write_text(
        '# PUBG mip4 PEARL + 前后可见性测试\n\n'
        '输入为三组原图，各自缩小为 100×45 mip4 灰度图；所有标签都在前帧坐标。'
        'G 来自 g_with_ecc.py，前向使用原位置与 G 预测位置的双中心 3×3 块搜索。\n\n'
        'PEARL 模型包含固定仿射 G、固定零光流和由可靠前向对应提出的常量平移模型。'
        '能量由光流残差、3×3 灰度块误差及随灰度边缘衰减的空间 Potts 项组成；'
        '使用图割 α 扩张并重估平移模型。独立运动分组不受前后一致性筛选。'
        '这里未加入模型数量惩罚项。\n\n'
        '可见性编码：0 灰＝没有足够往返证据；1 绿＝前后匹配均通过且往返误差 ≤1 mip4 纹素；'
        '2 橙＝反向匹配缺失或往返不一致，是遮挡或错配候选；3 紫＝前向匹配落在图外。'
        '各运动组在分组后以自己的逆运动模型做反向搜索，G 组才使用逆 G。'
        '可见性不参与独立运动分组；橙色不等同于已证实遮挡。'
        'summary.json 单独记录每组的运动残差、灰度误差、空间簇大小及本组往返检查结果。\n\n'
        '运动层与可见性分开：没有可靠光流的点仍可依据 G 或零运动的 3×3 灰度重建误差和邻域一致性分层；'
        '这些点在可见性图中仍是灰色。往返冲突不会把运动组强制改为未知。\n\n'
        '四色图：灰＝未知；蓝＝屏幕坐标零运动；绿＝固定 G 背景模型；'
        '红＝整组光流、灰度、空间簇及相对 G/零运动的累计收益均通过门槛，'
        '且离 G 的组中位距离超过该图 G 匹配残差中位数加 2 倍稳健 MAD 的其他模型候选。'
        '弱组保持四色图灰色，运动组图仍用不同颜色显示，便于审查。\n\n'
        '局限：UI 与被镜头稳定保持在屏幕中央的角色都可能有零光流，单靠这两帧灰度光流无法区分；'
        '深度视差也可能形成非 G 模型。红色是需要人工审查的候选，不能直接当作独立物体真值。'
        '本程序是 Python 测试，并未执行 GLES 着色器。\n',
        encoding='utf-8')


if __name__ == '__main__':
    main()
