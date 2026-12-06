"""Review the GLES dual-center matcher on the three PUBG mip4 pairs.

This NumPy implementation mirrors pass1_forward_mip4_gles.comp. It does not
execute the shader on a GPU. Every label and preview is on the PREVIOUS frame.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
G_CODE = ROOT / 'g_code'
sys.path.insert(0, str(G_CODE))
from g_io import load_pair  # noqa: E402
from g_with_ecc import estimate_forward  # noqa: E402

PHOTO_LIMIT = .035
GAP_LIMIT = .0005
RADIUS = 2
PALETTE = np.array([
    (128, 128, 128),  # 0: no reliable evidence
    (25, 100, 245),   # 1: stationary in image coordinates
    (35, 205, 75),    # 2: G-compatible background
    (240, 55, 55),    # 3: independent-motion candidate
], dtype=np.uint8)
LABEL_NAMES = ('unknown', 'screen_stationary_candidate',
               'G_background_candidate', 'independent_motion_candidate')


def match_shader_equivalent(a, b, G):
    """Replicate the GLSL 3x3 SAD, two 5x5 search centers, and match gate."""
    h, w = a.shape
    yy, xx = np.mgrid[:h, :w]
    interior = (xx >= 1) & (xx < w-1) & (yy >= 1) & (yy < h-1)
    mean = cv2.boxFilter(a, -1, (3, 3), normalize=True)
    variance_sum = 9 * np.maximum(cv2.boxFilter(a*a, -1, (3, 3), normalize=True)-mean*mean, 0)
    textured = variance_sum > 9*.005*.005
    active = interior & textured

    gx = G[0, 0]*xx + G[0, 1]*yy + G[0, 2] - xx
    gy = G[1, 0]*xx + G[1, 1]*yy + G[1, 2] - yy
    predicted = np.stack((gx, gy), -1).astype(np.float32)
    center = np.rint(predicted).astype(np.int32)  # GLSL roundEven
    best = np.full((h, w), 2., np.float32)
    second = np.full((h, w), 2., np.float32)
    flow = np.zeros((h, w, 2), np.int32)

    for use_G in (False, True):
        cx = center[..., 0] if use_G else np.zeros_like(xx)
        cy = center[..., 1] if use_G else np.zeros_like(yy)
        for dy in range(-RADIUS, RADIUS+1):
            for dx in range(-RADIUS, RADIUS+1):
                fx, fy = cx+dx, cy+dy
                qx, qy = xx+fx, yy+fy
                valid = active & (qx >= 1) & (qx < w-1) & (qy >= 1) & (qy < h-1)
                if use_G:
                    valid &= (cx != 0) | (cy != 0)
                    # The second center searches only positions not already
                    # visited by the original-position search.
                    valid &= (np.abs(fx) > RADIUS) | (np.abs(fy) > RADIUS)
                if not valid.any():
                    continue
                qxc = np.clip(qx, 1, w-2)
                qyc = np.clip(qy, 1, h-2)
                photo = np.zeros((h, w), np.float32)
                for py in (-1, 0, 1):
                    for px in (-1, 0, 1):
                        source = np.roll(a, (-py, -px), axis=(0, 1))
                        photo += np.abs(source-b[qyc+py, qxc+px]) / 9
                better = valid & (photo < best)
                second[better] = best[better]
                best[better] = photo[better]
                flow[..., 0][better] = fx[better]
                flow[..., 1][better] = fy[better]
                runner = valid & ~better
                second[runner] = np.minimum(second[runner], photo[runner])

    gap = second-best
    matched = active & (best < PHOTO_LIMIT) & (gap > GAP_LIMIT)
    near_zero = (np.abs(flow[..., 0]) <= RADIUS) & (np.abs(flow[..., 1]) <= RADIUS)
    near_G = (((center[..., 0] != 0) | (center[..., 1] != 0)) &
              (np.abs(flow[..., 0]-center[..., 0]) <= RADIUS) &
              (np.abs(flow[..., 1]-center[..., 1]) <= RADIUS))
    mode = np.zeros((h, w), np.uint8)
    mode[matched & near_G & ~near_zero] = 1
    mode[matched & near_zero & ~near_G] = 2
    both = matched & near_zero & near_G
    g_distance = np.sum((flow-predicted)**2, axis=2)
    zero_distance = np.sum(flow.astype(np.float32)**2, axis=2)
    mode[both & (g_distance < zero_distance)] = 1
    mode[both & (zero_distance < g_distance)] = 2
    confidence = (np.clip(1-best/PHOTO_LIMIT, 0, 1) *
                  np.clip(gap/.003, 0, 1)).astype(np.float32)
    confidence[~active] = 0
    flags = mode | (matched.astype(np.uint8) << 2)
    return dict(predicted_flow=predicted, measured_flow=flow.astype(np.float32),
                best_cost=best, second_cost=second, confidence=confidence,
                matched=matched, flags=flags, textured=textured)


def classify(result, G_valid, min_confidence=.25, difference=3.5):
    flow = result['measured_flow']
    prior = result['predicted_flow']
    confidence = result['confidence']
    good = result['matched'] & (confidence >= min_confidence)
    labels = np.zeros(good.shape, np.uint8)
    if not G_valid:
        return labels
    zero_error = np.linalg.norm(flow, axis=2)
    global_error = np.linalg.norm(flow-prior, axis=2)
    global_size = np.linalg.norm(prior, axis=2)
    # The shader assigns mode 1 to the G search window, including matches up
    # to two integer texels away in each axis. A 1.25-pixel Euclidean gate
    # would discard many matches that the search itself calls G-compatible.
    mode = result['flags'] & 3
    background = good & (mode == 1)
    stationary = good & (mode == 2) & (zero_error <= .5) & (global_size >= difference)
    labels[background] = 2
    labels[stationary] = 1

    # Non-G motion needs a distinct, spatially supported residual. One noisy
    # correspondence alone must not become an independent-moving object.
    potential = good & (mode == 2) & ~stationary & (global_error >= difference) & (zero_error > 1.0)
    agree = np.ones(good.shape, np.uint8)
    residual = flow-prior
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            shifted_flow = np.roll(residual, (dy, dx), axis=(0, 1))
            shifted_valid = np.roll(potential, (dy, dx), axis=(0, 1))
            if dy > 0:
                shifted_valid[:dy, :] = False
            elif dy < 0:
                shifted_valid[dy:, :] = False
            if dx > 0:
                shifted_valid[:, :dx] = False
            elif dx < 0:
                shifted_valid[:, dx:] = False
            agree += (shifted_valid & (np.linalg.norm(residual-shifted_flow, axis=2) <= 1.5)).astype(np.uint8)
    labels[potential & (agree >= 5)] = 3
    return labels


def render(name, a, labels, out):
    h, w = labels.shape
    rgb = np.repeat((np.clip(a*255, 0, 255).astype(np.uint8))[..., None], 3, axis=2)
    flat = PALETTE[labels]
    overlay = np.uint8(np.rint(.42*rgb+.58*flat))
    panels = (('PREVIOUS MIP4', rgb), ('SOURCE LABELS', flat), ('PREVIOUS OVERLAY', overlay))
    scale = 8
    canvas = Image.new('RGB', (w*scale*3, h*scale+52), '#202020')
    draw = ImageDraw.Draw(canvas)
    for k, (title, panel) in enumerate(panels):
        image = Image.fromarray(panel).resize((w*scale, h*scale), Image.Resampling.NEAREST)
        canvas.paste(image, (k*w*scale, 25))
        draw.text((k*w*scale+6, 6), title, fill='white')
    counts = np.bincount(labels.ravel(), minlength=4)
    draw.text((6, h*scale+31),
              f'BLUE stationary {counts[1]} | GRAY unknown {counts[0]} | GREEN G {counts[2]} | RED independent {counts[3]}',
              fill='white')
    canvas.save(out/f'{name}_review.png')
    Image.fromarray(flat).save(out/f'{name}_labels_mip4.png')
    Image.fromarray(rgb).save(out/f'{name}_previous_mip4_gray.png')
    Image.fromarray(flat).resize((w*scale, h*scale), Image.Resampling.NEAREST).save(
        out/f'{name}_labels_8x.png')
    Image.fromarray(overlay).resize((w*scale, h*scale), Image.Resampling.NEAREST).save(
        out/f'{name}_previous_overlay_8x.png')
    return counts.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path,
                        default=Path(__file__).resolve().parent/'测试图'/'2026_11_26_pubg_s2_02')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for number in range(3):
        name = f'pubg_s{number}_01_to_02'
        a, b, meta = load_pair(args.input/f'pubg_s{number}_01.png',
                               args.input/f'pubg_s{number}_02.png', 'original')
        estimated = estimate_forward(a, b)
        match = match_shader_equivalent(a, b, estimated['G'])
        labels = classify(match, estimated['valid'])
        counts = render(name, a, labels, args.out)
        np.savez_compressed(args.out/f'{name}_result.npz', previous_mip4=a,
                            current_mip4=b, G=estimated['G'], G_valid=estimated['valid'],
                            labels_previous=labels, **match)
        summary[name] = dict(G=np.asarray(estimated['G']).tolist(), G_valid=bool(estimated['valid']),
                             mip4_wh=meta['mip4_wh'], counts=dict(zip(LABEL_NAMES, counts)),
                             accepted=int(match['matched'].sum()),
                             method='forward-grid dual-center 3x3 SAD plus rule-based labels; no PEARL',
                             classification=dict(min_confidence=.25,
                                                 green='shader mode 1: G-search-window match',
                                                 blue='shader mode 2, zero flow, G magnitude >= 3.5',
                                                 red='shader mode 2, G residual >= 3.5 and >= 5 agreeing neighbors'),
                             mean_confidence=float(match['confidence'][match['matched']].mean())
                             if match['matched'].any() else 0)
        print(name, summary[name]['counts'], flush=True)
    (args.out/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
