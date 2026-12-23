"""Find staff members wearing the name tag in an overhead video.

Run:   python detect_staff.py video.mp4
Needs: models/person.onnx and models/tag.onnx next to this file. No GPU or internet.

Writes a folder <video name>_result with:
  frames.csv      every frame: staff_present, x, y, box and tag_seen
  staff.mp4       the video with the staff member marked
  timeline.png    when staff are in view
  path.png        where they walked
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
PERSON_SIZE = 640
TAG_SIZE = 320
TAG_MIN = 0.60        # how sure the tag model must be
SIGHTINGS = 4         # tag sightings needed ...
WINDOW = 25           # ... within this many frames ...
TRAVEL = 30           # ... while tag and person move at least this many pixels


# ---------- models ----------
def load(name):
    path = HERE / 'models' / name
    if not path.exists():
        raise SystemExit(f'Model not found: {path}')
    return ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])


def predict(model, images, conf, overlap):
    """Run a model on same-sized BGR images. Returns [x1, y1, x2, y2, score] rows per image."""
    batch = np.stack(images)[..., ::-1].transpose(0, 3, 1, 2).astype(np.float32) / 255
    raw = model.run(None, {model.get_inputs()[0].name: np.ascontiguousarray(batch)})[0]
    results = []
    for p in raw.transpose(0, 2, 1):
        p = p[p[:, 4] >= conf]
        if len(p) == 0:
            results.append(np.zeros((0, 5)))
            continue
        corner = np.column_stack([p[:, :2] - p[:, 2:4] / 2, p[:, 2:4]])
        keep = np.array(cv2.dnn.NMSBoxes(corner.tolist(), p[:, 4].tolist(), conf, overlap)).flatten().astype(int)
        results.append(np.column_stack([corner[keep, :2], corner[keep, :2] + corner[keep, 2:], p[keep, 4]]))
    return results


def find_people(model, frame):
    H, W = frame.shape[:2]
    s = PERSON_SIZE / max(H, W)
    w, h = round(W * s), round(H * s)
    small = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    pw, ph = -w % 32, -h % 32
    left, top = pw // 2, ph // 2
    img = cv2.copyMakeBorder(small, top, ph - top, left, pw - left, cv2.BORDER_CONSTANT, value=(114, 114, 114))
    p = predict(model, [img], 0.10, 0.50)[0]
    p[:, [0, 2]] = np.clip((p[:, [0, 2]] - left) / s, 0, W)
    p[:, [1, 3]] = np.clip((p[:, [1, 3]] - top) / s, 0, H)
    return p[np.minimum(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1]) >= 35]


def find_tags(model, frame, boxes, pad=0.1):
    H, W = frame.shape[:2]
    images, back = [], []
    for x1, y1, x2, y2 in boxes:
        w, h = x2 - x1, y2 - y1
        left0, top0 = int(max(0, x1 - pad * w)), int(max(0, y1 - pad * h))
        crop = frame[top0:int(min(H, y2 + pad * h)), left0:int(min(W, x2 + pad * w))]
        s = TAG_SIZE / max(crop.shape[:2])
        small = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)[:TAG_SIZE, :TAG_SIZE]
        img = np.full((TAG_SIZE, TAG_SIZE, 3), 114, np.uint8)
        top, left = (TAG_SIZE - small.shape[0]) // 2, (TAG_SIZE - small.shape[1]) // 2
        img[top:top + small.shape[0], left:left + small.shape[1]] = small
        images.append(img)
        back.append((s, left, top, left0, top0))
    out = []
    for p, (s, left, top, left0, top0) in zip(predict(model, images, 0.05, 0.50), back):
        if len(p) == 0:
            out.append((0.0, np.nan, np.nan))
            continue
        x1, y1, x2, y2, score = p[p[:, 4].argmax()]
        out.append((score, ((x1 + x2) / 2 - left) / s + left0, ((y1 + y2) / 2 - top) / s + top0))
    return out


# ---------- tracking and staff rule ----------
def iou_table(a, b):
    a, b = np.asarray(a, float)[:, None], np.asarray(b, float)[None]
    w = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    h = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    area = lambda r: (r[..., 2] - r[..., 0]) * (r[..., 3] - r[..., 1])
    return w * h / (area(a) + area(b) - w * h)

def track_people(ev, high=0.40, low=0.10, new=0.50, patience=6):
    ids = np.full(len(ev), -1)
    boxes = ev[['x1', 'y1', 'x2', 'y2']].to_numpy(float)
    conf = ev['person_conf'].to_numpy()
    rows_in = ev.groupby('frame').indices
    live, next_id = [], 0
    for n in range(int(ev['frame'].max()) + 1):
        rows = rows_in.get(n, np.array([], int))
        for t in live:
            t['guess'] = t['box'] + np.tile(t['speed'], 2) * (n - t['seen'])
        waiting = list(live)
        for group, need in [(rows[conf[rows] >= high], 0.2),
                            (rows[(conf[rows] >= low) & (conf[rows] < high)], 0.4)]:
            left = set(group.tolist())
            if waiting and len(group):
                table = iou_table([t['guess'] for t in waiting], boxes[group])
                matched = set()
                for i, j in zip(*linear_sum_assignment(-table)):
                    if table[i, j] < need:
                        continue
                    t, r = waiting[i], group[j]
                    b = boxes[r]
                    move = ((b[:2] + b[2:]) - (t['box'][:2] + t['box'][2:])) / 2 / (n - t['seen'])
                    t['speed'] = 0.6 * t['speed'] + 0.4 * move
                    t['box'], t['seen'] = b, n
                    ids[r] = t['id']
                    matched.add(i)
                    left.discard(int(r))
                waiting = [t for i, t in enumerate(waiting) if i not in matched]
            if need == 0.2:
                for r in left:
                    if conf[r] >= new:
                        live.append({'id': next_id, 'box': boxes[r], 'speed': np.zeros(2), 'seen': n})
                        ids[r] = next_id
                        next_id += 1
        live = [t for t in live if n - t['seen'] <= patience]
    return ids

def one_owner(ev, tag_min):
    hits = ev[(ev['tag_conf'] >= tag_min) & (ev['track'] >= 0)].copy()
    w, h = hits['x2'] - hits['x1'], hits['y2'] - hits['y1']
    hits['off'] = np.hypot((hits['tag_x'] - (hits['x1'] + hits['x2']) / 2) / w,
                           (hits['tag_y'] - (hits['y1'] + hits['y2']) / 2) / h)
    keep = []
    for n, g in hits.sort_values('off').groupby('frame'):
        taken = []
        for r in g.itertuples():
            if all(np.hypot(r.tag_x - x, r.tag_y - y) > 20 for x, y in taken):
                taken.append((r.tag_x, r.tag_y))
                keep.append(r.Index)
    return hits.loc[keep]

def find_staff(ev, tag_min=TAG_MIN, sightings=SIGHTINGS, window=WINDOW, travel=TRAVEL):
    hits = one_owner(ev, tag_min)
    hits['cx'], hits['cy'] = (hits['x1'] + hits['x2']) / 2, (hits['y1'] + hits['y2']) / 2
    proof = []
    for track, g in hits.sort_values('frame').groupby('track'):
        f = g['frame'].to_numpy()
        tag, body = g[['tag_x', 'tag_y']].to_numpy(float), g[['cx', 'cy']].to_numpy(float)
        for i in range(len(f)):
            near = (f >= f[i]) & (f < f[i] + window)
            if near.sum() < sightings:
                continue
            if min(np.hypot(*np.ptp(tag[near], 0)), np.hypot(*np.ptp(body[near], 0))) >= travel:
                proof += [(track, n) for n in f[near]]
    return pd.DataFrame(sorted(set(proof)), columns=['track', 'frame'])

def box_overlap(a, b):
    return float(iou_table([a], [b])[0, 0])


def swapped(frames, boxes, i, still=15, look=25, jump=0.35):
    """True if a person who was sitting still suddenly 'jumps' between rows i and i + 1."""
    if box_overlap(boxes[i], boxes[i + 1]) >= jump:
        return False
    middle = (boxes[:, :2] + boxes[:, 2:]) / 2
    before = middle[(frames <= frames[i]) & (frames > frames[i] - look)]
    after = middle[(frames >= frames[i + 1]) & (frames < frames[i + 1] + look)]
    return any(len(m) >= look * 0.6 and np.hypot(*np.ptp(m, 0)) < still for m in (before, after))


def staff_boxes(ev, proof, join=25):
    """Label a proven staff track as far as it goes, stopping where the tracker swapped people."""
    parts = []
    for track, p in proof.groupby('track'):
        g = ev[ev['track'] == track].sort_values('frame')
        frames, boxes = g['frame'].to_numpy(), g[['x1', 'y1', 'x2', 'y2']].to_numpy(float)
        first = int(np.searchsorted(frames, p['frame'].min()))
        last = int(np.searchsorted(frames, p['frame'].max()))
        while first > 0 and not swapped(frames, boxes, first - 1):
            first -= 1
        while last < len(g) - 1 and not swapped(frames, boxes, last):
            last += 1
        part = g.iloc[first:last + 1].copy()
        part['sightings'] = len(p)
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=['frame', 'x1', 'y1', 'x2', 'y2', 'filled'])
    out = pd.concat(parts).sort_values(['frame', 'sightings'], ascending=[True, False]).drop_duplicates('frame')
    out = out.set_index('frame')[['x1', 'y1', 'x2', 'y2']]
    full = out.reindex(range(out.index.min(), out.index.max() + 1))
    full['filled'] = full['x1'].isna()
    frames = out.index.to_numpy()
    for a, b in zip(frames[:-1], frames[1:]):
        if 1 < b - a <= join:
            for c in ['x1', 'y1', 'x2', 'y2']:
                full.loc[a:b, c] = np.linspace(out.loc[a, c], out.loc[b, c], b - a + 1)
    return full.dropna(subset=['x1']).reset_index()


def moving_rows(ev):
    """Tags only count on people who move, so skip the tag check for everyone who stays put."""
    centre = np.column_stack([(ev['x1'] + ev['x2']) / 2, (ev['y1'] + ev['y2']) / 2])
    moving = np.zeros(len(ev), bool)
    for track, rows in ev.groupby('track').indices.items():
        if track < 0:
            continue
        f = ev['frame'].to_numpy()[rows]
        for i, r in enumerate(rows):
            near = rows[(f > f[i] - WINDOW) & (f < f[i] + WINDOW)]
            moving[r] = np.hypot(*np.ptp(centre[near], 0)) >= TRAVEL
    return moving


# ---------- video ----------
def frames_of(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f'Could not open the video: {path}')
    n = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield n, frame
        n += 1
    cap.release()


def progress(step, n, total):
    if n % 25 == 0 or n == total:
        print(f'\r{step}: {n} of {total} frames', end='', flush=True)


def make_video(path, target, ev, staff, fps, size):
    W, H = size
    others = dict(list(ev[ev['person_conf'] >= 0.4].groupby('frame')))
    trail = []
    out = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'), fps, (W, H + 40))
    for n, frame in frames_of(path):
        box = [int(v) for v in staff.loc[n, ['x1', 'y1', 'x2', 'y2']]] if n in staff.index else None
        for r in (others[n].itertuples() if n in others else []):
            b = [int(r.x1), int(r.y1), int(r.x2), int(r.y2)]
            if box is None or box_overlap(b, box) < 0.45:
                cv2.rectangle(frame, (b[0], b[1]), (b[2], b[3]), (190, 190, 190), 1)
        text, colour = 'no staff', (180, 180, 180)
        if box:
            x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
            trail.append((n, x, y))
            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), (0, 200, 0), 3)
            text, colour = f'STAFF at x={x}, y={y}', (0, 220, 0)
        recent = [p for p in trail if n - p[0] <= 50]
        for a, b in zip(recent[:-1], recent[1:]):
            if b[0] - a[0] == 1:
                cv2.line(frame, a[1:], b[1:], (0, 220, 255), 2)
        bar = np.full((40, W, 3), 30, np.uint8)
        cv2.putText(bar, f'Frame {n}   {n / fps:.2f} s   {text}', (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    colour, 2, cv2.LINE_AA)
        out.write(np.vstack([bar, frame]))
    out.release()


def make_pictures(folder, table, first_frame, fps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    seconds = table['frame'] / fps
    fig, ax = plt.subplots(figsize=(12, 2.4))
    ax.fill_between(seconds, 0, table['staff_present'], step='mid', color='#2e9e5b', label='Staff in view')
    seen = table[table['tag_seen'] == 1]
    ax.plot(seen['frame'] / fps, np.full(len(seen), 0.5), '|', color='black', ms=14, label='Tag seen')
    ax.set(xlabel='Seconds', yticks=[], xlim=(0, max(seconds.max(), 1)), ylim=(0, 1.05))
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.3), ncols=2, frameon=False)
    fig.savefig(folder / 'timeline.png', dpi=150, bbox_inches='tight')
    here = table[table['staff_present'] == 1]
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB), alpha=0.6)
    if len(here):
        dots = ax.scatter(here['x'], here['y'], c=here['frame'] / fps, s=9, cmap='viridis')
        fig.colorbar(dots, label='Seconds', shrink=0.7)
    ax.axis('off')
    fig.savefig(folder / 'path.png', dpi=150, bbox_inches='tight')


def main():
    args = argparse.ArgumentParser(description='Find staff wearing the name tag in an overhead video.')
    args.add_argument('video', type=Path)
    video = args.parse_args().video
    if not video.exists():
        raise SystemExit(f'Video not found: {video}')
    folder = video.with_name(video.stem + '_result')
    folder.mkdir(exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    person_model, tag_model = load('person.onnx'), load('tag.onnx')
    start = time.time()

    rows, first, count = [], None, 0
    for n, frame in frames_of(video):
        first = frame.copy() if first is None else first
        rows += [[n, *p] for p in find_people(person_model, frame)]
        count = n + 1
        progress('1/3 Finding people', count, total)
    if first is None:
        raise SystemExit('The video has no readable frames.')
    print()
    ev = pd.DataFrame(rows, columns=['frame', 'x1', 'y1', 'x2', 'y2', 'person_conf'])
    ev['frame'] = ev['frame'].astype(int)
    ev['track'] = track_people(ev) if len(ev) else []
    ev[['tag_conf', 'tag_x', 'tag_y']] = 0.0, np.nan, np.nan

    todo = ev[moving_rows(ev)] if len(ev) else ev
    todo = dict(list(todo.groupby('frame')))
    for n, frame in frames_of(video):
        if n in todo:
            g = todo[n]
            ev.loc[g.index, ['tag_conf', 'tag_x', 'tag_y']] = find_tags(
                tag_model, frame, g[['x1', 'y1', 'x2', 'y2']].to_numpy())
        progress('2/3 Looking for tags', n + 1, count)
    print()

    proof = find_staff(ev)
    staff = staff_boxes(ev, proof).set_index('frame')
    took = time.time() - start
    table = pd.DataFrame({'frame': range(count)})
    table['time_s'] = (table['frame'] / fps).round(2)
    table['staff_present'] = table['frame'].isin(staff.index).astype(int)
    boxes = staff[['x1', 'y1', 'x2', 'y2']].astype(float).reindex(range(count)).round().astype('Int64')
    table['x'] = ((boxes['x1'] + boxes['x2']) // 2).to_numpy()
    table['y'] = ((boxes['y1'] + boxes['y2']) // 2).to_numpy()
    table['tag_seen'] = table['frame'].isin(proof['frame']).astype(int)
    for c in ['x1', 'y1', 'x2', 'y2']:
        table[c] = boxes[c].to_numpy()
    table.to_csv(folder / 'frames.csv', index=False)

    print('3/3 Making the video and pictures')
    make_video(video, folder / 'staff.mp4', ev, staff, fps, (first.shape[1], first.shape[0]))
    make_pictures(folder, table, first, fps)
    print(f'\nStaff in view on {table["staff_present"].sum()} of {count} frames')
    print(f'Analysis took {took:.0f} s ({took / count * 1000:.0f} ms per frame)')
    print(f'Results are in: {folder}')


if __name__ == '__main__':
    main()
