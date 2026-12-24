import argparse
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.optimize import linear_sum_assignment

matplotlib.use('Agg')
import matplotlib.pyplot as plt

MODEL_DIR = Path(__file__).resolve().parent / 'models'
BOX = ['x1', 'y1', 'x2', 'y2']

# Models
PERSON_SIZE = 640
PERSON_CONF = 0.10
MIN_PERSON_PX = 35
TAG_SIZE = 320
TAG_CONF = 0.05
NMS_IOU = 0.50

# Tracking
HIGH_CONF = 0.40
NEW_TRACK_CONF = 0.50
HIGH_MATCH_IOU = 0.2
LOW_MATCH_IOU = 0.4
MAX_LOST_FRAMES = 6

# Staff rule: enough confident tag sightings in a short window, while tag and person both move
STAFF_TAG_CONF = 0.60
MIN_SIGHTINGS = 4
WINDOW = 25
MIN_TRAVEL_PX = 30
MAX_GAP = 25


def load_model(name):
    path = MODEL_DIR / name
    if not path.exists():
        raise SystemExit(f'Model not found: {path}')
    return ort.InferenceSession(str(path), providers=['CPUExecutionProvider'])


def run_model(model, images, conf):
    """Return an array of [x1, y1, x2, y2, score] for each image."""
    batch = np.stack(images)[..., ::-1]  # BGR to RGB
    batch = batch.transpose(0, 3, 1, 2).astype(np.float32) / 255
    output = model.run(None, {model.get_inputs()[0].name: np.ascontiguousarray(batch)})[0]

    results = []
    for pred in output.transpose(0, 2, 1):
        pred = pred[pred[:, 4] >= conf]
        if len(pred) == 0:
            results.append(np.zeros((0, 5)))
            continue
        top_left = pred[:, :2] - pred[:, 2:4] / 2
        size = pred[:, 2:4]
        scores = pred[:, 4]
        keep = cv2.dnn.NMSBoxes(np.hstack([top_left, size]).tolist(), scores.tolist(), conf, NMS_IOU)
        keep = np.array(keep).flatten().astype(int)
        results.append(np.column_stack([top_left[keep], top_left[keep] + size[keep], scores[keep]]))
    return results


def detect_people(model, frame):
    height, width = frame.shape[:2]
    scale = PERSON_SIZE / max(height, width)
    new_w, new_h = round(width * scale), round(height * scale)
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    # The model needs sides that are a multiple of 32
    pad_w, pad_h = -new_w % 32, -new_h % 32
    left, top = pad_w // 2, pad_h // 2
    padded = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                                cv2.BORDER_CONSTANT, value=(114, 114, 114))

    people = run_model(model, [padded], PERSON_CONF)[0]
    people[:, [0, 2]] = np.clip((people[:, [0, 2]] - left) / scale, 0, width)
    people[:, [1, 3]] = np.clip((people[:, [1, 3]] - top) / scale, 0, height)
    shortest_side = np.minimum(people[:, 2] - people[:, 0], people[:, 3] - people[:, 1])
    return people[shortest_side >= MIN_PERSON_PX]


def crop_person(frame, box, margin=0.1):
    """Zoom in on one person. Also returns what is needed to map a point back to the frame."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = box
    dx, dy = margin * (x2 - x1), margin * (y2 - y1)
    crop_x, crop_y = int(max(0, x1 - dx)), int(max(0, y1 - dy))
    crop = frame[crop_y:int(min(height, y2 + dy)), crop_x:int(min(width, x2 + dx))]

    scale = TAG_SIZE / max(crop.shape[:2])
    crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)[:TAG_SIZE, :TAG_SIZE]
    h, w = crop.shape[:2]
    left, top = (TAG_SIZE - w) // 2, (TAG_SIZE - h) // 2
    image = np.full((TAG_SIZE, TAG_SIZE, 3), 114, np.uint8)
    image[top:top + h, left:left + w] = crop
    return image, (scale, left, top, crop_x, crop_y)


def detect_tags(model, frame, boxes):
    """Return (score, x, y) of the best tag on each person."""
    crops = [crop_person(frame, box) for box in boxes]
    detections = run_model(model, [image for image, _ in crops], TAG_CONF)

    tags = []
    for found, (_, (scale, left, top, crop_x, crop_y)) in zip(detections, crops):
        if len(found) == 0:
            tags.append((0.0, np.nan, np.nan))
            continue
        x1, y1, x2, y2, score = found[found[:, 4].argmax()]
        tag_x = ((x1 + x2) / 2 - left) / scale + crop_x
        tag_y = ((y1 + y2) / 2 - top) / scale + crop_y
        tags.append((score, tag_x, tag_y))
    return tags


def box_area(boxes):
    return (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])


def iou_matrix(a, b):
    a = np.asarray(a, float)[:, None]
    b = np.asarray(b, float)[None]
    w = np.clip(np.minimum(a[..., 2], b[..., 2]) - np.maximum(a[..., 0], b[..., 0]), 0, None)
    h = np.clip(np.minimum(a[..., 3], b[..., 3]) - np.maximum(a[..., 1], b[..., 1]), 0, None)
    overlap = w * h
    return overlap / (box_area(a) + box_area(b) - overlap)


def iou(a, b):
    return iou_matrix([a], [b])[0, 0]


def distance_covered(points):
    """Diagonal of the area that the points span."""
    return np.hypot(*np.ptp(points, axis=0))


class Track:
    def __init__(self, track_id, box, frame):
        self.id = track_id
        self.box = box
        self.speed = np.zeros(2)
        self.last_seen = frame

    def predict(self, frame):
        return self.box + np.tile(self.speed, 2) * (frame - self.last_seen)

    def update(self, box, frame):
        shift = ((box[:2] + box[2:]) - (self.box[:2] + self.box[2:])) / 2
        self.speed = 0.6 * self.speed + 0.4 * shift / (frame - self.last_seen)
        self.box = box
        self.last_seen = frame


def match_tracks(tracks, boxes, frame, min_iou):
    """Pair tracks with boxes by overlap. Returns (track index, box index) pairs."""
    if not tracks or len(boxes) == 0:
        return []
    overlap = iou_matrix([t.predict(frame) for t in tracks], boxes)
    return [(i, j) for i, j in zip(*linear_sum_assignment(-overlap)) if overlap[i, j] >= min_iou]


def track_people(people):
    """Give each person one ID across frames, in the style of ByteTrack.

    Confident boxes are matched first. Weak boxes can only continue a track, not start one.
    """
    ids = np.full(len(people), -1)
    boxes = people[BOX].to_numpy(float)
    conf = people['person_conf'].to_numpy()
    rows_by_frame = people.groupby('frame').indices
    tracks, next_id = [], 0

    for frame in range(people['frame'].max() + 1):
        rows = rows_by_frame.get(frame, np.array([], int))
        strong = rows[conf[rows] >= HIGH_CONF]
        weak = rows[conf[rows] < HIGH_CONF]

        unmatched = tracks
        for group, min_iou in [(strong, HIGH_MATCH_IOU), (weak, LOW_MATCH_IOU)]:
            pairs = match_tracks(unmatched, boxes[group], frame, min_iou)
            for i, j in pairs:
                unmatched[i].update(boxes[group[j]], frame)
                ids[group[j]] = unmatched[i].id
            matched = {i for i, _ in pairs}
            unmatched = [t for i, t in enumerate(unmatched) if i not in matched]

        tracks = [t for t in tracks if frame - t.last_seen <= MAX_LOST_FRAMES]
        for row in strong:
            if ids[row] == -1 and conf[row] >= NEW_TRACK_CONF:
                tracks.append(Track(next_id, boxes[row], frame))
                ids[row] = next_id
                next_id += 1
    return ids


def is_moving(people):
    """Only people who move can be staff, so everyone else can skip the slow tag check."""
    centres = np.column_stack([(people['x1'] + people['x2']) / 2, (people['y1'] + people['y2']) / 2])
    frames = people['frame'].to_numpy()
    moving = np.zeros(len(people), bool)
    for track, rows in people.groupby('track').indices.items():
        if track == -1:
            continue
        for row in rows:
            nearby = rows[np.abs(frames[rows] - frames[row]) < WINDOW]
            moving[row] = distance_covered(centres[nearby]) >= MIN_TRAVEL_PX
    return moving


def assign_tags(people, same_tag_px=20):
    """Keep confident tags. If two boxes overlap the same tag, the most centred box gets it."""
    tags = people[(people['tag_conf'] >= STAFF_TAG_CONF) & (people['track'] >= 0)].copy()
    tags['cx'] = (tags['x1'] + tags['x2']) / 2
    tags['cy'] = (tags['y1'] + tags['y2']) / 2
    tags['offset'] = np.hypot((tags['tag_x'] - tags['cx']) / (tags['x2'] - tags['x1']),
                              (tags['tag_y'] - tags['cy']) / (tags['y2'] - tags['y1']))
    keep = []
    for _, group in tags.sort_values('offset').groupby('frame'):
        taken = []
        for tag in group.itertuples():
            if all(np.hypot(tag.tag_x - x, tag.tag_y - y) > same_tag_px for x, y in taken):
                taken.append((tag.tag_x, tag.tag_y))
                keep.append(tag.Index)
    return tags.loc[keep]


def find_staff(people):
    """Return the (track, frame) sightings that prove a track is staff."""
    sightings = set()
    for track, group in assign_tags(people).sort_values('frame').groupby('track'):
        frames = group['frame'].to_numpy()
        tag = group[['tag_x', 'tag_y']].to_numpy(float)
        body = group[['cx', 'cy']].to_numpy(float)
        for start in frames:
            window = (frames >= start) & (frames < start + WINDOW)
            if window.sum() < MIN_SIGHTINGS:
                continue
            # Chairs and keyboards can look like a tag, but they stay where they are
            if min(distance_covered(tag[window]), distance_covered(body[window])) >= MIN_TRAVEL_PX:
                sightings.update((track, frame) for frame in frames[window])
    return pd.DataFrame(sorted(sightings), columns=['track', 'frame'])


def is_swap(frames, boxes, i, still_px=15, min_iou=0.35):
    """True if the track jumps to or from a person sitting still between rows i and i + 1."""
    if iou(boxes[i], boxes[i + 1]) >= min_iou:
        return False
    centres = (boxes[:, :2] + boxes[:, 2:]) / 2
    before = centres[(frames <= frames[i]) & (frames > frames[i] - WINDOW)]
    after = centres[(frames >= frames[i + 1]) & (frames < frames[i + 1] + WINDOW)]
    return any(len(c) >= WINDOW * 0.6 and distance_covered(c) < still_px for c in (before, after))


def fill_gaps(staff):
    """Draw a straight line between boxes when a few frames are missing."""
    filled = staff.reindex(range(staff.index.min(), staff.index.max() + 1))
    for a, b in zip(staff.index[:-1], staff.index[1:]):
        if 1 < b - a <= MAX_GAP:
            filled.loc[a:b] = np.linspace(staff.loc[a], staff.loc[b], b - a + 1)
    return filled.dropna()


def label_staff(people, sightings):
    """Label the whole track of each staff member, stopping where the tracker swapped people."""
    parts = []
    for track, seen in sightings.groupby('track'):
        group = people[people['track'] == track].sort_values('frame')
        frames = group['frame'].to_numpy()
        boxes = group[BOX].to_numpy(float)
        first = np.searchsorted(frames, seen['frame'].min())
        last = np.searchsorted(frames, seen['frame'].max())
        while first > 0 and not is_swap(frames, boxes, first - 1):
            first -= 1
        while last < len(group) - 1 and not is_swap(frames, boxes, last):
            last += 1
        parts.append(group.iloc[first:last + 1].assign(sightings=len(seen)))

    if not parts:
        return pd.DataFrame(columns=BOX, dtype=float)

    # One box per frame: the track with the most tag sightings wins
    staff = pd.concat(parts).sort_values(['frame', 'sightings'], ascending=[True, False])
    staff = staff.drop_duplicates('frame').set_index('frame')[BOX]
    return fill_gaps(staff)


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        yield index, frame
        index += 1
    cap.release()


def show_progress(label, done, total):
    if done % 25 == 0 or done == total:
        print(f'\r{label}: {done}/{total} frames', end='', flush=True)


def analyse(video):
    """Run both models over the video. Returns one row per person per frame."""
    person_model = load_model('person.onnx')
    tag_model = load_model('tag.onnx')
    cap = cv2.VideoCapture(str(video))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    rows, total = [], 0
    for index, frame in read_frames(video):
        rows += [[index, *person] for person in detect_people(person_model, frame)]
        total = index + 1
        show_progress('Finding people', total, expected)
    print()
    if total == 0:
        raise SystemExit(f'Could not read the video: {video}')

    people = pd.DataFrame(rows, columns=['frame', *BOX, 'person_conf']).astype({'frame': int})
    people[['tag_conf', 'tag_x', 'tag_y']] = 0.0, np.nan, np.nan
    if people.empty:
        people['track'] = pd.Series(dtype=int)
        return people, total

    people['track'] = track_people(people)
    to_check = dict(list(people[is_moving(people)].groupby('frame')))
    for index, frame in read_frames(video):
        if index in to_check:
            group = to_check[index]
            people.loc[group.index, ['tag_conf', 'tag_x', 'tag_y']] = detect_tags(
                tag_model, frame, group[BOX].to_numpy())
        show_progress('Looking for tags', index + 1, total)
    print()
    return people, total


def build_table(staff, sightings, total, fps):
    boxes = staff.reindex(range(total)).round().astype('Int64')
    frames = boxes.index.to_series()
    return pd.DataFrame({
        'frame': frames,
        'time_s': (frames / fps).round(2),
        'staff_present': frames.isin(staff.index).astype(int),
        'x': (boxes['x1'] + boxes['x2']) // 2,
        'y': (boxes['y1'] + boxes['y2']) // 2,
        'tag_seen': frames.isin(sightings['frame']).astype(int),
        **boxes,
    })


def save_video(video, target, people, staff, fps):
    others = dict(list(people[people['person_conf'] >= HIGH_CONF].groupby('frame')))
    writer, trail = None, []
    for index, frame in read_frames(video):
        height, width = frame.shape[:2]
        if writer is None:
            writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height + 40))

        staff_box = staff.loc[index].astype(int).tolist() if index in staff.index else None
        if index in others:
            for box in others[index][BOX].astype(int).to_numpy().tolist():
                if staff_box is None or iou(box, staff_box) < 0.45:
                    cv2.rectangle(frame, box[:2], box[2:], (190, 190, 190), 1)

        text, colour = 'no staff', (180, 180, 180)
        if staff_box:
            x1, y1, x2, y2 = staff_box
            x, y = (x1 + x2) // 2, (y1 + y2) // 2
            trail.append((index, (x, y)))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 3)
            text, colour = f'STAFF at x={x}, y={y}', (0, 220, 0)

        trail = [point for point in trail if index - point[0] <= 50]
        for (frame_a, a), (frame_b, b) in zip(trail[:-1], trail[1:]):
            if frame_b - frame_a == 1:
                cv2.line(frame, a, b, (0, 220, 255), 2)

        caption = np.full((40, width, 3), 30, np.uint8)
        cv2.putText(caption, f'Frame {index}   {index / fps:.2f} s   {text}', (12, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
        writer.write(np.vstack([caption, frame]))
    writer.release()


def save_timeline(table, target, fps):
    seconds = table['frame'] / fps
    seen = seconds[table['tag_seen'] == 1]
    fig, ax = plt.subplots(figsize=(12, 2.4))
    ax.fill_between(seconds, 0, table['staff_present'], step='mid', color='#2e9e5b', label='Staff in view')
    ax.plot(seen, np.full(len(seen), 0.5), '|', color='black', ms=14, label='Tag seen')
    ax.set(xlabel='Seconds', yticks=[], xlim=(0, max(seconds.max(), 1)), ylim=(0, 1.05))
    ax.legend(loc='upper left', bbox_to_anchor=(0, 1.3), ncols=2, frameon=False)
    fig.savefig(target, dpi=150, bbox_inches='tight')
    plt.close(fig)


def save_path(table, background, target, fps):
    present = table[table['staff_present'] == 1]
    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.imshow(cv2.cvtColor(background, cv2.COLOR_BGR2RGB), alpha=0.6)
    if len(present):
        dots = ax.scatter(present['x'], present['y'], c=present['frame'] / fps, s=9, cmap='viridis')
        fig.colorbar(dots, label='Seconds', shrink=0.7)
    ax.axis('off')
    fig.savefig(target, dpi=150, bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Find staff wearing the name tag in an overhead video.')
    parser.add_argument('video', type=Path)
    video = parser.parse_args().video
    if not video.exists():
        raise SystemExit(f'Video not found: {video}')

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    cap.release()

    start = time.time()
    people, total = analyse(video)
    sightings = find_staff(people)
    staff = label_staff(people, sightings)
    elapsed = time.time() - start

    print('Saving results')
    folder = video.with_name(f'{video.stem}_result')
    folder.mkdir(exist_ok=True)
    table = build_table(staff, sightings, total, fps)
    table.to_csv(folder / 'frames.csv', index=False)
    save_video(video, folder / 'staff.mp4', people, staff, fps)
    save_timeline(table, folder / 'timeline.png', fps)
    _, first_frame = next(read_frames(video))
    save_path(table, first_frame, folder / 'path.png', fps)

    print(f'Staff in view on {len(staff)} of {total} frames')
    print(f'Analysis took {elapsed:.0f} s ({elapsed / total * 1000:.0f} ms per frame)')
    print(f'Results saved to {folder}')


if __name__ == '__main__':
    main()
