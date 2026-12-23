# Staff identification from an overhead camera

Finds the frames where a staff member (someone wearing the name tag) is present in an overhead video, and gives their x, y position in each of those frames.

The two models are already trained, so there is nothing to train. It runs on a normal laptop, with no GPU. Internet is only needed for the install.

## Run it

You need Python 3 and a video file.

```
pip install -r requirements.txt
python detect_staff.py video.mp4
```

On Windows, if `python` is not found, use:

```
py -m pip install -r requirements.txt
py detect_staff.py video.mp4
```

The sample video (54 seconds) takes about 2 minutes on my laptop.

## What you get

The results are saved in a new folder next to the video, called `<video name>_result`:

| File | What it shows |
| --- | --- |
| `frames.csv` | For every frame: staff present (1 or 0), x, y, the box, and whether the tag was seen |
| `staff.mp4` | The video with the staff member marked |
| `timeline.png` | When staff are present |
| `path.png` | Where they walked |

x and y are in pixels from the top left of the frame, taken at the centre of the person's box.

## How it works

The tag is only about 15 pixels wide and is hidden in most frames, so checking each frame alone is not enough.

1. **Find and follow people.** Every person in each frame is found and followed with one ID.
2. **Look for the tag.** The program zooms in on the people who move and looks for the tag.
3. **Decide who is staff.** A person is staff if the tag is seen at least 4 times within 25 frames (1 second) while both the tag and the person move.
4. **Label the whole walk.** That person stays labelled as staff while they are followed, including when the tag is hidden.

## Results on the sample video

Staff are present in **frames 340 to 1255**, which is 916 of 1,341 frames.

![When staff are present](sample_result/timeline.png)

The full result for every frame, with x and y, is in [`sample_result/frames.csv`](sample_result/frames.csv).

| All 1,341 frames | System says staff | System says no staff |
| --- | --- | --- |
| **Staff present** | TP: 911 | FN: 0 |
| **No staff** | FP: 5 | TN: 425 |

Precision is 99.5% and recall is 100%. These scores are optimistic, because the rules were tuned on this same video. On a walk that was not used to train the person model, it found the person in 96.6% of frames.

## The two models

- **`person.onnx` (YOLO26n)** finds people. It learned from the boxes of a larger model, YOLO26m, using frames turned to different angles plus everyday photos of people from COCO.
- **`tag.onnx`** finds the name tag. It learned from drawn tags pasted onto people, then was trained again with its own mistakes added.

## Assumptions and limits

- Staff means wearing the tag. A staff member at a desk with no tag visible is not counted.
- A staff member who never moves could be missed.
- The timing and distance rules were set for a 25 fps, 960 x 720 video. Other sizes and speeds may need them adjusted at the top of `detect_staff.py`.
- It has only been tested on the one sample video.

## Files

```
detect_staff.py      the program
requirements.txt     packages to install
models/
  person.onnx        finds people
  tag.onnx           finds the name tag
sample_result/
  frames.csv         the result for every frame of the sample video
  timeline.png       when staff are present
```

The marked video (`staff.mp4`) and the path picture (`path.png`) are sent separately by email, because they show FootfallCam's footage.
