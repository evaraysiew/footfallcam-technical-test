# Staff detector

Finds staff wearing the name tag in an overhead video.

## What you need

- Python 3
- A video file

No GPU is needed, and the models are already trained.

## How to run it

1. Download this repo and open a terminal in the folder.

2. Install the packages (only once, needs internet):

   ```
   pip install -r requirements.txt
   ```

3. Put your video in the folder and run:

   ```
   python detect_staff.py video.mp4
   ```

   Replace `video.mp4` with your video's name.

On Windows, if `pip` or `python` is not found, use `py -m pip install -r requirements.txt` and `py detect_staff.py video.mp4`.

## Where to find the results

A new folder called `<video name>_result` appears next to the video:

- `frames.csv`: staff present (1 or 0) and x, y for every frame
- `staff.mp4`: the video with the staff member marked
- `timeline.png`: when staff are present
- `path.png`: where they walked
