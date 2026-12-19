# ARK perception study

Two computer vision exercises based on the Aerial Robotics Kharagpur selection task. This independent, AI-assisted study project has no official affiliation with the club.

## Run the offline tests

Use Python 3.11 or 3.12 in a virtual environment.

```sh
python -m pip install -r requirements.txt
python test_project.py
python meter_demo.py
```

The seven tests cover known translations, flat patches, closest approach, both display polarities, detector decoding, recovery after motion and missing detections.

## Sparse optical flow

[flow/lk.py](flow/lk.py) estimates displacement from local image gradients. It solves a two-variable least-squares problem for each patch, samples fractional positions with bilinear interpolation and rejects matches that drift by two pixels or more on a round trip.

[flow/track.py](flow/track.py) applies the tracker to the original exercise. The regions, colour cues and timestamps are specific to that footage. The clip is excluded. With a local copy and OpenCV installed, run `python flow/track.py "Optical Flow Task.mp4"`. The common view spans frames 154 to 222, or 68 transitions. [tracks.csv](flow/results/tracks.csv) contains the original numeric trajectory estimates. The forecast assumes constant velocity over the fitting window.

## Seven-segment display

[meter/reader.py](meter/reader.py) samples seven brightness regions per digit. It reuses positions while the camera is stable and requests new positions when the panel moves.

The demo renders 120 synthetic frames. It changes the value every 30 frames and shifts the panel by 30 pixels at frame 60. The expected trace contains 116 correct readings and four settling frames with no reading. The script writes `meter/demo.csv` and `meter/demo.png`.

Known boxes isolate decoding and motion recovery. These results do not measure detector accuracy or performance on hardware. The optional training and edge inference dependencies are listed under `meter/`. The repository excludes training data, weights, private reports and third-party footage.
