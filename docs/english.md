# RowGuard RGB-D

Version 0.4.0 adds an offline comparison viewer. After the counting example below, run `python -m rowguard.compare outputs/demo-source --groups left --out outputs/demo-compare` and open `outputs/demo-compare/left/index.html`. The default compares OpenCV tracks with detections on a stitched panorama. Add `--tomato-acl` for the optional frame-level model comparison. See the [method and limitations](comparison.zh-CN.md).

RowGuard joins rectified, horizontally translated RGB-D views and audits fruit tracks in row panoramas. You can also use the repair stage with an existing registration. It uses NumPy and OpenCV on CPU. The default pipeline runs offline. The optional pretrained detector downloads a version-pinned ONNX file on first use.

For a registered strip, install `.[scanline,yolo]` and run `python -m rowguard.sweep captures --groups left --yolo models/main.pt --consensus-weights models/prior.pt --out outputs/review`. Supply two trusted single-class tomato checkpoints, or omit the second model for single-model inference. The [validation guide](consensus.zh-CN.md) covers image-level scoring and the limits of track and panorama agreement. The field data and private weights stay local.

## Count tomatoes by camera group

Track visible fruit across overlapping frames, then report red, orange, yellow and green counts separately for the left, right and left 4K groups. The local HTML report links each ID to a source crop and observation records. The built-in detector runs on CPU. An optional local tomato-only ONNX detector can replace its proposals.

```bash
python -m pip install ".[count]"
python -c "from rowguard.demo import fixture; fixture('outputs/demo-source/left/registered')"
python count_tomatoes.py outputs/demo-source --groups left --out outputs/demo-count
```

Open `outputs/demo-count/report.html`. The synthetic scene has four targets. Volume estimation requires calibrated camera intrinsics and measured depth. Estimated mass also requires a density or paired volume and weight samples. Only eligible fruit contribute to the reported weight. Accuracy on field data requires separate validation. See the [Chinese manual](count.zh-CN.md) and [method notes](technical.zh-CN.md).

To try the pretrained YOLO11n tomato detector, run `python -m rowguard.detector_demo --out outputs/detector-demo`. This command fetches the verified weights and a public CC0 test photo. Use `--tomato-acl` with `rowguard count` to run that detector on local frames. For an aligned RGB-D sweep with known horizontal offsets, `python -m rowguard.prepare` converts the input CSV to a strip manifest. The count option `--from-strips` runs stitching and counting together. See [detector setup and limitations](detectors.md) and [CSV format](format.md).

## Five-view scanline example

![Five uncropped views and the complete 1132 by 1280 panorama](row-showcase.png)

[Full preview](row-five.png) · [Depth-limited foreground](row-strict.png) · [Joint geometry comparison](row-pair.png) · [Rim comparison](row-edges.png) · [Pipeline and camera assumptions](scanline.md)

Install the SciPy and Numba extras with `python -m pip install ".[scanline]"`. Run `python -m rowguard.scanline_demo --out example-frames` and `python -m rowguard scanline example-frames/strip.json --out example-run` to process synthetic frames. The scanline path adds optical flow, global association and seam rerouting. The preview includes disputed pixels for inspection. Use the strict mask together with the depth provenance map for analysis.

## Try it

```bash
python -m pip install .
rowguard demo --out demo-run
python -m unittest discover -s tests -v
```

![Synthetic masked fruit with a depth error, highlighted repair and resulting silhouette](synthetic.png)

The demo generates five overlapping views. It runs two separate examples, a known-offset strip stitch and a calibrated repair of a 49-pixel notch. Look for `demo-run/repaired/strict.png`, `events.png` and `audit.csv`. The tests check exact recovery against synthetic ground truth, ID invariance, depth bounds and geometric safeguards.

## Your data

Use `demo-run/fixture/strip.json` as a template. Each view supplies an RGB image, a registered uint16 depth image in millimetres, a uint8 source map and a horizontal left-edge pixel offset called `origin`. Zero depth is invalid. Source 1 means measured, 2 projected, and 3 or higher inferred. Omitted sources are unknown and cannot provide measurement evidence. Frames must have equal dimensions, distinct monotone offsets and overlap. Camera motion estimation and calibration must be performed upstream.

```bash
rowguard stitch strip.json --out outputs/base
rowguard run outputs/base/input.json --out outputs/repair --near-mm 0 --far-mm 1200 --detect
```

Use a new output folder per run. The depth band is inclusive. Strict output can include estimated depths. The preview may retain additional conflict pixels from an upstream mask. Use PNG for measurements.

For an existing panorama, see `demo-run/fixture/input.json` and the [schema with examples](format.md). The optional calibrated pipeline uses an inverse coordinate field to detect anisotropic resampling. The baseline stitcher uses integer translations and a minimum-cost seam. It does not create a dense camera map. Two-view supplemental candidates are review-only. The detector is intended for small, bright, compact fruit under inspection lighting. Similar-looking fruit, long occlusions, camera rotations, and large parallax need manual review. The output does not certify one-to-one fruit counts.

See the [validation notes](validation.md) for test scope and remaining risks. The raw greenhouse sequence is private. No redistribution license has been selected.
