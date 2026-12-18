# Speech-bubble detector

`detector-v4-s_int8.onnx` is the int8 ONNX export of
[`ogkalu/comic-text-and-bubble-detector`](https://huggingface.co/ogkalu/comic-text-and-bubble-detector),
an RT-DETR-v2 r50vd model fine-tuned on about 11k manga, webtoon, manhua and
western-comic pages. Classes: `0 bubble`, `1 text_bubble`, `2 text_free`.

- Licence: Apache License 2.0 (the model card declares `license: apache-2.0`),
  so the file can be vendored here with this notice.
- Size: 10.6 MB, input 640x640 float32 (rescaled 1/255, no mean/std) plus
  `orig_target_sizes`; outputs `labels`, `boxes`, `scores` for 300 queries.
- Runtime: onnxruntime CPU, already a dependency through
  `rapidocr-onnxruntime`. No ultralytics, no torch, no download at run time.

`mab/bubbles_ml.py` uses it to add balloon rectangles the page detector misses.
`BUBBLE_DETECT=0` turns it off and restores the old behaviour; `BUBBLE_ONNX`
points at another copy of the file.
