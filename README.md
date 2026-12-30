# Underwater image enhancement

Does a simple color correction help enough to justify applying it to every image? I compared gray-world white balance with leaving the input alone on 515 paired EUVP test images.

| RGB structural similarity | Mean SSIM |
|---|---:|
| Original input | 0.8022 |
| Gray-world correction | 0.7933 |

**266 pairs improved and 249 got worse.** The mean fell by 0.0088 even though slightly more than half the pairs improved. The gains were smaller on average than the losses. A useful follow-up is to measure whether the initial color cast predicts when correction helps, using separate development data.

## Reproduce the comparison

Use Python 3.12 and the [EUVP dataset](https://irvlab.dl.umn.edu/resources/euvp-dataset). Point the script at the folder containing matching files in `Inp/` and `GTr/`.

```bash
python -m pip install -r requirements-eval.txt
python -m unittest -v
python evaluate.py /path/to/test_samples --csv scores.csv
```

Each color channel is scaled toward the mean of the three channel averages. Zero-mean channels stay unchanged. Results are rounded and clipped to 8-bit RGB. The script computes channel-averaged SSIM at the original resolution, then gives each image equal weight. It stops on unmatched filenames or mismatched dimensions.

## Other approaches in this repository

The earlier [OpenCV pipeline](final_pipeline/image_processing_pipeline.py) combines denoising, color correction and contrast enhancement. The [conditional GAN](final_pipeline/gan_trainA_trainB.py) learns from paired training images. The [sequential experiment](final_pipeline/sequential_pipeline.py) passes processed inputs to a trained generator.

These are research scripts with separate dependencies and local dataset paths. The comparison above only measures the two parameter-free baselines. It makes no claim about GAN performance or downstream object detection. SSIM measures agreement with a reference image, which can differ from a diver’s visual preference.
