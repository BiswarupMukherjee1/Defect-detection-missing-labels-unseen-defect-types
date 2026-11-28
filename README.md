# Defect-detection-missing-labels-unseen-defect-types

### Patch-based leather inspection:

1. **Resolution.** How much detection performance is lost when the image is downscaled before patch extraction?
2. **Review ranking.** When a reviewer re-checks a small share of the patches classified as defect-free, which ranking
   finds the missed defects fastest?
3. **Miss-rate guarantee.** How many labelled defects, a validation set should contain to guarantee a maximum miss rate?
4. **Incomplete annotations.** What is the effect of unlabelled defects in the training data, and can the model help
   find them?
5. **Unseen defect types.** Is a defect type absent from training still detected, and does an anomaly score help?

**Data.** MVTec AD, *leather* category (Bergmann et al., 2019): 245 defect-free training images and 124 test images,
92 of which contain defects of five types (color, cut, fold, glue, poke), all at 1024 × 1024 pixels with pixel-level
defect masks. Licence: CC BY-NC-SA 4.0.

**Approach.** Each image is divided into 8 × 8 patches of 128 × 128 pixels. A patch is labelled *defective* if it
contains at least 16 defect pixels; patches with fewer defect pixels are excluded as ambiguous. Patches are encoded by a frozen DINOv2 ViT-S/14 network (Oquab et al., 2023), and a small
ensemble of logistic-regression classifiers is trained on these features. All splits are made at image level and
repeated with ten random seeds.
