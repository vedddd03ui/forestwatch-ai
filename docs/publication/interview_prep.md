# Interview questions and concise answers
1. **Why U-Net?** Encoder–decoder with skip connections gives pixel-accurate masks from modest data; skips preserve fine boundaries. No pretrained encoder because inputs are 8-channel multispectral.
2. **Which Sentinel-2 bands and why?** B02/B03/B04 visible, B08 NIR (vegetation), B11/B12 SWIR (moisture/burn/soil); SWIR 20 m resampled to 10 m; plus NDVI and NBR.
3. **How do you mask clouds?** Scene Classification Layer: drop nodata, saturated, shadow, cloud, cirrus, snow; dilate cloud classes a few pixels; exclude scenes with too few valid pixels.
4. **What is weak supervision here?** WorldCover tree cover is map-derived, noisy and not a forest definition; metrics against it measure agreement, so independent validation is needed.
5. **What is spatial leakage and how is it handled?** Neighbouring patches are correlated; I split by geographic blocks with a buffer and recommend testing on a separate region.
6. **How is change detected?** forest_t1 AND NOT forest_t2 on pixels valid in both, optional temporal persistence, minimum mapping unit; it's a candidate, not proof.
7. **Why CRS matters?** Areas need a metric projection (UTM) or geodesic maths; all rasters must share CRS/transform; areas come from the real affine transform.
8. **How is area computed?** Polygon area in the UTM CRS (pixel area from the transform), converted to ha/km²; never an assumed resolution.
9. **How do you evaluate?** Precision/recall/F1/IoU and confusion matrix on held-out blocks/regions; change agreement against Hansen; none run yet in this repo.
10. **Main scientific limitations?** Tree cover ≠ forest, phenology, clouds, harvest/fire, weak labels, no calibrated probabilities, single sensor/season.
