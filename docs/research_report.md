# Technical report: ForestWatch AI (engineering implementation)
**Status (v0.2):** implementation and software tests complete; **no experiments on real data have been run**, so Results are intentionally empty. No independent validation exists.

## 1. Research question and problem definition
Can open Sentinel-2 L2A time series plus weak map-derived labels support a reproducible screening workflow for candidate tree-cover loss, and how closely do its candidates agree with independent loss references? Target: pixels that are tree cover at date t1 and not at t2 (potential forest cover loss), not deforestation attribution.

## 2. Related approaches
U-Net semantic segmentation [1]; global tree-cover change mapping from Landsat [2]; global 10 m land cover products (WorldCover [3], Dynamic World [4]); siamese/FCN change detection [5]; Sentinel-2 mission and Sen2Cor processing [6,7]; Dice-based losses [8]; spatial cross-validation [9]; AdamW [10].

## 3. Datasets
See `docs/data_sources.md`. Training labels: WorldCover tree cover (weak). Reference: Hansen lossyear (context). Independent ground truth: not available in this work.

## 4. Preprocessing, model, training, evaluation
See `docs/methodology.md` and `docs/model_card.md`. Evaluation tiers (A weak-label agreement, B spatially held-out weak-label agreement, C limited independent reference comparison) are defined in `docs/validation.md`; they are not interchangeable and only tier C uses a source independent of the training labels. Training imagery is restricted to the label year. Hansen annual loss is used only for calendar years lying entirely between the two acquisitions; years containing an acquisition are excluded and the evaluation is reported unavailable when no year qualifies (`docs/methodology.md`).

## 5. Results
None. (Any numbers must be copied from `outputs/evaluation/*.json` of a real run.)

## 6. Error analysis (planned)
Stratify false positives by SCL neighbourhood (cloud edge), NDVI seasonality, patch size and land-cover class; inspect samples visually.

## 7. Limitations, reproducibility, ethics
Limitations: `docs/limitations.md`. Reproducibility: fixed seeds, config files, checkpoint metadata, dataset metadata JSON; GPU nondeterminism may remain. Ethics: candidates can mislabel communities' land use (shifting cultivation, plantations, permitted harvest); outputs must not be used to accuse individuals or as legal evidence without field verification.

## 8. Future work
Independent validation sites and photo-interpreted samples, Sentinel-1 fusion, calibration, time-series models.

## 9. Positioning
An engineering implementation and evaluation framework; no novelty claim.

## References
*Recalled from memory; the sandbox could not reach DOI resolvers, so verify each before publishing.*
1. Ronneberger, Fischer, Brox (2015). U-Net. MICCAI. doi:10.1007/978-3-319-24574-4_28 (arXiv:1505.04597)
2. Hansen et al. (2013). High-resolution global maps of 21st-century forest cover change. Science 342:850–853. doi:10.1126/science.1244693 (confirmed in dataset documentation pages found during search)
3. Zanaga et al. ESA WorldCover 10 m 2021 v200. doi:10.5281/zenodo.7254221
4. Brown et al. (2022). Dynamic World. Scientific Data 9:251. doi:10.1038/s41597-022-01307-4
5. Daudt, Le Saux, Boulch (2018). Fully convolutional siamese networks for change detection. ICIP. arXiv:1810.08462
6. Drusch et al. (2012). Sentinel-2: ESA's optical high-resolution mission. Remote Sensing of Environment 120:25–36. doi:10.1016/j.rse.2011.11.026
7. Main-Knorn et al. (2017). Sen2Cor for Sentinel-2. Proc. SPIE 10427. doi:10.1117/12.2278218
8. Milletari, Navab, Ahmadi (2016). V-Net. 3DV. doi:10.1109/3DV.2016.79
9. Roberts et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical or phylogenetic structure. Ecography 40:913–929. doi:10.1111/ecog.02881
10. Loshchilov, Hutter (2019). Decoupled weight decay regularization (AdamW). ICLR. arXiv:1711.05101
