# Record of modifications v0.1.0 -> v0.2.0

```
 .gitattributes                                 |   5 ++
 .github/workflows/tests.yml                    |  18 ++++-
 CITATION.cff                                   |   2 +-
 README.md                                      |  25 ++++--
 RELEASE_NOTES.md                               |  25 ++++++
 app.py                                         |  10 +--
 config/default.yaml                            |   6 +-
 docs/data_sources.md                           |   4 +-
 docs/deployment.md                             |   2 +-
 docs/limitations.md                            |  23 +++---
 docs/methodology.md                            |  15 +++-
 docs/model_card.md                             |   7 +-
 docs/publication/github_publish.md             |   8 +-
 docs/publication/linkedin_post.md              |   4 +-
 docs/publication/resume_entry.md               |   2 +-
 docs/research_report.md                        |   4 +-
 docs/stac_assumptions.md                       |  21 +++++
 docs/validation.md                             |  27 +++++--
 docs/windows_setup.md                          |  48 +++++++++++
 pyproject.toml                                 |   4 +-
 requirements.txt                               |   2 +-
 scripts/check_data_access.py                   |  17 +++-
 scripts/download_data.py                       |   2 +-
 scripts/evaluate_model.py                      |  33 +++++---
 src/forestwatch/__init__.py                    |   2 +-
 src/forestwatch/config.py                      |  12 ++-
 src/forestwatch/data/catalog.py                |   9 +++
 src/forestwatch/data/download.py               |  20 +++--
 src/forestwatch/data/prepare.py                |  77 ++++++++++++++----
 src/forestwatch/data/preprocessing.py          |  76 +++++++++++++----
 src/forestwatch/data/reference.py              | 108 +++++++++++++++++++++++++
 src/forestwatch/geospatial/export.py           |   4 +-
 src/forestwatch/geospatial/geometry.py         |   2 +-
 src/forestwatch/models/evaluate.py             |   2 +-
 src/forestwatch/models/inference.py            |   4 +-
 src/forestwatch/models/train.py                |   6 +-
 src/forestwatch/pipeline.py                    |  12 ++-
 src/forestwatch/visualization/maps.py          |   2 +-
 tests/conftest.py                              |   6 ++
 tests/test_affine_and_geometry_known_values.py |  54 +++++++++++++
 tests/test_config.py                           |   2 +-
 tests/test_consistency_and_portability.py      |  63 +++++++++++++++
 tests/test_dataset_training.py                 |   2 +-
 tests/test_exports.py                          |   4 +-
 tests/test_geospatial.py                       |   2 +-
 tests/test_pipeline.py                         |   6 +-
 tests/test_prepare.py                          |  90 ++++++++++++++++-----
 tests/test_preprocessing.py                    |   4 +-
 tests/test_reference_hansen.py                 |  80 ++++++++++++++++++
 tests/test_reflectance_and_catalog_meta.py     |  52 ++++++++++++
 50 files changed, 872 insertions(+), 143 deletions(-)
```

Files inspected: the complete repository (all of src/, scripts/, tests/, config/, docs/, app.py, packaging files).
