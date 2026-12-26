# LinkedIn launch post (publish ONLY after you have run and verified the project yourself)
Forests disappear quietly, and screening large areas by hand is slow. I built **ForestWatch AI**, an open-source pipeline that compares Sentinel-2 imagery from different dates and flags *candidate* tree-cover loss on an interactive map.

What it does:
🛰️ Searches public STAC catalogues and reads only the area of interest from Sentinel-2 L2A
☁️ Masks clouds/shadows with the scene classification layer
🧠 Segments tree cover with a PyTorch U-Net on multispectral bands + NDVI/NBR
🗺️ Compares dates, filters by minimum area, and exports polygons (GeoJSON/CSV/GeoTIFF) with hectares and km²
📊 Streamlit dashboard with layers, date comparison and metadata for each candidate

Engineering challenges I enjoyed: keeping training labels temporally compatible with imagery, treating annual Hansen loss data honestly (ambiguous years excluded),  avoiding spatial leakage with geographic block splits, handling the Sentinel-2 reflectance offset, getting areas from real raster geometry, and making the app refuse untrained or incompatible models instead of showing fake results.

Important honesty note (v0.2): the model is implemented but untrained until I run training, live data access still needs verification, and no independent validation exists yet. results are *potential* forest cover loss, not confirmed deforestation, and the model's validity depends on the evaluation I report in the repo. [ADD your real, measured results here — or state that validation is still in progress.]

Code: <GITHUB URL>   Live demo: <DEMO URL if deployed>
Feedback and collaborators welcome, especially remote-sensing folks who can suggest validation datasets.
#RemoteSensing #MachineLearning #Sentinel2 #OpenSource #Geospatial
