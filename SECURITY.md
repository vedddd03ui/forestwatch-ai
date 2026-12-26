# Security Policy
Report vulnerabilities privately to <YOUR CONTACT EMAIL> (or via GitHub private vulnerability reporting).
The project needs no secrets for the default workflow. Never commit tokens; use environment variables
(`.env.example`) or Streamlit secrets. Uploaded GeoJSON is parsed with `json`/`shapely` only (never executed);
checkpoints are loaded with `torch.load(weights_only=True)` and still should only come from trusted sources.
