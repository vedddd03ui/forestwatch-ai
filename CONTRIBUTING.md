# Contributing
1. Fork, create a branch, `make install`.
2. Run `make lint` and `make test` (offline) before opening a PR. Network tests: `make test-network`.
3. Never commit imagery, labels, checkpoints, `.env` or credentials (see `.gitignore`).
4. Any reported metric must come from a saved evaluation file produced by `scripts/evaluate_model.py`.
5. Use the terms "candidate / potential forest cover loss"; do not claim confirmed deforestation.
6. Synthetic data may only appear in unit tests and must be labelled as synthetic.
