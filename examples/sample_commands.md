# Sample commands (all scripts exist; real-data steps are NETWORK UNVERIFIED in the dev sandbox)
```bash
python scripts/check_data_access.py --catalog configured --report outputs/access_report.json
python scripts/download_data.py --config examples/example_config.yaml --dry-run
python scripts/download_data.py --config examples/example_config.yaml --labels --hansen
python scripts/prepare_dataset.py --config examples/example_config.yaml --model-config config/model_cpu.yaml \
  --observations data/small_first_run/observations --labels data/small_first_run/labels/worldcover.tif \
  --out data/small_first_run/dataset.npz
python scripts/train_model.py --config config/model_cpu.yaml --dataset data/small_first_run/dataset.npz --out-dir models/run1
python scripts/evaluate_model.py --checkpoint models/run1/best.pt --dataset data/small_first_run/dataset.npz --split test
python scripts/run_inference.py --config examples/example_config.yaml --observations data/small_first_run/observations --checkpoint models/run1/best.pt
python scripts/evaluate_model.py --checkpoint models/run1/best.pt --dataset data/small_first_run/dataset.npz \
  --candidate-tif outputs/small_first_run/candidate_loss.tif --hansen-tif data/small_first_run/labels/hansen_lossyear.tif
streamlit run app.py
```
