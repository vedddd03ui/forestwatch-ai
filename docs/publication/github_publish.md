# GitHub publication commands (placeholders — replace; nothing has been pushed)
```bash
cd forestwatch-ai
# the delivered copy is already a local git repo: branch release/v0.2, baseline tag v0.1.0 (see RELEASE_NOTES.md)
git checkout main && git merge --no-ff release/v0.2   # when you are happy (tag v0.2.0 already exists locally); then:
# (changes are already committed locally)
# create an EMPTY repo on github.com first (or: gh repo create <USER>/<REPO> --public --source=. )
git remote add origin https://github.com/<YOUR_USERNAME>/<YOUR_REPO>.git
git push -u origin main --tags
```
## Release checklist
- [ ] Put your name in `LICENSE`, `CITATION.cff`, contacts in SECURITY/CODE_OF_CONDUCT
- [ ] `python -m pytest` and `ruff check .` pass on a clean venv
- [ ] `python scripts/check_data_access.py` run on a networked machine; record result
- [ ] Real download → train → evaluate → inference done; fill model card/validation with *measured* numbers only
- [ ] Update README status block to reflect what was actually verified
- [ ] `git ls-files | grep -E "\.(tif|npz|pt)$"` is empty; no `.env`/tokens committed
- [ ] Data attributions (Copernicus, ESA WorldCover, Hansen/UMD) present; references re-verified
- [ ] Screenshots are real; deployment URL only if verified
