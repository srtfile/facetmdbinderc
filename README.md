# ArcFace 512-D Face Indexer (12x Sharded GitHub Actions)

Builds `data/face_index.npz` (`N x 512` L2-normalized ArcFace ResNet-50 embeddings via `det_10g.onnx` + `w600k_r50.onnx`) from `people.db.gz`, `people.db`, `people.json`, or `castandpesonfacename.json`.

## Setup on GitHub (Recommended: Public Repo = Unlimited Free Actions Minutes)
1. Push this `face indexer/` folder as a **Public** GitHub repository (public repos get **unlimited free** GitHub Actions minutes).
2. If your source repo (`dokkarrr/personcollector`) is **private**, add a repository secret named `SOURCE_GITHUB_TOKEN` (a GitHub PAT with `repo` read access) in **Settings → Secrets and variables → Actions** so the workflow can download `people.db.gz` from `dokkarrr/personcollector` Release `data-latest`.
   - *(Alternatively, upload `people.db.gz` directly to a Release in this repo and set `source_repo` to this repo.)*
3. Go to **Actions → ArcFace 512-D Face Indexer (12x Sharded) → Run workflow**.
4. Download the finished `face_index.npz` and `face_index_meta.json` from **Releases → `face-index-latest`**.

## Local Usage
```powershell
pip install -r requirements.txt
python face_indexer.py --input ..\tmdb_people\people.db --in-memory --workers 24 --batch-size 64
```
