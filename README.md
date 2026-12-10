# FABRIC-DEFECT-CLASSIFICATION

Fabric Defect Classification Using Deep Learning — **Version 9.0**

## Implemented modules
- Home Dashboard: project overview, dataset inventory and sample previews.
- Load Dataset: ZIP upload, image decoding validation, exact RGB pixel duplicate detection, folder-based class labels and reproducible class-wise train/validation/test split (70/15/15 target).
- RGB preview resizing to 64 × 64; the original images remain unchanged in the ZIP.

- Exploratory Data Analysis: nine actual graphs, class statistics, sample gallery, source code tab and original image properties. EDA uses readable inventory before deduplication; pixel statistics use 64 × 64 RGB previews.

## Dataset
[Fabric Defect Dataset (Kaggle)](https://www.kaggle.com/datasets/rmshashi/fabric-defect-dataset). Download separately; no dataset or weights are included. Use the original folder structure. Captured subgroups remain separate; Verticle is normalized to Vertical. Exact duplicates with conflicting labels are excluded from splitting. Related but nonidentical images may still cross partitions.

## Run locally (Python 3.11 recommended)
```powershell
python -m pip install -r requirements.txt
python app.py
```
Open http://127.0.0.1:5000/ and upload the dataset on Load Dataset. Alternatively place the ZIP at `data/dataset.zip` and click Load Dataset, or run `python load_data.py` before starting Flask. The app is intended for local, single-user academic use, not a public web deployment.

## Structure
```text
app.py
load_data.py
exploration.py
templates/
  base.html
  home.html
  load_data.html
  exploration.html
static/
  style.css
data/
  README.txt
requirements.txt
START_WINDOWS.bat
```

## Version roadmap
| Version | Scope |
|---|---|
| 1.0 | Home and Load Dataset |
| 2.0 | Exploratory Data Analysis |
| 3.0 | AND and OR perceptrons |
| 4.0 | MLP XOR |
| 5.0 | MLP Classifier and Custom CNN |
| 6.0 | ResNet50 |
| 7.0 | EfficientNetB0 |
| 8.0 | ConvNeXt-Tiny |
| 9.0 | Model Comparison |

AND and OR perceptrons are now included. MLP XOR is also included. MLP and Custom CNN classifiers are included; ResNet50 transfer learning is included. No image-classification accuracy is claimed.

Run `python exploration.py` after loading the dataset to print EDA statistics and save graphs to `static/charts/eda/`. Visit `/exploration` in the local website.

## Version 3.0 — AND and OR gates
Independent scripts: `python -u perceptron_and.py` and `python -u perceptron_or.py`. Each prints training results, formulas and truth tables and saves nine PNG figures under `outputs/`. Add `--no-show` for headless execution. The website contains formulas, architecture, expected truth table, interactive model prediction and source code. Evaluation graphs remain local.

## Version 4.0 — MLP XOR
Run `python -u mlp_xor.py`. Visit `/mlp-xor` for formulas, interactive prediction and source code. Graphs are saved locally in `outputs/xor_gate/`.

## Version 5.0 — Image classifiers
After preparing the dataset, run `python -u MLP.py --epochs 10 --batch 16` or `python -u CNN.py --epochs 10 --batch 16`. Visit `/classifier/mlp` or `/classifier/cnn`. Numerical evaluation is printed in the terminal; local figures and results are under `outputs/classification/`. No measured fabric accuracy is provided.

## Version 6.0 — ResNet50
Run `python -u resnet50.py --epochs 10 --batch 16` after preparing the dataset. Visit `/classifier/resnet50`. Pretrained weights may require internet access. Use `--scratch` to train from random initialization. Results are generated locally; no measured fabric accuracy is claimed.

## Version 7.0 — EfficientNetB0
Run `python -u efficientnet.py --epochs 10 --batch 16` after preparing the dataset. Visit `/classifier/efficientnet`. Pretrained weights may require internet access. Use `--scratch` to train from random initialization. Results are generated locally; no measured fabric accuracy is claimed.

## Version 8.0 — ConvNeXt-Tiny
Run `python -u convnext.py --epochs 10 --batch 16`. Visit `/classifier/convnext`. Use `--scratch` to avoid downloading pretrained weights. No measured fabric accuracy is claimed.

## Version 9.0 — Model Comparison
Train all five classifiers on the same prepared split, then run `python -u compare_models.py`. Visit `/comparison` for readiness status and source code. Metrics are printed in the terminal; CSV and chart are saved locally. Missing or incompatible results are excluded.
