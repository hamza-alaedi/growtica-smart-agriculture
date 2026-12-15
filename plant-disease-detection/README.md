# Plant-disease detection

Identifies the disease from a single leaf photo across **38 classes** (14 crops), with a **CLIP zero-shot filter** in
front that rejects photos that are not plants before the classifier runs.

- **Model:** EfficientNet-B4 (PyTorch, ImageNet-pretrained), 224 × 224 input
- **Data:** the project trained on 125K+ images in total; the experiments in this folder use a merged subset of 111,077
  images from NPDD, PlantVillage and PlantDoc (93,269 train / 17,572 validation)
- **Result used in the project:** 92.54% accuracy (see the main README)

## The experiments

Each folder is one step. It holds its notebooks, the scripts behind them, and a `results/` folder with the metrics and
plots the run produced.

| Folder | Question it answers | What changed |
|---|---|---|
| [`01-baseline-npdd/`](01-baseline-npdd) | How well does a strong pretrained CNN learn the 38 classes? | EfficientNet-B4 on the New Plant Diseases Dataset (augmented), 20 epochs |
| [`02-merged-real-world/`](02-merged-real-world) | Lab photos are clean; will it hold up on real phone photos? | Merged NPDD + PlantVillage + PlantDoc, heavy real-world augmentation (lighting, blur, noise, backgrounds, angles), test-time augmentation |
| [`03-plantdoc-finetune/`](03-plantdoc-finetune) | Can a short fine-tune on field photos close the gap? | Fine-tuned the merged model on PlantDoc (field images), 20 epochs at a low learning rate |
| [`04-robust-exploration/`](04-robust-exploration) | Exploratory | A further robustness run; not adopted in the app |
| [`deploy/`](deploy) | Serving | Inference notebooks for the trained model. The improved version adds confidence bands: below 40% the photo is treated as not a plant or unclear, 40–60% is reported as low confidence, above 60% returns the disease |

## Pipeline in the app

```mermaid
flowchart LR
  IMG[Leaf photo] --> CLIP{CLIP zero-shot<br/>is it a plant?}
  CLIP -- no --> REJ[Ask for a clearer plant photo]
  CLIP -- yes --> CNN[EfficientNet-B4<br/>38 classes]
  CNN --> CONF{Confidence}
  CONF -- "< 40%" --> REJ
  CONF -- "40–60%" --> LOW[Result marked low confidence]
  CONF -- "> 60%" --> OUT[Disease + confidence]
```

The CLIP check ran in the app's backend service; the notebooks here cover the classifier and its confidence bands.

## Running

```bash
pip install -r 01-baseline-npdd/requirements.txt
# open the notebooks in order; set the dataset paths in the configuration cell
```

The datasets are public: [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset),
[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset) and [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset).
The trained weights (about 70 MB each) are not stored in git.
