# Toxic-plant classifier — the road to the final model

Six experiments, in order. The final two-stage model they led to is in the folder above
([`../toxic_plant_inference_pipeline.ipynb`](../toxic_plant_inference_pipeline.ipynb)).

| Folder | Approach |
|---|---|
| [`00-cnn-baseline/`](00-cnn-baseline) | A CNN trained from scratch (plain, then improved), compared with transfer learning (Keras) |
| [`01-modular-pipeline/`](01-modular-pipeline) | The same problem rebuilt as clean steps: data check → design → data pipeline → scratch vs pretrained training |
| [`02-binary/`](02-binary) | Direct toxic / non-toxic classification |
| [`03-ten-class/`](03-ten-class) | Classifying the 10 species first (with the dataset reorganisation script) |
| [`04-mobilenetv2/`](04-mobilenetv2) | A light MobileNetV2 model aimed at production |
| [`05-final-two-stage/`](05-final-two-stage) | **Final model:** a species network (EfficientNetV2) plus a logistic-regression toxicity head on its class probabilities and embedding — 87.53% accuracy, AUC 0.9441 on a 1,491-image test set |

Metrics, confusion matrices and training curves are in each notebook's outputs and in the `results/` folders.
The image datasets and trained weights are not stored in git.
