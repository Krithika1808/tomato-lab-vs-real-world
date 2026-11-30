# Comparative evaluation of deep learning models for tomato leaf disease identification under laboratory and real-world conditions

Code and results for: *Comparative evaluation of deep learning models for tomato (Solanum lycopersicum L.) leaf disease identification under laboratory and real-world conditions* (Plant Science Today, under review).

## Data (not included; openly licensed)
- PlantVillage colour images, tomato classes (CC BY-SA 3.0): https://github.com/spMohanty/PlantVillage-Dataset (folder `raw/color`)
- PlantDoc classification dataset, tomato classes, train and test folders (CC BY 4.0): https://github.com/pratikkayal/PlantDoc-Dataset
- Pretrained models: ONNX Model Zoo, `validated/vision/classification` (https://github.com/onnx/models): mobilenetv2-12.onnx, efficientnet-lite4-11.onnx, densenet-12.onnx, resnet50-v2-7.onnx (SHA-256 in `results/model_sha256.txt`)

## Images used
`results/image_manifest.csv` lists every image used (18,160 PlantVillage, 746 PlantDoc): dataset, PlantDoc split, class, path inside the source repository and MD5 checksum. The images themselves are not redistributed here; download them from the links above and check them against the checksums.

## Class mapping
| Class (this study) | PlantVillage folder | PlantDoc folder |
|---|---|---|
| Bacterial spot | Tomato___Bacterial_spot | Tomato leaf bacterial spot |
| Early blight | Tomato___Early_blight | Tomato Early blight leaf |
| Late blight | Tomato___Late_blight | Tomato leaf late blight |
| Leaf mould | Tomato___Leaf_Mold | Tomato mold leaf |
| Septoria leaf spot | Tomato___Septoria_leaf_spot | Tomato Septoria leaf spot |
| Two-spotted spider mite | Tomato___Spider_mites Two-spotted_spider_mite | Tomato two spotted spider mites leaf |
| Target spot | Tomato___Target_Spot | (not available) |
| Yellow leaf curl virus | Tomato___Tomato_Yellow_Leaf_Curl_Virus | Tomato leaf yellow virus |
| Mosaic virus | Tomato___Tomato_mosaic_virus | Tomato leaf mosaic virus |
| Healthy | Tomato___healthy | Tomato leaf |

## Order of execution
1. `code/extract.py <model>` for mobilenetv2, efficientnetlite4, densenet121, resnet50v2 (writes feature files; uses `onnx_feat.py` to expose the pooling layer)
2. `code/analyse.py` laboratory, real-world and adaptation results
3. `code/field_ci.py` first-split accuracies and bootstrap CIs (Table 2)
4. `code/bias_check.py`, `code/rev_bias.py` eight-pixel analysis, permutation test, corners-only variant
5. `code/rev_tests.py` McNemar tests, prediction distribution, duplicate check
6. `code/adapt_folds.py`, `code/rev_sens.py`, `code/adapt_dedup.py` fold-wise adaptation tests and duplicate sensitivity analysis
7. `code/figs.py`, `code/fig1_v4.py`, `code/supp_figs.py` figures

Software: Python 3.13, ONNX Runtime 1.29, scikit-learn 1.9, NumPy 2.5, SciPy 1.18, Pillow 12.3. Paths in the scripts assume the project root `/home/claude/tomato`; edit `ROOT` in `extract.py` as needed. Random seeds are fixed in the scripts.

## Licence
Code: MIT. Results and figures: CC BY 4.0.
