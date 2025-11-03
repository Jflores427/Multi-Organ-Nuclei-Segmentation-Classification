# H&E-Stained Tissue Nuclei Segmentation 

This project is a deep learning framework for instance segmentation and classification of cell nuclei in H&E-stained tissue images. It was developed for a Kaggle competition involving four cell types: **Epithelial**, **Lymphocyte**, **Macrophage**, and **Neutrophil**.

The primary challenge is a severe class imbalance, with Macrophage and Neutrophil instances having a **10x higher weight** in the final evaluation metric.

This framework implements a **two-stage auto-context pipeline** where a "Scout" model first generates contextual probability maps, which are then fed into a more powerful "Hero" model for final, refined predictions.

**Project Authors:** Josue Flores & Akshat Singh

---

## 🚀 Key Features

* **Auto-Context Pipeline:** A "Scout" model (`smp.Unet` + `mit_b3` encoder) generates a 5-channel context map (4 classes + 1 boundary). This map is concatenated with the original RGB image to form an 8-channel input for the "Hero" model.
* **Advanced "Hero" Model:** A `smp.PAN` model with a powerful `timm-efficientnet-b8` encoder is used for the final, high-resolution prediction.
* **Stain Normalization:** Implements **Macenko stain normalization** as a key preprocessing step. All images (train, val, and test) are normalized to a single reference slide to ensure color consistency and reduce domain shift.
* **Weighted Loss Functions:** Employs two distinct, multi-component loss functions (`sota_loss_fn_scout` and `sota_loss_fn_hero`) combining Dice, Tversky, and Weighted BCE to aggressively target the 10x-weighted rare classes.
* **Robust Training & Inference:**
    * **5-Fold Cross-Validation:** The entire pipeline (Scout training, context map generation, Hero training) is run 5 times, once for each fold.
    * **Ensemble Averaging:** Final predictions are an average of all 5 trained "Hero" models.
    * **Test-Time Augmentation (TTA):** Averages predictions from 3 augmentations (Identity, Horizontal Flip, Vertical Flip) for each model to improve stability.
* **Watershed Post-Processing:** Uses `skimage.segmentation.watershed` on the predicted boundary and semantic maps to separate touching and overlapping nuclei into distinct instances.
* **Threshold Tuning:** Automatically generates multiple submission files by grid-searching the optimal `semantic_thresh`, `boundary_thresh`, and `min_peak_distance` parameters.

---

## 🏛️ Pipeline Architecture

The end-to-end process is as follows:

1.  **Preprocessing (Cells 4-9):**
    * A single reference image (`data/train/slide50.tif`) is used to fit a Macenko normalizer.
    * All images from `data/train`, `data/val`, and `data/test_final` are loaded, normalized, and saved to new directories (`train_merged_macenko`, `test_final_macenko`).
    * All `.xml` files are copied and renamed with `train_` and `val_` prefixes to match their normalized images.
    * `train_ground_truth.csv` and `val_ground_truth.csv` are merged into one `train_merged_ground_truth.csv`.

2.  **K-Fold Training (Cell 19):**
    * A 5-fold loop iterates from `fold_id = 0` to `4`.
    * **Inside each loop:**
        * **Phase 1 (Scout):** A `Unet-mit_b3` model is trained on 4 folds of the normalized 3-channel (RGB) images. The best model is saved (e.g., `scout_final0.pth`).
        * **Phase 2 (Context Gen):** The best Scout model is used to run inference on *all* 254 images, saving the 5-channel probability maps as `.npy` files in a fold-specific directory (e.g., `context_maps_final_fold0/`).
        * **Phase 3 (Hero):** A `PAN-efficientnet-b8` model is trained on 4 folds of 8-channel data (RGB + 5-ch context map). The best model is saved (e.g., `hero_final0.pth`).

3.  **Inference & Submission (Cell 20):**
    * All 5 Scout models and 5 Hero models are loaded from their checkpoint files.
    * For each image in `data/test_final_macenko`:
        * The image undergoes 3 TTA transformations (identity, hflip, vflip).
        * For each transformation, the image is passed through all 5 auto-context pipelines (Scout -> Hero).
        * The resulting 15 probability maps are reverse-transformed and averaged.
    * The final averaged map is pre-calculated for all test images.
    * A grid search over post-processing thresholds is performed, saving 27 different `submission.csv` files.

---

## ⚙️ How to Run

1.  **Install Dependencies:** Run **Cell 1** (`pip install ...`) and **Cell 2**.
2.  **Run All Cells:** Execute the entire notebook sequentially from top to bottom.
    * **Cell 3:** Set up the data folder.
    * **Cells 4-9:** Perform all data preprocessing (normalization, file merging, CSV creation). This only needs to be run once.
    * **Cells 10-18:** Define the Datasets, models, augmentations, and loss functions.
    * **Cell 19:** Runs the full 5-fold training pipeline. This is the main training step and will take a long time. It saves model checkpoints (e.g., `scout_final0.pth`, `hero_final0.pth`).
    * **Cell 20:** Runs the final inference. It loads all 10 models saved by Cell 19, runs the full ensemble + TTA pipeline on the test set, and generates all 27 submission files for threshold tuning.

---

## 🏆 Results

The model was trained on all 5 folds. After running the threshold tuning grid search, the best submission was:

* **File:** `submission_s0.35_b0.5_p15_1031.csv`
* **Final Kaggle Score:** 0.42123

---

## Acknowledgements

* This project's multi-stage auto-context architecture was inspired by the paper:
    > Nima Torbati et al. (2025). "A Multi-Stage Auto-Context Deep Learning Framework for Tissue and Nuclei Segmentation and Classification in H&E-Stained Histological Images of Advanced Melanoma".
