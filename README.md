# The Self-Aligning Template

Code and per-partition results for the paper *The Self-Aligning Template: A Case for Preprocessing on the Camera Sensor* (A. Barbu, submitted to *Sensors*).

A self-aligning template is a small dynamical system that fits a PCA appearance model with latent position, scale and photometric variables to an object. Its update is a CNN trained by backpropagation through the fitting iterations. The repository contains the fitting study on speed-limit-40 signs, the three sign families, the test on unseen speed limits, and the speed-limit detector built from the templates.

## Contents

| Folder | Content |
|---|---|
| `fitting/` | Appearance models, classic AAM, CNN fitters trained with BPTT, RBP and C-RBP, DINOv3 and YOLOv8s features, five-fold cross-validation |
| `detector/` | Proposal network, family templates, greedy refine-and-suppress detector, readers, ablations, timing, and the scripts of the tables and figures |
| `unseen_limits/` | Templates tested on speed limits that they were not trained on |
| `yolov8n_baseline/` | Full-image YOLOv8n baseline |
| `detection_data/` | The five data partitions, the image labels, and the stored test results of the full-image YOLOv8s |
| `mclvs/` | Modules reused from an earlier project, [MCLVS](https://github.com/barbua/MCLVS): image pyramid, proposal heads, data loading, evaluation metrics and YOLOv8s training |
| `prepare_data.py` | Builds the 30-class data set from MTSD |
| `make_tables.py` | Recomputes the result tables from the stored result files |
| `repo_paths.py` | All paths |

The trained weights, the images and the MTSD annotations are not included.

## Recompute the tables (no GPU, no data)

```
pip install numpy pandas scipy matplotlib
python make_tables.py
```

This writes Tables 1, 2, 4, 6 and 8-11, the detection times and Figure 6 to `tables/`, from the per-partition result files in `fitting/outputs/results/` and `detector/`. For Table 3 run `python unseen_limits/unseen_table.py`.

| In the paper | Script | Needs |
|---|---|---|
| Tables 1, 8 | `detector/sign40_tables_c.py` | stored results |
| Table 2 | `detector/families_table_c.py` | stored results |
| Table 3 | `unseen_limits/unseen_table.py` | stored results |
| Table 4 (accuracy columns with their marks), frame crops | `detector/image_error_table.py` | stored results |
| Tables 4, 6, 10, times (Appendix A) | `detector/paper_numbers_c3.py` | stored results |
| Table 5 | `detector/count_pipeline_macs.py` | trained detector |
| Table 7 | `detector/levels_table_c3.py` | trained detector |
| Table 9 | `detector/capture_table_c3.py` | stored results |
| Table 11 | `detector/iters_table_c3.py` | stored results |
| Figure 2 | `detector/fig_detector_c3.py` | trained detector, images |
| Figure 4 | `fitting/make_feat_figures.py` (`fig_iterations`) | trained fitters |
| Figure 5 | `unseen_limits/fig_novel_fits.py` | trained templates, images |
| Figure 6 | `detector/fig7_application_c3.py` | stored results |
| Figure 7 | `detector/fig_recon_c3.py` | trained detector, images |
| Figure 8 | `detector/fig8_examples_c3.py` | trained detector, images |
| Figure 9 | `detector/fig_levels_c3.py` | trained detector, images |
| Figure 10 | `fitting/make_aam_figures.py` (`fig_sequences`) | trained fitters |

Figure 1 is a drawing. Figure 3 shows the principal components of the pixel appearance models (`fitting/photometric_pca.py`, `detector/dump_pixel_pca.py`); the script that arranged them is not included.

## Data and weights

Set `LVPCA_DATA` to a folder with this content (default: `data/` in the repository):

```
MTSD/fully_annotated_annotation.zip                 https://www.mapillary.com/dataset/trafficsign
MTSD/fully_annotated_images.train.0.zip  (1, 2)
MTSD/fully_annotated_images.val.zip
dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth   https://github.com/facebookresearch/dinov3
```

and put the COCO-pretrained YOLOv8 weights of [Ultralytics](https://github.com/ultralytics/ultralytics) in `detection_data/weights/yolo/yolov8s.pt` and `yolov8n_baseline/weights/yolov8n.pt`. Then

```
pip install -r requirements.txt
python prepare_data.py
```

writes the image list, the boxes and the letterboxed 960x1280 images. The test set is the MTSD validation split (646 images); the five partitions of the training images are in `detection_data/splits/`.

## Run the experiments

The drivers are resumable: a step is skipped if its output exists. **The stored result files count as outputs, so to recompute a result, first delete it** (`detector/*/results_greedy/`, `detector/iters/results/`, `detector/notmpl/results/`, `detector/props_runs_coco/`, `detector/fam_eval/`, `detector/tmpl30_*/k0/capture*.csv`, `detector/timing_c3/`, `fitting/outputs/results/`, `unseen_limits/eval/`). Folder names ending in `_c` hold the detector with 20 fitting iterations, and `_c3` the one with 3, which is the paper's setting.

**Detector** (in `detector/`; one GPU with 16 GB):

```
python run_coco_detector.py       # proposal heads on the frozen COCO trunk, jittered crops, templates, reader
python run_coco_downstream.py readers centered sign40 fam notmpl recon iters dinojit dinocen
python run_t3.py                  # the detector with 3 iterations: all results, then the times
```

`run_t3.py` ends with `run_retime3.py`, which measures the detection times and needs the YOLOv8s and YOLOv8n checkpoints. It checks the laptop's power state through the Windows API; on another system remove that check. The `sign40` stage needs the cross-validation models of `fitting/`.

**Speed-limit-40 fitting study** (in `fitting/`):

```
python run_all.py                       # sign crops and pixel PCA
python run_all.py --skip-extract --aam  # context crops, pixel fitters
python run_all.py --skip-extract --feat # DINOv3 feature fitters
python run_all.py --skip-extract --cv   # five-fold cross-validation of all fitters (Tables 1 and 8), about 22 GPU hours
```

**Three sign families** (in `detector/`, for each partition `K` = 0..4, after `python tmpl30_crops.py`):

```
python tmpl30_train.py K                # DINOv3 templates
python fam_fit.py K --mode pixel
python fam_fit.py K --mode classic
python fam_eval.py K pix dcl dcnn       # the YOLOv8s rows are the stage "fam" of run_coco_downstream.py
```

**Unseen speed limits** (after the families and `run_coco_detector.py`): `python unseen_limits/run_novel.py`.

**Full-image baselines:**

```
python yolov8n_baseline/yolov8n_queue.py
cd detection_data                       # YOLOv8s, for each partition K
python ../mclvs/yolo_data.py --splits splits/allsl_seedK --out data/yolo_allsl_seedK --data $LVPCA_DATA/mtsd_allsl_1280
python ../mclvs/train_yolo.py --model yolov8s --data data/yolo_allsl_seedK/allsl.yaml --name yolov8s_spK
python ../mclvs/train_yolo.py --model yolov8s --data data/yolo_allsl_seedK/allsl.yaml --name yolov8s_frozen_spK --freeze 10
python ../mclvs/eval_yolo.py runs/yolov8s_spK runs/yolov8s_frozen_spK --data $LVPCA_DATA/mtsd_allsl_1280
```

The scripts expect the runs of partition 0 to be named `yolov8s0` and `yolov8s_frozen0`.

**Other detector rows and checks** (in `detector/`):

- Trunk fine-tuned on the signs (Table 4, "fine-tuned trunk"): for each partition `python train_props.py K` and `python train_heads.py K`; then `python queue_p2.py props jitter`, `python queue_p3.py props`, `python queue_p4.py templates --workers 1`, `python queue_p4.py detector`. The table's 3-iteration result comes from `iters_greedy.py` and `iters_eval.py` with `ITERS_ROOT=tmpl30_yolo_p4 ITERS_PROPS=props_p3 PROP_RUNS=props_runs_h`, stored in `itp4/`. Running it again with `run_checks.py tuned` gives a mean mAP of 0.940 instead of 0.942.
- Crops cut from the 960x1280 frame instead of the full-resolution image: `run_checks.py frame` (sets `TMPL30_FRAME=1`).

## License

The code in this repository is released under the GNU Affero General Public License v3.0 (see `LICENSE`), except `mclvs/ats_torch/`, which is under the MIT license (see `mclvs/ats_torch/LICENSE`).

## Licenses of the material used

- The Mapillary Traffic Sign Dataset is distributed under CC BY-NC-SA. The image keys and labels in `detection_data/splits/`, `detection_data/labels/` and `fitting/outputs/splits/` refer to it.
- `mclvs/ats_torch/` is a PyTorch port of [attention-sampling](https://github.com/idiap/attention-sampling) (Katharopoulos and Fleuret, ICML 2019; MIT license).
- Ultralytics YOLOv8 is under AGPL-3.0. DINOv3 is under the DINOv3 License.
