"""Registry of trained arms (jobs) and evaluated methods for the cross-validation study.

A job trains one checkpoint (or nothing, for the direct-LS reference) and evaluates it on the held-out fold and
the fixed test set of the active split. A job may yield several methods (a classic AAM checkpoint is evaluated
with its step-size search and as plain dynamics). Hyperparameters are the final ones from the reports.
Checkpoint names use '{s}' for the seed (seed = split index)."""

P = ["--appearance", "project"]
OPT = ["--lr", "1e-4", "--clip", "1.0"]
FT_PRED = ["--init_from", "bptt", "--lr", "3e-5", "--steps", "1500"]
FT_PROJ = ["--init_from", "bptt", "--lr", "3e-5", "--clip", "1.0", "--steps", "1500"]

# job id: dict(kind=pixel|feat|ls, args=[train CLI args], ckpt=name pattern, deps=[job ids], methods={method: variant})
# variant: "dyn" (learned/plain dynamics), "search" (classic step-size search), "ls" (direct LS reference)
JOBS = {
    # ---------------- pixels, predicted appearance (regressor predicts pose + photometric + appearance deltas)
    "pix_pred_classic":      dict(kind="pixel", args=["--method", "classic"], ckpt="classic_linear_ls_s{s}", deps=[],
                                  methods={"pix_pred_linear_classic_search": "search", "pix_pred_linear_classic_dynamics": "dyn"}),
    "pix_pred_linear_bptt":  dict(kind="pixel", args=["--method", "bptt", "--reg", "linear"], ckpt="bptt_linear_ls_s{s}",
                                  deps=["pix_pred_classic"], methods={"pix_pred_linear_bptt": "dyn"}),
    "pix_pred_linear_rbp":   dict(kind="pixel", args=["--method", "rbp", "--reg", "linear"], ckpt="rbp_linear_ls_s{s}",
                                  deps=["pix_pred_classic"], methods={"pix_pred_linear_rbp": "dyn"}),
    "pix_pred_linear_crbp":  dict(kind="pixel", args=["--method", "crbp", "--reg", "linear"], ckpt="crbp_linear_ls_s{s}",
                                  deps=["pix_pred_classic"], methods={"pix_pred_linear_crbp": "dyn"}),
    "pix_pred_cnn_bptt":     dict(kind="pixel", args=["--method", "bptt", "--reg", "cnn"], ckpt="bptt_cnn_ls_s{s}", deps=[],
                                  methods={"pix_pred_cnn_bptt": "dyn"}),
    "pix_pred_cnn_bptt_lr1e-4": dict(kind="pixel", args=["--method", "bptt", "--reg", "cnn"] + OPT + ["--tag", "_lr1e-4"],
                                  ckpt="bptt_cnn_ls_s{s}_lr1e-4", deps=[], methods={"pix_pred_cnn_bptt_lr1e-4": "dyn"}),
    "pix_pred_cnn_rbp":      dict(kind="pixel", args=["--method", "rbp", "--reg", "cnn"], ckpt="rbp_cnn_ls_s{s}", deps=[],
                                  methods={"pix_pred_cnn_rbp": "dyn"}),
    "pix_pred_cnn_crbp":     dict(kind="pixel", args=["--method", "crbp", "--reg", "cnn"], ckpt="crbp_cnn_ls_s{s}", deps=[],
                                  methods={"pix_pred_cnn_crbp": "dyn"}),
    "pix_pred_cnn_crbp_ftbptt": dict(kind="pixel", args=["--method", "crbp", "--reg", "cnn"] + FT_PRED, ckpt="crbp_cnn_ls_s{s}_ftbptt",
                                  deps=["pix_pred_cnn_bptt"], methods={"pix_pred_cnn_crbp_ftbptt": "dyn"}),
    # ---------------- pixels, projected appearance (PCA projection each iteration, pose-only regressor)
    "pix_proj_classic":      dict(kind="pixel", args=["--method", "classic"] + P, ckpt="classic_linear_ls_s{s}_proj", deps=[],
                                  methods={"pix_proj_linear_classic_search": "search", "pix_proj_linear_classic_dynamics": "dyn"}),
    "pix_proj_linear_bptt":  dict(kind="pixel", args=["--method", "bptt", "--reg", "linear"] + P, ckpt="bptt_linear_ls_s{s}_proj",
                                  deps=["pix_proj_classic"], methods={"pix_proj_linear_bptt": "dyn"}),
    "pix_proj_cnn_bptt":     dict(kind="pixel", args=["--method", "bptt", "--reg", "cnn"] + P + OPT, ckpt="bptt_cnn_ls_s{s}_proj", deps=[],
                                  methods={"pix_proj_cnn_bptt": "dyn"}),
    "pix_proj_cnn_rbp":      dict(kind="pixel", args=["--method", "rbp", "--reg", "cnn"] + P + OPT, ckpt="rbp_cnn_ls_s{s}_proj", deps=[],
                                  methods={"pix_proj_cnn_rbp": "dyn"}),
    "pix_proj_cnn_crbp":     dict(kind="pixel", args=["--method", "crbp", "--reg", "cnn"] + P + OPT, ckpt="crbp_cnn_ls_s{s}_proj", deps=[],
                                  methods={"pix_proj_cnn_crbp": "dyn"}),
    "pix_proj_cnn_crbp_ftbptt": dict(kind="pixel", args=["--method", "crbp", "--reg", "cnn"] + P + FT_PROJ,
                                  ckpt="crbp_cnn_ls_s{s}_proj_ftbptt", deps=["pix_proj_cnn_bptt"], methods={"pix_proj_cnn_crbp_ftbptt": "dyn"}),
    # ---------------- DINOv3 stem+stage0 features, projected appearance
    "feat_pca_cnn_bptt":     dict(kind="feat", args=["--app", "pca", "--method", "bptt"], ckpt="bptt_pca_s{s}", deps=[],
                                  methods={"feat_pca_cnn_bptt": "dyn"}),
    "feat_ae_cnn_bptt":      dict(kind="feat", args=["--app", "ae", "--method", "bptt"], ckpt="bptt_ae_s{s}", deps=[],
                                  methods={"feat_ae_cnn_bptt": "dyn"}),
    "feat_pca_cnn_crbp_ftbptt": dict(kind="feat", args=["--app", "pca", "--method", "crbp", "--init_from", "bptt", "--lr", "3e-5", "--steps", "1500"],
                                  ckpt="crbp_pca_s{s}_ftbptt", deps=["feat_pca_cnn_bptt"], methods={"feat_pca_cnn_crbp_ftbptt": "dyn"}),
    "feat_ae_cnn_crbp_ftbptt": dict(kind="feat", args=["--app", "ae", "--method", "crbp", "--init_from", "bptt", "--lr", "3e-5", "--steps", "1500"],
                                  ckpt="crbp_ae_s{s}_ftbptt", deps=["feat_ae_cnn_bptt"], methods={"feat_ae_cnn_crbp_ftbptt": "dyn"}),
    "feat_pca_classic":      dict(kind="feat", args=["--app", "pca", "--method", "classic"], ckpt="classic_linear_pca_s{s}", deps=[],
                                  methods={"feat_pca_linear_classic_search": "search", "feat_pca_linear_classic_dynamics": "dyn"}),
    "feat_pca_linear_bptt":  dict(kind="feat", args=["--app", "pca", "--method", "bptt", "--reg", "linear", "--init_from", "classic", "--lr", "1e-6"],
                                  ckpt="bptt_linear_pca_s{s}", deps=["feat_pca_classic"], methods={"feat_pca_linear_bptt": "dyn"}),
    "feat_pca_linear_crbp_ftbptt": dict(kind="feat", args=["--app", "pca", "--method", "crbp", "--reg", "linear", "--init_from", "bptt",
                                  "--lr", "3e-7", "--steps", "1500"], ckpt="crbp_linear_pca_s{s}_ftbptt", deps=["feat_pca_linear_bptt"],
                                  methods={"feat_pca_linear_crbp_ftbptt": "dyn"}),
    # annotation-box targets (yield study): trained to reach the annotated box instead of the LS target.
    # Variant "dyn_gt": starts drawn around the annotation box and success measured against it.
    "feat_pca_cnn_bptt_ann": dict(kind="feat", args=["--app", "pca", "--method", "bptt", "--target", "gt", "--tag", "_ann"], ckpt="bptt_pca_s{s}_ann",
                                  deps=[], methods={"feat_pca_cnn_bptt_ann": "dyn", "feat_pca_cnn_bptt_ann_anneval": "dyn_gt"}),
    # no margin band anywhere: feature PCA fit at the annotation boxes, trained on annotation targets
    "feat_pca_cnn_bptt_annpca": dict(kind="feat", args=["--app", "pca", "--method", "bptt", "--target", "gt", "--app_poses", "gt", "--tag", "_annpca"],
                                  ckpt="bptt_pca_s{s}_annpca", deps=[],
                                  methods={"feat_pca_cnn_bptt_annpca": "dyn", "feat_pca_cnn_bptt_annpca_anneval": "dyn_gt"}),
    # margin band (delta = 0.75) in the fitter's own feature PCA and residual, PCA at annotation boxes, annotation targets
    "feat_pca_cnn_bptt_annmargin": dict(kind="feat", args=["--app", "pca", "--method", "bptt", "--target", "gt", "--app_poses", "gt", "--app_margin", "0.75",
                                  "--tag", "_annmargin"], ckpt="bptt_pca_s{s}_annmargin", deps=[],
                                  methods={"feat_pca_cnn_bptt_annmargin": "dyn", "feat_pca_cnn_bptt_annmargin_anneval": "dyn_gt"}),
    # least squares inside the sign, descriptive background model in the margin band (bg_appearance.py)
    "feat_pca_cnn_bptt_annbg_gauss": dict(kind="feat", args=["--app", "pca", "--method", "bptt", "--target", "gt", "--app_poses", "gt", "--app_margin", "0.75",
                                  "--app_bg", "gauss", "--tag", "_bggauss"], ckpt="bptt_pca_s{s}_bggauss", deps=[],
                                  methods={"feat_pca_cnn_bptt_annbg_gauss": "dyn", "feat_pca_cnn_bptt_annbg_gauss_anneval": "dyn_gt"}),
    "feat_pca_cnn_bptt_annbg_homog": dict(kind="feat", args=["--app", "pca", "--method", "bptt", "--target", "gt", "--app_poses", "gt", "--app_margin", "0.75",
                                  "--app_bg", "homog", "--tag", "_bghomog"], ckpt="bptt_pca_s{s}_bghomog", deps=[],
                                  methods={"feat_pca_cnn_bptt_annbg_homog": "dyn", "feat_pca_cnn_bptt_annbg_homog_anneval": "dyn_gt"}),
    "feat_pca_cnn_bptt_anneval": dict(kind="feat", args=["--app", "pca", "--method", "bptt"], ckpt="bptt_pca_s{s}", deps=["feat_pca_cnn_bptt"],
                                  methods={"feat_pca_cnn_bptt_anneval": "dyn_gt"}),
    # ---------------- YOLOv8s trunk features (the proposal network's layers 0-4 of partition k; LVPCA_FEAT=yolo,
    # feat_maps_yolo.pt / feat_appearance_yolo.pt / feat_runs_yolo), same fitters and hyperparameters as the DINOv3 arms
    "yolo_pca_cnn_bptt":     dict(kind="feat", feat="yolo", args=["--app", "pca", "--method", "bptt"], ckpt="bptt_pca_s{s}", deps=[],
                                  methods={"yolo_pca_cnn_bptt": "dyn"}),
"yolop_pca_cnn_bptt":     dict(kind="feat", feat="yolop", args=["--app", "pca", "--method", "bptt"], ckpt="bptt_pca_s{s}", deps=[],
                                  methods={"yolop_pca_cnn_bptt": "dyn"}),
    "yolo_pca_cnn_bptt_ann": dict(kind="feat", feat="yolo", args=["--app", "pca", "--method", "bptt", "--target", "gt", "--tag", "_ann"],
                                  ckpt="bptt_pca_s{s}_ann", deps=[], methods={"yolo_pca_cnn_bptt_ann": "dyn", "yolo_pca_cnn_bptt_ann_anneval": "dyn_gt"}),
    "yolo_pca_cnn_bptt_annpca": dict(kind="feat", feat="yolo", args=["--app", "pca", "--method", "bptt", "--target", "gt", "--app_poses", "gt", "--tag", "_annpca"],
                                  ckpt="bptt_pca_s{s}_annpca", deps=[],
                                  methods={"yolo_pca_cnn_bptt_annpca": "dyn", "yolo_pca_cnn_bptt_annpca_anneval": "dyn_gt"}),
    "yolo_pca_cnn_bptt_annbg_homog": dict(kind="feat", feat="yolo", args=["--app", "pca", "--method", "bptt", "--target", "gt", "--app_poses", "gt",
                                  "--app_margin", "0.75", "--app_bg", "homog", "--tag", "_bghomog"], ckpt="bptt_pca_s{s}_bghomog", deps=[],
                                  methods={"yolo_pca_cnn_bptt_annbg_homog": "dyn", "yolo_pca_cnn_bptt_annbg_homog_anneval": "dyn_gt"}),
    # ---------------- direct least squares (coarse-to-fine LM, 240 iterations), no training
    "ls_reference":          dict(kind="ls", args=[], ckpt=None, deps=[], methods={"pix_direct_ls": "ls"}),
}

METHODS = {m: j for j, d in JOBS.items() for m in d["methods"]}
