"""Run the pipeline.

    python run_all.py [--skip-extract] [--als]       PCA + photometric PCA + figures + report
    python run_all.py --skip-extract --cv             ... 5-split CV of all fitters (needs --aam context crops; ~22 h on one GPU)
    python run_all.py --skip-extract --feat           ... DINOv3-feature study (needs --aam outputs: crops, targets, pixel eval)
    python run_all.py --skip-extract --aam            ... plus the recurrent AAM study (GPU env):
        context crops -> LS targets -> 3-seed training sweep -> evaluation -> figures -> aam_report.md
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import extract_crops, fit_pca, make_figures, photometric_pca, make_photometric_figures, make_report

if __name__ == "__main__":
    if "--skip-extract" not in sys.argv:
        extract_crops.main()
    fit_pca.main()
    photometric_pca.main(["--als"] if "--als" in sys.argv else [])
    make_figures.main()
    make_photometric_figures.main()
    make_report.main()
    if "--aam" in sys.argv:
        import subprocess, torch
        import extract_context, aam_model, eval_aam, make_aam_figures, make_aam_report
        extract_context.main()
        aam = aam_model.AAM(k=20); T = {}
        for sp in ["fit", "val", "test"]:
            I, B = aam_model.load_split(sp)
            T[sp] = dict(gt=aam.gt_state(I, B).cpu(), ls=aam_model.ls_target(aam, I, B).cpu())
        torch.save(T, os.path.join(aam_model.OUT, "aam_targets.pt"))
        env = dict(os.environ, PYTHONPATH=HERE)
        procs = [subprocess.Popen([sys.executable, "run_aam_sweep.py", s], cwd=HERE, env=env) for s in "012"]
        for p in procs:
            p.wait()
        eval_aam.main()
        a = aam_model.AAM(k=20)
        make_aam_figures.fig_classic_prediction(a); make_aam_figures.fig_training_curves()
        make_aam_figures.fig_success_vs_displacement(); make_aam_figures.fig_iterations()
        make_aam_figures.fig_sequences(a, [("bptt_cnn_ls_s0", "CNN, BPTT"), ("crbp_cnn_ls_s0", "CNN, C-RBP")])
        make_aam_report.main()

    if "--feat" in sys.argv:
        import subprocess
        import feat_aam, feat_eval, make_feat_figures, make_feat_report
        feat_aam.build_feature_maps(); feat_aam.build_appearance_models()
        env = dict(os.environ, PYTHONPATH=HERE)
        procs = [subprocess.Popen([sys.executable, "run_feat_sweep.py", s], cwd=HERE, env=env) for s in "012"]
        for p in procs:
            p.wait()
        procs = [subprocess.Popen([sys.executable, "run_feat_linear.py", s], cwd=HERE, env=env) for s in "012"]
        for p in procs:
            p.wait()
        feat_eval.main([])
        import pandas as pd
        fe = pd.read_csv(os.path.join(HERE, "outputs", "feat_eval.csv"))
        pa = pd.read_csv(os.path.join(HERE, "outputs", "aam_eval_all.csv"))
        keep = pa.method.str.match(r"(bptt_cnn_ls_s\d_proj$|bptt_linear_ls_s\d_proj$|crbp_cnn_ls_s\d_proj_ftbptt$|classic_linear_ls_s\d_proj_search$|ls_reference)")
        pd.concat([fe, pa[keep]]).to_csv(os.path.join(HERE, "outputs", "feat_eval_vs_pixel.csv"), index=False)
        make_feat_figures.fig_summary(); make_feat_figures.fig_sweeps(); make_feat_figures.fig_iterations(); make_feat_figures.linear_figures()
        make_feat_report.main()

    if "--cv" in sys.argv:
        import subprocess
        env = dict(os.environ, PYTHONPATH=HERE)
        subprocess.run([sys.executable, "splits.py"], cwd=HERE, env=env, check=True)
        for k in range(5):
            subprocess.run([sys.executable, "build_split_models.py", str(k)], cwd=HERE, env=env, check=True)
        subprocess.run([sys.executable, "run_cv.py", "--splits", "0,1,2,3,4", "--workers", "3"], cwd=HERE, env=env, check=True)
        subprocess.run([sys.executable, "cv_analysis.py"], cwd=HERE, env=env, check=True)
        subprocess.run([sys.executable, "make_cv_report.py"], cwd=HERE, env=env, check=True)
