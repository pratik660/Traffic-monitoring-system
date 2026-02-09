# src/eval.py
import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def read_counts(path):
    """
    Read a CSV counts file. Accepts two formats:
      - per-frame: columns ['frame'|'time','pred_count' or 'gt_count']
      - total: single-row with column 'total'
    Returns:
      - mode: 'per_frame' or 'total'
      - df: DataFrame for per_frame (index is frame/time). For total mode, df is None and total returned.
    """
    df = pd.read_csv(path)
    if 'total' in df.columns and len(df)==1:
        return 'total', int(df['total'].iloc[0])
    # Try to find the count column
    # Accept common column names:
    cols = df.columns.str.lower()
    count_col = None
    idx_col = None
    for c in cols:
        if c in ('frame', 'time', 'timestamp', 'idx'):
            idx_col = df.columns[cols.tolist().index(c)]
            break
    for c in cols:
        if c in ('pred_count', 'count', 'gt_count'):
            count_col = df.columns[cols.tolist().index(c)]
            break
    if count_col is None:
        # fallback: assume second column is counts
        if df.shape[1] >= 2:
            idx_col = df.columns[0] if idx_col is None else idx_col
            count_col = df.columns[1]
        else:
            raise ValueError(f"Could not infer count column in {path}. Columns: {df.columns.tolist()}")
    if idx_col is None:
        idx_col = df.columns[0]
    df2 = df[[idx_col, count_col]].copy()
    df2.columns = ['index', 'count']
    df2 = df2.set_index('index').sort_index()
    return 'per_frame', df2

def align_and_eval(pred_df, gt_df):
    """
    Align two per-frame DataFrames (index-aligned), compute metrics.
    Returns metrics dict and combined dataframe containing pred and gt.
    """
    # Reindex to union of indices, fill missing with 0
    union_idx = sorted(set(pred_df.index.astype(float)).union(set(gt_df.index.astype(float))))
    # Convert indices to same dtype (string safe) — use pandas reindex
    pred_aligned = pred_df.reindex(union_idx).fillna(0).astype(int)
    gt_aligned = gt_df.reindex(union_idx).fillna(0).astype(int)

    combined = pd.DataFrame({
        'gt': gt_aligned['count'],
        'pred': pred_aligned['count']
    }, index=union_idx)

    # Metrics (per-frame)
    diff = combined['pred'] - combined['gt']
    mae = diff.abs().mean()
    rmse = np.sqrt((diff ** 2).mean())
    # MAPE: avoid division by zero by ignoring frames where gt==0 for percentage measure
    nonzero_mask = combined['gt'] != 0
    if nonzero_mask.sum() > 0:
        mape = (diff[nonzero_mask].abs() / combined['gt'][nonzero_mask]).mean() * 100.0
    else:
        mape = np.nan

    # Total counts
    total_gt = combined['gt'].sum()
    total_pred = combined['pred'].sum()
    total_abs_error = abs(total_gt - total_pred)
    total_rel_error = (total_abs_error / total_gt * 100.0) if total_gt != 0 else np.nan
    # Simple accuracy on totals
    total_accuracy = 1.0 - (total_abs_error / total_gt) if total_gt != 0 else np.nan

    metrics = {
        'MAE_per_frame': float(mae),
        'RMSE_per_frame': float(rmse),
        'MAPE_per_frame_percent': float(mape) if not np.isnan(mape) else None,
        'total_gt': int(total_gt),
        'total_pred': int(total_pred),
        'total_abs_error': int(total_abs_error),
        'total_rel_error_percent': float(total_rel_error) if not np.isnan(total_rel_error) else None,
        'total_accuracy_fraction': float(total_accuracy) if not np.isnan(total_accuracy) else None,
        'frames_evaluated': int(len(combined))
    }
    return metrics, combined

def eval_from_files(pred_path, gt_path, out_dir="outputs/logs"):
    os.makedirs(out_dir, exist_ok=True)
    pred_mode, pred = read_counts(pred_path)
    gt_mode, gt = read_counts(gt_path)

    if pred_mode == 'total' and gt_mode == 'total':
        # both totals
        pred_total = pred
        gt_total = gt
        total_abs_error = abs(pred_total - gt_total)
        rel_err = (total_abs_error / gt_total * 100.0) if gt_total != 0 else None
        metrics = {
            'total_gt': int(gt_total),
            'total_pred': int(pred_total),
            'total_abs_error': int(total_abs_error),
            'total_rel_error_percent': float(rel_err) if rel_err is not None else None
        }
        print("=== Total-only evaluation ===")
        for k,v in metrics.items():
            print(f"{k}: {v}")
        # save report
        report_path = os.path.join(out_dir, "eval_report.csv")
        pd.DataFrame([metrics]).to_csv(report_path, index=False)
        print(f"Saved report to {report_path}")
        return metrics

    if pred_mode == 'per_frame' and gt_mode == 'per_frame':
        metrics, combined = align_and_eval(pred, gt)
        # Save combined table and metrics
        combined_path = os.path.join(out_dir, "combined_counts.csv")
        combined.to_csv(combined_path)
        report_path = os.path.join(out_dir, "eval_report.csv")
        pd.DataFrame([metrics]).to_csv(report_path, index=False)
        print("=== Per-frame evaluation summary ===")
        for k,v in metrics.items():
            print(f"{k}: {v}")
        print(f"Saved combined counts to {combined_path}")
        print(f"Saved metrics report to {report_path}")

        # Plot GT vs Pred over frames
        try:
            plt.figure(figsize=(10,4))
            plt.plot(combined.index, combined['gt'], label='GT', linewidth=2)
            plt.plot(combined.index, combined['pred'], label='Predicted', linewidth=1)
            plt.xlabel('Frame / Time')
            plt.ylabel('Count per frame')
            plt.title('Ground Truth vs Predicted counts')
            plt.legend()
            plt.grid(True, alpha=0.3)
            plot_path = os.path.join(out_dir, "gt_vs_pred.png")
            plt.tight_layout()
            plt.savefig(plot_path, dpi=150)
            plt.close()
            print(f"Saved plot to {plot_path}")
        except Exception as e:
            print("Could not save plot (matplotlib error):", e)

        return metrics

    # Mixed cases: one per_frame and other total => compare totals
    if pred_mode == 'per_frame' and gt_mode == 'total':
        pred_total = int(pred['count'].sum())
        gt_total = int(gt)
    elif pred_mode == 'total' and gt_mode == 'per_frame':
        pred_total = int(pred)
        gt_total = int(gt['count'].sum())
    else:
        raise RuntimeError("Unsupported combination of prediction/ground-truth formats.")

    total_abs_error = abs(pred_total - gt_total)
    rel_err = (total_abs_error / gt_total * 100.0) if gt_total != 0 else None
    metrics = {
        'total_gt': int(gt_total),
        'total_pred': int(pred_total),
        'total_abs_error': int(total_abs_error),
        'total_rel_error_percent': float(rel_err) if rel_err is not None else None
    }
    report_path = os.path.join(out_dir, "eval_report.csv")
    pd.DataFrame([metrics]).to_csv(report_path, index=False)
    print("=== Total evaluation summary ===")
    for k,v in metrics.items():
        print(f"{k}: {v}")
    print(f"Saved metrics report to {report_path}")
    return metrics

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate vehicle counting results.")
    parser.add_argument("--pred", type=str, default="outputs/logs/pred_counts.csv",
                        help="Path to predicted counts CSV (frame,pred_count).")
    parser.add_argument("--gt", type=str, default="data/ground_truth/gt_counts.csv",
                        help="Path to ground truth counts CSV.")
    parser.add_argument("--out", type=str, default="outputs/logs",
                        help="Output directory for reports/plots.")
    args = parser.parse_args()
    eval_from_files(args.pred, args.gt, out_dir=args.out)
