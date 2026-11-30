import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_intake_arrays(actual_labels, predictions, initial_labels):
    """คำนวณ % การทานจริง, % การทานที่ทำนาย และ % ความคลาดเคลื่อนแบบ clip [0, 100]%

    Returns:
        dict with keys: valid_mask, actual_intake_pct, pred_intake_pct,
        intake_diff_pct (pred - actual), intake_error_pct (|pred - actual|)
    """
    actual = np.asarray(actual_labels, dtype=float).flatten()
    pred = np.asarray(predictions, dtype=float).flatten()
    initial = np.asarray(initial_labels, dtype=float).flatten()

    valid_mask = initial > 0
    safe_initial = np.where(valid_mask, initial, 1.0)

    actual_intake_pct = np.clip((safe_initial - actual) / safe_initial * 100.0, 0.0, 100.0)
    pred_clipped = np.clip(pred, 0.0, safe_initial)
    pred_intake_pct = np.clip((safe_initial - pred_clipped) / safe_initial * 100.0, 0.0, 100.0)

    intake_diff_pct = pred_intake_pct - actual_intake_pct
    intake_error_pct = np.abs(intake_diff_pct)

    return {
        "valid_mask": valid_mask,
        "actual_intake_pct": actual_intake_pct,
        "pred_intake_pct": pred_intake_pct,
        "intake_diff_pct": intake_diff_pct,
        "intake_error_pct": intake_error_pct,
    }


def calculate_metrics(actual_labels, predictions, initial_labels=None):
    """คำนวณสถิติความแม่นยำสำหรับการประมาณการน้ำหนักและ % การรับประทาน:

    - MAE: ค่าคลาดเคลื่อนเฉลี่ย (กรัม)
    - RMSE: รากที่สองของค่าคลาดเคลื่อนกำลังสองเฉลี่ย
    - R²: สัมประสิทธิ์การตัดสินใจ
    - MAPE: เปอร์เซ็นต์ความคลาดเคลื่อนเฉลี่ยรายจาน (เฉพาะ actual > 0)
    - WAPE: เปอร์เซ็นต์ความคลาดเคลื่อนรวม sum(|error|) / sum(actual) * 100
    - Acc ±5g / ±10g: อัตราส่วนภาพที่ทายได้แม่นยำในกรอบ ±5g และ ±10g
    - Acc ±10% / ±15%: อัตราส่วนภาพที่ทายได้แม่นยำในกรอบ ±10% และ ±15% (เฉพาะ actual > 0)
    - Clinical Intake % (เมื่อส่ง initial_labels): intake_mae_pct, intake_bias_pct,
      intake_acc_within_10pct, intake_acc_within_15pct
    """
    actual = np.asarray(actual_labels, dtype=float).flatten()
    pred = np.asarray(predictions, dtype=float).flatten()

    mae = mean_absolute_error(actual, pred)
    rmse = np.sqrt(mean_squared_error(actual, pred))
    r2 = r2_score(actual, pred) if len(actual) > 1 else 0.0

    errors = np.abs(actual - pred)

    # คำนวณเปอร์เซ็นต์ความคลาดเคลื่อนรายภาพ (ตัดกรณีที่ actual <= 0 ออกเพื่อกันหารด้วย 0)
    non_zero_mask = actual > 0
    if np.any(non_zero_mask):
        pct_errors = errors[non_zero_mask] / actual[non_zero_mask] * 100.0
        mape = float(np.mean(pct_errors))
        acc_within_10pct = float(np.mean(pct_errors <= 10.0) * 100.0)
        acc_within_15pct = float(np.mean(pct_errors <= 15.0) * 100.0)
    else:
        mape = 0.0
        acc_within_10pct = 0.0
        acc_within_15pct = 0.0

    total_actual = float(np.sum(actual))
    wape = float(np.sum(errors) / total_actual * 100.0) if total_actual > 0 else 0.0

    acc_within_5g = float(np.mean(errors <= 5.0) * 100.0)
    acc_within_10g = float(np.mean(errors <= 10.0) * 100.0)

    metrics = {
        "mae": float(mae),
        "rmse": float(rmse),
        "r2": float(r2),
        "mape": mape,
        "wape": wape,
        "acc_within_5g": acc_within_5g,
        "acc_within_10g": acc_within_10g,
        "acc_within_10pct": acc_within_10pct,
        "acc_within_15pct": acc_within_15pct,
    }

    if initial_labels is not None:
        intake = compute_intake_arrays(actual, pred, initial_labels)
        valid_mask = intake["valid_mask"]
        if np.any(valid_mask):
            err_pct = intake["intake_error_pct"][valid_mask]
            diff_pct = intake["intake_diff_pct"][valid_mask]
            metrics["intake_mae_pct"] = float(np.mean(err_pct))
            metrics["intake_bias_pct"] = float(np.mean(diff_pct))
            metrics["intake_acc_within_10pct"] = float(np.mean(err_pct <= 10.0) * 100.0)
            metrics["intake_acc_within_15pct"] = float(np.mean(err_pct <= 15.0) * 100.0)
        else:
            metrics["intake_mae_pct"] = 0.0
            metrics["intake_bias_pct"] = 0.0
            metrics["intake_acc_within_10pct"] = 0.0
            metrics["intake_acc_within_15pct"] = 0.0

    return metrics
