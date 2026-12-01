# Training Log — Hospital ML

ไฟล์สำหรับบันทึกประวัติการเทรนโมเดลทั้งหมดในโปรเจกต์ อัปเดตทุกครั้งหลังเทรนเสร็จเพื่อดูย้อนหลังได้ง่าย

- **Kaggle Kernel ปัจจุบัน**: `macsarun/hospital-ml-v2` (`Hospital ML v2` — ใช้รันได้ทุก task และทุกโมเดล)
- **โมเดลรอบปัจจุบัน**: `DenseNet121` (Task: `rice`, 5-Fold CV, รวมตัววัด % ใหม่: `WAPE`, `Acc ±10%/±15%`, `Intake %`)

---

## 1. ตารางสรุปผลการเทรน (Task: `rice`)

| รอบที่ | วันที่ | โมเดล (Backbone) | โหมด | MAE (g) | RMSE (g) | R² | MAPE (%) | WAPE (%) | Acc ±5g | Acc ±10g | Intake MAE% | Intake Bias% | In±10% | In±15% | สถานะ / หมายเหตุ |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 | 2026-09-11 | *(ไม่ระบุในไฟล์ผลลัพธ์)* | Single Split | 6.30 | 7.49 | 0.9641 | 18.35% | - | 40.0% | 82.0% | - | - | - | - | Kernel เดิม `hospital-ml-training` (`rice/output/rice_metrics_summary.json`) |
| 2 | 2026-09-16 | `EfficientNetB0` | 5-Fold CV | 6.52 ± 0.66 | 8.06 ± 0.87 | 0.9570 ± 0.0089 | 22.56% | - | 45.6% | 78.9% | - | - | - | - | Kernel เดิม `hospital-ml-training` (`rice/output/b0/rice_kfold_metrics.json`) |
| 3 | 2026-09-18 | `ResNet50V2` | 5-Fold CV | - | - | - | - | - | - | - | - | - | - | - | Kernel เดิม `hospital-ml-training` (commit `d5484cd`, ยังไม่ได้นำผลมาใส่) |
| 4 | 2026-09-21 | `DenseNet121` | 5-Fold CV | - | - | - | - | - | - | - | - | - | - | - | Kernel เดิม `hospital-ml-training` (commit `1997d13`, ยังไม่ได้นำผลมาใส่) |
| 5 | 2026-11-30 | `DenseNet121` | 5-Fold CV (Ensemble) | 4.98 | 6.03 | 0.9732 | 11.59% | 8.08% | 58.0% | 88.0% | 3.97% | -1.91% | 98.0% | 100.0% | `macsarun/hospital-ml-v2` (Mean CV MAE 5.07±0.88, WAPE 8.34%, `rice/output/densenet121/`) |
| 6 | 2026-11-30 | `EfficientNetB0` | 5-Fold CV (Ensemble) | 8.46 | 9.76 | 0.9296 | 21.25% | 13.72% | 32.0% | 62.0% | 6.83% | -1.83% | 82.0% | 98.0% | `macsarun/hospital-ml-v2` (Mean CV MAE 6.49±0.47, WAPE 10.68%, `rice/output/efficientnetb0/`) |
| 7 | 2026-12-01 | `EfficientNetB1` | 5-Fold CV (Ensemble) | 5.99 | 7.72 | 0.9559 | 15.59% | 9.72% | 50.0% | 80.0% | 4.76% | +1.46% | 88.0% | 98.0% | `macsarun/hospital-ml-v2` (Mean CV MAE 6.89±0.96, WAPE 11.30%, `rice/output/efficientnetb1/`) |
| 8 | 2026-12-01 | `EfficientNetV2B0` | 5-Fold CV (Ensemble) | 6.53 | 8.09 | 0.9516 | 16.34% | 10.59% | 46.0% | 78.0% | 5.27% | -0.88% | 84.0% | 100.0% | `macsarun/hospital-ml-v2` (Mean CV MAE 6.38±0.56, WAPE 10.49%, `rice/output/efficientnetv2b0/`) |
| 9 | 2026-12-01 | `ResNet50V2` | 5-Fold CV (Ensemble) | 4.24 | 5.69 | 0.9761 | 9.55% | 6.87% | 68.0% | 90.0% | 3.38% | -1.07% | 96.0% | 100.0% | `macsarun/hospital-ml-v2` (Mean CV MAE 4.55±0.68, WAPE 7.50%, `rice/output/resnet50v2/`) |
| 10 | 2026-12-01 | `ConvNeXtTiny` | 5-Fold CV (Ensemble) | 11.78 | 14.55 | 0.8436 | 32.24% | 19.10% | 24.0% | 46.0% | 9.50% | +5.29% | 64.0% | 82.0% | `macsarun/hospital-ml-v2` (Mean CV MAE 11.98±1.72, WAPE 19.72%, `rice/output/convnext_tiny/`) |

---

## 2. รายชื่อโมเดลที่รองรับใน `rice/src/models/`

- [x] `EfficientNetB0` — เทรนครบ 5-Fold + Ensemble แล้ว (`rice/output/efficientnetb0/`, MAE 8.46g, WAPE 13.72%, Intake Acc ±10% = 82.0%)
- [x] `EfficientNetB1` — เทรนครบ 5-Fold + Ensemble แล้ว (`rice/output/efficientnetb1/`, MAE 5.99g, WAPE 9.72%, Intake Acc ±10% = 88.0%)
- [x] `EfficientNetV2B0` — เทรนครบ 5-Fold + Ensemble แล้ว (`rice/output/efficientnetv2b0/`, MAE 6.53g, WAPE 10.59%, Intake Acc ±10% = 84.0%)
- [x] `ResNet50V2` — เทรนครบ 5-Fold + Ensemble แล้ว (`rice/output/resnet50v2/`, **อันดับ 1**: MAE 4.24g, WAPE 6.87%, Intake MAE 3.38%, In±10% = 96.0%)
- [x] `ConvNeXtTiny` — เทรนครบ 5-Fold + Ensemble แล้ว (`rice/output/convnext_tiny/`, MAE 11.78g, WAPE 19.10%, Intake Acc ±10% = 64.0%)
- [x] `DenseNet121` — เทรนครบ 5-Fold + Ensemble แล้ว (`rice/output/densenet121/`, **อันดับ 2**: MAE 4.98g, WAPE 8.08%, Intake MAE 3.97%, In±10% = 98.0%)

---

## 3. งานอื่น ๆ ในโปรเจกต์ (`before` / `after`)

| Task | วันที่ | โมเดล | ผลลัพธ์หลัก | สถานะ |
| :--- | :---: | :--- | :--- | :--- |
| `before` | - | YOLOv8s-seg | - | ยังไม่เริ่มเทรน (ไฟล์ใน `before/src/` ยังว่าง) |
| `after_yolo` | - | YOLOv8n | - | ยังไม่เริ่มเทรน (ไฟล์ใน `after/src/` ยังว่าง) |
| `after_reg` | - | Regression | - | ยังไม่เริ่มเทรน (ไฟล์ใน `after/src/` ยังว่าง) |

---

## 4. Template สำหรับบันทึกรอบใหม่

คัดลอกแถวด้านล่างไปเพิ่มในตารางด้านบนหลังเทรนเสร็จ:

```markdown
| <รอบที่> | YYYY-MM-DD | `<Backbone>` | 5-Fold CV / Single | <MAE> | <RMSE> | <R2> | <Acc5g>% | <Acc10g>% | <หมายเหตุ / commit> |
```
