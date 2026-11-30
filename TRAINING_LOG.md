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
| 5 | 2026-11-30 | `DenseNet121` | 5-Fold CV | - | - | - | - | - | - | - | - | - | - | - | **Kernel ใหม่**: `macsarun/hospital-ml-v2` (รอผลหลังเทรน) |

---

## 2. รายชื่อโมเดลที่รองรับใน `rice/src/models/`

- [x] `EfficientNetB0` — มีผล 5-Fold CV ในเครื่องแล้ว (`rice/output/b0/`)
- [ ] `EfficientNetB1`
- [ ] `EfficientNetV2B0`
- [ ] `ResNet50V2` — มี commit เปลี่ยน config แล้ว (รอเติมผล)
- [ ] `ConvNeXtTiny`
- [ ] `DenseNet121` — config ปัจจุบันตั้งไว้เป็นตัวนี้ (รอเติมผล)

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
