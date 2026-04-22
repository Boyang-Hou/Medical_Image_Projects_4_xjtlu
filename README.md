# Pathology Image-Report Fusion Assisted Diagnosis System
Demo task for Dr. Gan, due 2026-04-23 5pm

# Medical Image Projects — XJTLU

## Task A: PCam Binary Classification (ResNet50)

Pathology Image-Report Fusion Assisted Diagnosis System  
Supervisor: Dr. Hong Seng Gan (AIAC, XJTLU)

**Dataset**: [Histopathologic Cancer Detection](https://www.kaggle.com/competitions/histopathologic-cancer-detection)  
**Result**: Val AUC = 0.9943, Val Acc = 0.9697 (epoch 3)  
**Benchmark**: Veeling et al. 2018, AUC = 0.963

### Usage
```bash
python task_a_baseline.py
python task_a_baseline.py --debug  # smoke test
```
