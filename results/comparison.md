# Test comparison

| Model | Accuracy | Weighted precision | Weighted recall | Weighted F1 | Macro F1 | Lowest recall | ms/image | MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Custom CNN | 84.06% | 83.86% | 84.06% | 83.55% | 83.31% | 61.00% | 2.04 | 1.63 |
| MobileNetV2 | 85.86% | 85.62% | 85.86% | 85.56% | 85.10% | 67.33% | 23.02 | 9.61 |

- Highest test accuracy — MobileNetV2
- Fastest in this batch run — Custom CNN
- Highest test macro F1 — MobileNetV2
- Streamlit default — MobileNetV2, selected by validation macro F1, then lowest class recall, then accuracy.

Macro F1 measures performance across classes. Timing includes reading cached batches of up to 32 after warm-up. Results depend on the machine and do not establish clinical reliability.
