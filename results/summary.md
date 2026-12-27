# Results

Data: SYNTHETIC sessions (pipeline test only)

Window: 30 steps (6 s at 5 Hz). Test windows: 2226

| Model | Params | Accuracy | Macro-F1 | AUC (N/D/I/H) | ms/window |
|---|---|---|---|---|---|
| MLP | 29156 | 0.897 | 0.865 | 0.96/0.97/0.98/0.97 | 0.003 |
| CNN | 4708 | 0.829 | 0.802 | 0.90/0.92/0.94/0.91 | 0.035 |
| GRU | 4644 | 0.928 | 0.926 | 0.98/0.98/0.99/0.99 | 0.038 |
| RULES | 0 | 0.818 | 0.813 | 0.87/0.89/0.80/0.86 | - |

Best model on validation: **GRU**

## Ablation

| Inputs | Accuracy | Macro-F1 |
|---|---|---|
| camera only | 0.785 | 0.655 |
| sensors only | 0.646 | 0.727 |
| camera + sensors | 0.928 | 0.926 |
