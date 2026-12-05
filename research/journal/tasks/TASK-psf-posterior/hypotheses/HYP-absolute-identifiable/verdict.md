---
type: verdict
hypothesis: HYP-absolute-identifiable
status: refuted
created: 2026-12-05
---

# Вердикт: HYP-absolute-identifiable

**Статус:** refuted

## Что подтвердилось

- Крупный масштаб/NA/дефокус частично предсказуем: PC0 R² 0.607 (Ridge
  0.862), PC3 0.241 (Ridge 0.640).
- Провал не в ёмкости: Ridge на тех же признаках даёт тот же паттерн
  (total −0.083; PC0 0.862; PC3 0.640; PC1/PC2 ≤0).
- Провал не в размерности: 16-d target даёт R² −0.062, top-1 0.038.

## Что не подтвердилось

- test total R² = **−0.039**; best epoch 1; val NLL 0.49 → 9.27.
- Тонкие PC не предсказываются: PC1 −0.109, PC2 −0.104, PC4 −0.220
  (Ridge: −0.160, −0.027, −0.106).
- retrieval top-1 0.021 (chance 0.013), coverage@90% 0.4275, OOD AUROC
  0.786, reconstruction NCC 0.899 — модель переуверена и коллапсирует
  к среднему.

Вывод: одна размытая картинка с неизвестной сценой не определяет тонкую
PSF; total R² — неправильная метрика, её перевешивают дальние PC.

## Что делаем дальше

- Перейти к relative-постановке ([[HYP-scene-nuisance]]).
- Для неидентифицируемых компонент выдавать широкую калиброванную `Sigma`,
  а не точку ([[HYP-calibration]]).
- Проверить multi-image/phase diversity — там сцена перестаёт быть nuisance.
