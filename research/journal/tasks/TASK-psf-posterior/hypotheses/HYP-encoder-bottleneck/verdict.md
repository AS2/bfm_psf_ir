---
type: verdict
hypothesis: HYP-encoder-bottleneck
status: refuted
created: 2026-12-05
---

# Вердикт: HYP-encoder-bottleneck

**Статус:** refuted

## Что подтвердилось

- Spectral/hybrid энкодеры улучшают NLL и калибровку: NLL 0.354–0.393
  против 0.646 у CLIP-модели; coverage 0.67–0.69.
- Custom low-level CNN лучше калиброван, чем CLIP-MLP (coverage 0.674
  против 0.43).

## Что не подтвердилось

Пять вариантов (CLIP, DINO, custom CNN, spectral, hybrid) дают один паттерн:

| энкодер | PC0 | PC3 | тонкие PC | NLL | coverage |
|---|---:|---:|---:|---:|---:|
| CLIP (Ridge) | 0.86 | 0.64 | ≤0 | — | — |
| DINO (Ridge) | 0.61 | 0.36 | ≤0 | — | — |
| custom pixel CNN | 0.30 | 0.10 | ≤0 | 0.366 | 0.674 |
| spectral CNN | 0.20 | −0.00 | ≤0 | 0.393 | 0.687 |
| hybrid | 0.30 | 0.14 | ≤0.04 | 0.354 | 0.673 |

DINO хуже CLIP даже на крупных компонентах; hybrid теряет retrieval
(top-1 0.0); spectral не вытаскивает тонкие PC. Это не выбор энкодера,
а информационный предел одной картинки с неизвестной сценой.

## Что делаем дальше

- Признать предел одной картинки и перейти к relative/multi-image.
- Low-level вход всё равно нужен: на CLIP relative не работает, на
  пикселях — работает ([[HYP-scene-nuisance]]).
