# Индекс фактов

Однострочные наблюдения журнала. Полные формулировки, условия и проверка —
в файлах фактов.

| id | наблюдение |
|---|---|
| [FACT-psf-functional-distance](fact-psf-functional-distance.md) | MSE разницы размытий двух PSF равен спектральной свёртке `S_x·|ΔH|²` и воспроизводит реальный RMSE со Spearman 0.998. |
| [FACT-psf-dataset-grid](fact-psf-dataset-grid.md) | `psf_micro_grid_10k` — сбалансированный grid из 10 000 PSF: 10 objectives × 8 семейств × 5 severity × 5 depth bins × 5 повторов. |
| [FACT-nuisance-dominance](fact-nuisance-dominance.md) | Глобально расстояние между PSF задают режим, масштаб и z; семейство аберраций объясняет лишь 0.005% дисперсии. |
| [FACT-tails-vs-asymmetry](fact-tails-vs-asymmetry.md) | Большие хвосты PSF даёт widefield с высоким z, а сильные асимметрии — confocal astigmatism; это разные популяции. |
| [FACT-image-psf-information-gap](fact-image-psf-information-gap.md) | Metadata объясняет 54% дисперсии PSF, картинка при неизвестной сцене — 2%, при фиксированной — 99.95%. |
| [FACT-fisher-rank](fact-fisher-rank.md) | В image-space Fisher для Zernike-мод effective rank ≈2.9 при condition ≈2400, то есть тонкие моды плохо обусловлены. |
