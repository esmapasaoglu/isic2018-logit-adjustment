# `paper/` — makale

Springer Nature şablonu (`sn-jnl`, `sn-mathphys-num`), tek kolon, Türkçe. Tek kaynak dosya: `main.tex` (bölümler gömülü).

## Derleme

```bash
tectonic --keep-logs main.tex
# ya da TeX Live:
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

XeTeX (tectonic) altında `fontspec`, pdfLaTeX altında `inputenc` / `fontenc` / `lmodern` kullanılır. CI her push'ta makaleyi derler ve taşma (`Overfull`) ya da tanımsız referans olmadığını denetler.

## İçerik

| Yol | Açıklama |
|---|---|
| `main.tex`, `main.pdf` | Makale kaynağı ve derlenmiş hâli |
| `references.bib` | Kaynakça (her künye DOI / yayıncı kaydıyla doğrulandı) |
| `figures/*.tex` | pgfplots figürleri; ortak palet `main.tex` başlığında tanımlıdır |
| `figures/data/*.dat` | Figür verileri |
| `figures/scripts/*.py` | `.dat` dosyalarını `deney/sonuclar` CSV'lerinden üretir: `python paper/figures/scripts/fig_forest.py deney paper` |
| `evidence/evidence.json` | Makaledeki her sayının kaynağı (306 kayıt: değer, birim, kaynak dosya) |
| `sn-jnl.cls`, `*.bst`, `bst/` | Springer Nature şablon dosyaları (değiştirilmedi) |

Hero figürün (`figures/fig_hero.tex`) değerleri dosyaya gömülüdür. Hepsi `evidence.json` kayıtlarından alınmıştır: `CMP.P1.*`, `PH.gain-B384.*`, `PH.K-B384pLA.*`.
