# Arabic-Indic Handwritten Digit Recognition — المشروع كامل

قارئ أرقام عربية هندية (٠١٢٣٤٥٦٧٨٩) من صورة موبايل: تقطيع (segmentation) بـ OpenCV،
موديل CNN متدرّب من الصفر، وموديل transfer learning، ومقارنة بينهم — ومعاهم نسخة ويب شغالة في المتصفح.

## اللي في الريبو

| المسار | إيه ده |
|---|---|
| `src/` | كل كود البايثون: تجهيز الداتاست، الـ preprocessing، التقطيع، تدريب الـ CNN والـ transfer learning، التقييم، وقارئ السطر الواحد (`read_line.py`) |
| `models/` | الموديلات المدرَّبة: `custom_cnn.pt` (CNN من الصفر) و `ft2_page_03.jpg.pt` و `ft2_page_04.jpg.pt` (transfer learning) |
| `samples/` | صور من خطه: صفحات كاملة، صور حقيقية، صور اختبار، و `labels.csv` و `real_ground_truth.json` |
| `demo/` | 40 صورة تجربة (نضيفة، مايلة، مشوّشة، حبر رفيع) + 12 صورة stress للخطوط، ومعاهم manifest لكل مجموعة |
| `data/` | `prepare_data.py` و `data/raw/ahdd.zip` — داتاست AHDD مضغوطة |
| `site/` | نسخة الويب: نفس خطوات التقطيع مكتوبة بـ JavaScript والموديل شغال جوه المتصفح |
| `RUN_AR.md` | دليل التشغيل خطوة بخطوة بالعربي (بيئة، داتاست، تدريب، تقييم) |

## تشغيل القارئ

```
pip install -r requirements.txt
python read.py samples/test/test_page_1_bright.jpg
```

أو `python -m src.read_line --image <path> --json` لو عايز نتيجة machine-readable.
خطوات فك الداتاست والتدريب والتقييم كلها في `RUN_AR.md`.

## نسخة الويب

- الموقع: https://ehabmahmoudramadan-crypto.github.io/digits-reader/
- الكود: `site/`
- النشر: `.github/workflows/deploy.yml` بيفك أول ملف `*.tar.gz` في الريبو وينشره على GitHub Pages.
  يعني لو غيّرت في `site/`، إما تعيد بناء الـ tarball، أو تعدّل الـ workflow ينشر مجلد `site/` على طول.
