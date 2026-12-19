# قارئ الأرقام العربية الهندية — نسخة الويب

تطبيق ويب بيقرا سطر أرقام عربية هندية (٠١٢٣٤٥٦٧٨٩) من صورة أو من الكاميرا.
الموديل شغال جوه المتصفح (ONNX Runtime Web) والمعالجة بـ OpenCV.js، فمفيش سيرفر ومفيش صورة بتترفع.

- `models/ft2_page_04.onnx` و `models/ft2_page_03.onnx` — الموديلان المدرَّبان، مُصدَّران من `models/*.pt`
- `js/pipeline.js` — نقل أمين لخطوات `src/preprocess.py` و `src/harvest2.py` و `src/realdata2.py`
- `js/app.js` — الواجهة والتشغيل

الموقع منشور على GitHub Pages من `site.tar.gz` عبر `.github/workflows/deploy.yml`.
