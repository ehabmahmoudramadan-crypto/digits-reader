# تشغيل المشروع كامل — دليل خطوة بخطوة

الحزمة دي فيها:
- **قارئ الأرقام**: بيقرا سطر أرقام عربية هندية (٠١٢٣٤٥٦٧٨٩) من صورة موبايل.
- **الداتاست**: AHDD (60,000 صورة تدريب + 10,000 اختبار) موجودة مضغوطة في `data/raw/ahdd.zip`.
- **التدريب**: سكربتات تدريب الـ CNN والـ transfer learning والتقييم، وكلها بتقرا من نفس المجلد.
- **صفحاتك**: كل الصفحات اللي اتجمعت من خطك في `samples/pages/` و `samples/real/`، والصورتين التجربة في `samples/test/`.

المطلوب: Python 3.10 أو أحدث، و VS Code (أو أي تيرمنال). مساحة فاضية على الأقل 1 جيجا
(فك الضغط + الداتاست المعالَجة + الموديلات).

---

## 1. فك الضغط

فك ضغط الحزمة في أي مكان، مثلًا `Desktop\arabic-digits-full`، وبعدين افتح المجلد ده في VS Code
من `File > Open Folder`. **مهم:** كل الأوامر اللي جاية بتتنفذ من جوه المجلد ده بالظبط.

## 2. افتح Terminal جوه المجلد

في VS Code: `Terminal > New Terminal`. اتأكد إن المسار فيه `arabic-digits-full`.

## 3. اعمل بيئة افتراضية

```
python -m venv .venv
```

## 4. نشّط البيئة

- **Windows (PowerShell):**
```
.venv\Scripts\Activate.ps1
```
لو ظهر `running scripts is disabled`، نفّذ مرة واحدة وبعدين جرّب تاني:
```
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

- **Windows (Command Prompt):**
```
.venv\Scripts\activate.bat
```

- **macOS / Linux:**
```
source .venv/bin/activate
```

بعد التنشيط هتلاقي `(.venv)` في أول سطر التيرمنال.

## 5. ثبّت المتطلبات

```
python -m pip install --upgrade pip
```

```
pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

```
pip install -r requirements.txt
```

السطر الأول بيجب نسخة CPU من torch و torchvision (أصغر بكتير من نسخة الـ GPU). السطر التاني
بيجيب الباقي: numpy و opencv و pandas و scikit-learn و matplotlib.

لو عندك كارت NVIDIA وعايز تسرّع التدريب، استخدم نسخة الـ GPU من موقع pytorch بدل السطر الأول.

## 6. تجربة سريعة: شغّل القارئ على صورة موجودة (ثانيتين)

```
python read.py samples/test/test_page_1_bright.jpg
```

المفروض يطبع:

```
image test_page_1_bright.jpg   ink mode sat   glyphs found 10   ink fraction 0.0076
  candidate flatten  glyphs  10  height outliers 0  mean p 0.97  ink 0.0048
  candidate flat     glyphs  10  height outliers 0  mean p 0.97  ink 0.0051
  candidate sat      glyphs  10  height outliers 0  mean p 0.99  ink 0.0076
  candidate grey     glyphs   9  height outliers 0  mean p 0.71  ink 0.0071

read (left to right): 0173191205

  pos  1  0  p=0.99   next 4 p=0.00   margin 0.99   height x0.27
  ...
second fine-tuned model: 0173191206
  positions where the two models disagree: [10]
```

لو الخطوة دي مشت، يبقى التثبيت سليم.

## 7. حضّر الداتاست (فك ضغط + معالجة)

```
python data/prepare_data.py
```

السكربت بيفك `data/raw/ahdd.zip` تلقائيًا لو الـ csv مش موجودة، وبعدين بيعدّي كل صورة على
خطوات الـ OpenCV (عتبة، تنضيف، قص على الحبر، توسيط، تحجيم 28×28)، ويقسم الداتاست ويحفظها في
`data/processed/` كـ `train.npz` و `val.npz` و `test.npz`.

الوقت المقاس: **حوالي 5 ثواني** للمعالجة نفسها (غير فك الضغط اللي بياخد ثواني وبيحصل مرة واحدة).
هتلاقي في الآخر:

```
saved train.npz  n=54000  ...
saved val.npz    n=6000   ...
saved test.npz   n=10000  ...
```

## 8. درّب الـ Custom CNN

تشغيل سريع (epoch واحد) للتأكد إن كل حاجة شغالة:

```
python -m src.train_cnn --epochs 1 --out models/my_cnn.pt
```

الوقت المقاس: **38 ثانية** لـ 54,000 صورة (epoch واحد، نواة CPU واحدة). النتيجة في الآخر:

```
epoch 1/1: train loss 0.3152 acc 0.9053 | val loss 0.0400 acc 0.9865 | 38.3s
```

التدريب الكامل اللي في التقرير (6 epochs):

```
python -m src.train_cnn --epochs 6 --out models/my_cnn_6ep.pt
```

الوقت المقاس: **حوالي 4 دقايق** (0.6 دقيقة للـ epoch). على لابتوب أبطأ ممكن توصل 10-15 دقيقة.
خلي بالك: من غير `--out` السكربت بيكتب على `models/custom_cnn.pt`، يعني بيستبدل الموديل الأصلي
اللي في الحزمة. عشان كده بنكتب الاسم بنفسنا.

لو جهازك فيه أكتر من نواة، زوّد السرعة:

```
python -m src.train_cnn --epochs 6 --threads 4 --out models/my_cnn_6ep.pt
```

## 9. قيّم الموديل على الـ test split

```
python -m src.eval_checkpoint --ckpt models/my_cnn.pt
```

الوقت المقاس: **6 ثواني**. الخرج:

```
{
  "checkpoint": "models/my_cnn.pt",
  "test_accuracy": 0.9841,
  "demo_exact": 0.7,
  "demo_digit_accuracy": 0.8347,
  "demo_images": 40
}
```

- `test_accuracy`: دقة الأرقام على 10,000 صورة اختبار ما دخلتش التدريب.
- `demo_exact`: نسبة الأرقام الكاملة اللي اتقرت صح من 40 صورة شبه الصور الحقيقية.
- الـ epoch الواحد بيوصل 98.41%؛ الـ 6 epochs بتوصل 99.30% (الموديل اللي في `models/custom_cnn.pt`).

## 10. تدريب الـ transfer learning (اختياري)

```
python -m src.train_transfer --limit 12000 --epochs-head 2 --epochs-ft 1
```

الوقت المقاس: **حوالي دقيقة للـ epoch** على 12,000 صورة، يعني 4-5 دقايق للوصفة دي.

**ملاحظة مهمة:** أول تشغيل للـ transfer محتاج إنترنت، لأنه بينزّل أوزان MobileNetV2 المدرّبة على
ImageNet (حوالي 14 ميجا) مرة واحدة. لو النت قطع، الأمر هيقف عند السطر ده.

نسخة أصغر للتجربة السريعة (دقيقتين):

```
python -m src.train_transfer --limit 2000 --epochs-head 1 --epochs-ft 0 --out models/my_transfer.pt
```

## 11. شغّل القارئ على صورة من عندك

حطّ الصورة في أي مكان جوه المجلد (مثلًا `samples/my/`)، وبعدين:

```
python read.py samples/my/my_number.jpg
```

قواعد الصورة:
- سطر واحد من الأرقام، أفقي، ورقة فاتحة، قلم غامق.
- تصوير من فوق مباشرة مش بزاوية، وإضاءة متساوية.
- كل رقم ظاهر كامل، من غير قص من الجناب.

## 12. إزاي تقرا خرج القارئ

| الخرج | معناه |
| --- | --- |
| `ink mode` | طريقة فصل الحبر عن الورق اللي القارئ اختارها للصورة دي |
| `glyphs found` | عدد الأرقام اللي التقطيع لقاها. لازم يساوي عدد الأرقام اللي كتبتها |
| `read (left to right)` | السلسلة زي ما القارئ قراها، من الشمال لليمين |
| `p` | ثقة النموذج في الرقم اللي اختاره (من 0 لـ1) |
| `next` / `margin` | الرقم التاني المحتمل والفرق بينهم؛ `margin` صغير = قرار مش واثق |
| `second fine-tuned model` | موديل تاني مدرّب على نفس خطك؛ لو اختلف مع الأول خد بالك من المكان ده |

الأرقام العربية الهندية بتتكتب وتتقرا من الشمال لليمين زي ١٢٣ = 123.

## 13. لو ظهر خطأ

- `ModuleNotFoundError: No module named 'cv2'` → التثبيت مكملش: `pip install opencv-python`.
- `No module named 'torch'` → اتأكد إن `(.venv)` ظاهر في التيرمنال وإن التثبيت كمل.
- `FileNotFoundError: data/processed/train.npz` → ما شغّلتش خطوة 7: `python data/prepare_data.py`.
- `no glyphs found in this image` → الصورة فاتحة أوي، أو الأرقام صغيرة أوي، أو مش سطر واحد.
- `warning: no ink mode gave a clean single line` → التقطيع مش نضيف؛ جرّب صورة أوضح.
- تدريب بطيء جدًا → غالبًا بتستخدم نسخة torch الكبيرة؛ استخدم سطر `--index-url .../cpu` في خطوة 5.
- `HTTPError` أو timeout في خطوة 10 → مفيش إنترنت لأول تحميل لأوزان MobileNetV2.

## 14. حدود النموذج (اقراها قبل ما تحكم على النتيجة)

- موديل القارئ (`ft2_*.pt`) مدرّب على **خطك انت**؛ على خط تاني النتيجة بتنزل.
- الأرقام المطبوعة من الكيبورد مش من شغله: مش بيقراها.
- على الصور الغامقة أو اللي فيها ظل، التقطيع بيلاقي الأرقام بس التصنيف بيغلط أكتر.
- الـ ٢ والـ ٣ والـ ٤ والـ ٥ والـ ٩ أكتر أرقام بيتلخبط فيها لأن شكلهم في خطك قريب.
- الـ ٠ عندك نقطة صغيرة؛ لو `glyphs found` أقل من عدد الأرقام بواحد، دوّر على النقطة الأول.


## 15. تجربة موديل خطك (writer model) — على صفحاتك الحقيقية

الحزمة فيها صفحاتك: `samples/pages/` (page_03 لحد page_11)، والصورتين القديمة في `samples/real/`
مع ليبلاتهم في `samples/real_ground_truth.json`، والصورتين التجربة في `samples/test/`.

**قبل ما تبدأ:** لازم تكون عملت خطوة 7 (`python data/prepare_data.py`)، لأن الفاين-تيون بيستخدم
جزء من AHDD مع صفحاتك عشان الموديل ما ينساش باقي الأرقام.

**أ) الهارفيست: شوف كل صفحة بتطلّع كام**

```
python -m src.realdata2
```

بيطبع لكل صفحة عدد السطور المكتشفة والمقبولة، وفي الآخر عدد القطع لكل رقم. المتوقع:
**150 قطعة، 15 لكل رقم** (page_03: 7 سطور من 12، page_04: 5 من 11، photo_01: 3 سطور).
page_05 بتطلع صفر لأن الورقة رمادية والحبر قريب من لونها فالسطور بتلتحم.

**ب) صفحتي الأصفار والآحاد (page_08 و page_09)**

```
python -m src.extras2
```

**ج) صفحات الكلاس الواحد (page_10 فيها ٢ و ٨، page_11 فيها ٣ ٤ ٩ ٥ ٠)**

```
python -m src.classpage
```

المتوقع: page_10 → **81 قطعة** (42 اثنين، 39 ثمانية)، page_11 → **37 قطعة** (5:11، 9:10، 4:9، 3:7)
مع ملاحظة إن عمود الصفر في page_11 اترمى لأن الماسك بيملا الحلقة الرفيعة ويحوّلها بقعة.

**د) فاين-تيون قصير (epoch واحد) — 43 ثانية**

```
python -m src.ft2 --hold page_03.jpg --epochs 1 --aug 40 --ahdd 4000 --hard-boost 3 --hard-classes 9,4 --out report/ft2_short.json
```

النتيجة المقاسة: **18.6%** للموديل الأصلي على page_03 (صفحة محجوزة ما دخلتش التدريب) →
**70.0%** بعد epoch واحد. ده أسرع طريق للتأكد إن مسار التدريب على خطك شغال.

**هـ) الوصفة الكاملة اللي في التقرير (3 epochs)**

```
python -m src.ft2 --hold page_03.jpg --epochs 3 --aug 60 --ahdd 8000 --hard-boost 3 --hard-classes 9,4 --out report/ft2_full.json
```

الوقت: **2-3 دقايق**. النتيجة المتوقعة: حوالي **74.3%** على page_03 (بتتغير ±3 نقاط مع الـ seed).

**و) نفس الوصفة والصفحة التانية محجوزة**

```
python -m src.ft2 --hold page_04.jpg --epochs 3 --aug 60 --ahdd 8000 --hard-boost 3 --hard-classes 9,4 --out report/ft2_full_p4.json
```

المتوقع: حوالي **68.0%** على page_04.

**ملاحظة أمينة قبل ما تقارن الأرقام:** مجموعتك الحقيقية صغيرة — 150 رقم في سطور كاملة،
و81 قطعة (٢/٨)، و37 قطعة (٣ ٤ ٩ ٥ ٠)، وأصفار وآحاد page_08 و page_09. عشان كده الفاين-تيون
على صفحاتك لوحدها مش هيوصل لدقة الموديل اللي في الحزمة (99.30%)، والسبب مش إن الكود ناقص:
الموديل الأصلي اتدرب على 60,000 صورة AHDD. اللي بتعمله صفحاتك إنها بتعلّم الموديل شكل قلمك،
والـ AHDD replay (المعامل `--ahdd`) بيمنعه ينسى باقي الأرقام.

**ملاحظتان عن الصفحات:** page_07 موجودة في المجلد بس مش داخلة في أي رقم (الصفحة معكوسة)،
وصفحة ٢/٨ اسمها page_10 وفيها 3 أعمدة ٨ على الشمال و4 أعمدة ٢ على اليمين.

## 16. الملفات المهمة

```
read.py                      ← تشغيل القارئ
requirements.txt             ← المتطلبات
data/raw/ahdd.zip            ← داتاست AHDD (13.9 ميجا مضغوطة)
data/prepare_data.py         ← فك الضغط + المعالجة + التقسيم
src/train_cnn.py             ← تدريب الـ Custom CNN
src/train_transfer.py        ← تدريب MobileNetV2 (transfer learning)
src/eval_checkpoint.py       ← تقييم موديل على test split
src/evaluate.py              ← التقييم الكامل + الأشكال (بيحتاج مجلد demo)
src/read_line.py             ← قارئ السطر الواحد
src/read_one.py              ← قارئ لصفحة فيها أكتر من سطر
src/preprocess.py            ← خطوات المعالجة
src/dataset.py               ← الداتا لودر والزيادة (augmentation)
src/models.py                ← تعريف الـ CNN والموديلات
src/ft2.py                   ← الفاين-تيون على خطك وقراءة السطور
src/realdata2.py             ← هارفيست صفحات الأرقام (python -m src.realdata2)
src/extras2.py               ← أصفار وآحاد page_08 و page_09
src/classpage.py             ← صفحات الكلاس الواحد page_10 و page_11
src/config.py                ← المسارات والثوابت
models/custom_cnn.pt         ← الموديل الأساسي (99.30% على test)
models/ft2_page_04.jpg.pt    ← موديل خطك (القارئ الأساسي)
models/ft2_page_03.jpg.pt    ← موديل خطك (رأي ثاني)
samples/pages/               ← صفحاتك (page_03 … page_11)
samples/real/                ← الصورتين القديمة + ليبلاتهم
samples/test/                ← صورتين تجربة
demo/                        ← 40 صورة شبه الحقيقية + manifest
```

كل المسارات في `src/config.py` نسبية لجذر المجلد، فالحزمة بتشتغل من أي مكان من غير تعديل.
