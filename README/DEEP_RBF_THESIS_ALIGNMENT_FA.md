# راهنمای ساختار و انطباق Deep-RBF

## دامنه و محدودیت بررسی تز

این راهنما بر اساس کد و مستندات موجود در مخزن `ParkinsonAiResearch` تهیه شده است. در نسخه فعلی مخزن، فایل PDF تز و اسلایدهای اصلی وجود ندارند؛ بنابراین ارجاع‌های صفحه‌ای که در کد و README فعلی آمده‌اند، در این مرحله مستقلاً با PDF تطبیق داده نشده‌اند. برای تأیید خط‌به‌خط معادلات و جزئیات، باید PDF تز و اسلایدها نیز بررسی شوند.

## معماری فعال

مسیر اصلی Deep-RBF، مدل Affine دوکلاسه است؛ نه نسخه قدیمی learned-centre که در بعضی READMEهای تاریخی توصیف شده است.

| مسیر | مسئولیت |
|---|---|
| `training/deep_rbf.py` | آموزش یک Fold از Deep-RBF چهارگروهی |
| `training/deep_rbf_folds.py` | اجرای آموزش برای چند Fold |
| `evaluation/deep_rbf.py` | بارگذاری Checkpoint، استخراج فاصله‌ها و ارزیابی |
| `evaluation/deep_rbf_thresholds.py` | انتخاب Threshold فقط با Validation/OOF توسعه |
| `evaluation/export_deep_rbf_bundle.py` | ساخت بسته inference شامل baseline و Deep-RBF |
| `training/clinical_rbf.py` | آزمایش جداگانه Clinical-only؛ مسیر اصلی تز نیست |
| `evaluation/clinical_rbf_oof.py` | ارزیابی OOF آزمایش Clinical-only |
| `model/rbf.py` | تعریف `DeepRBF` و قواعد Rejection |
| `model/deep_rbf_system.py` | ترکیب WideResNet و Deep-RBF برای inference |
| `data/rbf_augmentation.py` | تبدیل‌های مخصوص آموزش RBF |
| `utils/rbf_loss.py` | Loss چهارگروهی |
| `utils/rbf_training.py` | شمارش گروه‌ها، Oversampling و استخراج Feature هر Epoch |
| `utils/rbf_pipeline.py` | بارگذاری Checkpoint، کنترل منشأ، Prediction و گزارش |
| `utils/rbf_thresholds.py` | معیارهای Clinical و جست‌وجوی Threshold |
| `utils/rbf_participant.py` | تجمیع رأی تصویر به Participant |
| `scripts/audit_deep_rbf_baselines.py` | کنترل منشأ و همسانی ۲۵ Baseline |
| `scripts/audit_deep_rbf_readiness.py` | کنترل Baseline و Foldهای Development بدون خواندن پیکسل تصویر یا Test |

فایل‌های ریشه مثل `train_deep_rbf.py` و `eval_deep_rbf.py` پس از Refactor فقط Wrapper می‌مانند تا Notebookهای موجود خراب نشوند. منطق اصلی در پوشه‌های `training/` و `evaluation/` خواهد بود.

## منطق علمی پیاده‌سازی فعلی

### Backbone و Head

- ورودی از Baseline اختصاصی همان Fold گرفته می‌شود.
- Baseline مورد انتظار WideResNet50-2 با Feature 2048 بعدی، سه Label متخصص و Loss از نوع Focal است.
- Backbone در مرحله Deep-RBF ثابت می‌ماند و فقط Head آموزش داده می‌شود.
- برای هر یک از دو کلاس شناخته‌شده، ماتریس Affine مستقل `A` و Bias مستقل `b` وجود دارد.
- Head دو فاصله برای Control و Parkinson تولید می‌کند.
- L1 و L2 دو اجرای جدا هستند؛ واحد فاصله و Threshold آن‌ها نباید با هم مخلوط شود.
- گزینه `distance_power=p_power` فاصله را به توان p می‌رساند؛ حالت پیش‌فرض `norm` است.

### چهار گروه آموزشی

1. Expert-known Control
2. Expert-known Parkinson
3. Expert-Unknown با منشأ Clinical Control
4. Expert-Unknown با منشأ Clinical Parkinson

در Loss فعلی، نمونه‌های Known به فاصله کلاس خود و Margin کلاس مقابل وابسته‌اند. نمونه‌های Rejected با Hinge نسبت به هر دو فاصله آموزش می‌بینند. `beta` وزن بخش Rejected است و میانگین گروه‌های غیرخالی می‌تواند به‌صورت متوازن محاسبه شود.

برچسب Clinical برای ساخت دو گروه Rejected در آموزش استفاده می‌شود؛ نباید به‌عنوان ورودی تصمیم‌گیری inference استفاده شود. اگر منشأ Clinical برای یک نمونه Expert-Unknown معتبر نباشد، کد باید خطا بدهد، نه اینکه نمونه را بی‌صدا حذف کند.

پروتکل پیش‌فرض آموزش، حضور هر چهار گروه را الزامی می‌کند. گزینه `--allow-missing-groups` فقط برای Ablation صریح است و نباید نتیجه آن به‌عنوان اجرای کامل پروتکل تز گزارش شود.

### تنظیماتی که نباید به‌عنوان مقدار قطعی تز معرفی شوند

بر اساس مستندات فعلی خود مخزن، موارد زیر تنظیمات پروژه‌اند مگر اینکه PDF تز مقدار دقیق آن‌ها را تأیید کند:

- `rbf_dim=64`
- مقدار عددی Marginها و `beta`
- درجه چرخش، احتمال Flip و شدت Noise
- معیار و سیاست نهایی انتخاب Threshold
- بودجه Epoch و نرخ یادگیری

### Rejection و انتخاب Threshold

- فاصله‌ها فقط با مدل آموزش‌دیده محاسبه می‌شوند.
- Thresholdها با Validation Fold و در صورت نیاز pooled OOF توسعه انتخاب می‌شوند.
- Test نباید در جست‌وجوی Threshold یا انتخاب مدل باز شود.
- قواعد فعلی: ابتدا فاصله خیلی دور، سپس Tie دقیق، سپس Gap مبهم فقط وقتی هر دو فاصله داخل Radius باشند.
- برابری با Radius به‌تنهایی موجب Rejection نمی‌شود؛ برابری Gap نیز به‌تنهایی شرط `<` را فعال نمی‌کند، ولی Tie دقیق همیشه رد می‌شود.
- خروجی Threshold شامل Hash مدل، Baseline و Manifest است تا به Checkpoint درست متصل بماند.
- گزارش Validation برای انتخاب Threshold است و نباید به‌عنوان برآورد بی‌طرف عملکرد نهایی معرفی شود.

### Participant voting

قانون فعلی تجمیع رأی تصاویر یک Participant:
- اگر همه تصاویر Parkinson باشند: Parkinson
- اگر حداقل نصف تصاویر Control باشند: Control
- در غیر این صورت: Unknown

این قانون باید در گزارش‌ها به‌صورت صریح ثبت شود.

## فایل‌های ریشه: چه چیزی می‌ماند؟

| فایل ریشه | وضعیت بعد از Refactor |
|---|---|
| `train.py`, `train_all_folds.py`, `eval.py` | Wrapperهای Baseline؛ باقی می‌مانند |
| `train_deep_rbf.py` | Wrapper به `training.deep_rbf` |
| `train_deep_rbf_all_folds.py` | Wrapper به `training.deep_rbf_folds` |
| `eval_deep_rbf.py` | Wrapper به `evaluation.deep_rbf` |
| `tune_deep_rbf_thresholds_all_folds.py` | Wrapper به `evaluation.deep_rbf_thresholds` |
| `export_deep_rbf_bundle.py` | Wrapper به `evaluation.export_deep_rbf_bundle` |
| `train_representation.py` | Wrapper به `training.representation`؛ فقط Metric/Triplet |
| `eval_representation.py` | Wrapper به `evaluation.representation`؛ فقط Metric/Triplet |
| `train_deep_rbf_clinical.py` | Wrapper برای آزمایش Clinical-only مجزا |
| `evaluate_deep_rbf_clinical_oof.py` | Wrapper برای ارزیابی Clinical-only |

## فایل‌های آرشیوی

- `scripts/check_deep_rbf_readiness.py`: نسخه قدیمی با Hash و تنظیمات ثابت؛ جایگزین فعال آن `scripts/audit_deep_rbf_readiness.py` است.
- `apply_deep_rbf_thesis_alignment.py`: ابزار Migration قدیمی که به فایل‌های Bundle غایب وابسته بود.
- سه Notebook با نام‌های `DeepRBF_Retrain_*`: نسخه‌های قدیمی/تکراری؛ Notebook مرجع `DeepRBF_Colab_CPU_GPU.ipynb` است.
- `tests/test_deep_rbf_final_notebook copy.py`: کپی تست؛ محتوای معتبر آن به نام تست استاندارد منتقل می‌شود.

آرشیو کردن به معنی پاک‌کردن تاریخچه Git نیست؛ نسخه‌ها در مسیر `archive/` باقی می‌مانند.

## نسخه Checkpoint

پروتکل فعلی آموزش با چهار گروه، Oversampling و Augmentation باید با شناسه `deep-rbf-thesis-v2` ذخیره شود. Loader نسخه v1 را برای ارزیابی Checkpointهای قدیمی می‌پذیرد، اما Resume فقط با v2 و با تطبیق کامل Config، Baseline، Manifest و عضویت Training مجاز است.

## فرمان‌های اصلی پس از Refactor

```bash
# پیش‌بررسی Baselineها و داده‌های Development
python -m scripts.audit_deep_rbf_readiness \
  --baseline-dir /path/to/baselines \
  --manifest /path/to/fold_manifest.csv \
  --root /path/to/data \
  --output outputs/deep_rbf/readiness.json

# یک Fold
python -m training.deep_rbf \
  --baseline-checkpoint /path/to/fold01_focal_last.pt \
  --fold-id 1 --distance l1

# چند Fold
python -m training.deep_rbf_folds \
  --baseline-dir /path/to/baselines \
  --manifest /path/to/fold_manifest.csv \
  --root /path/to/data

# انتخاب Threshold فقط روی Development Validation
python -m evaluation.deep_rbf_thresholds \
  --baseline-dir /path/to/baselines \
  --deep-rbf-root /path/to/deep_rbf \
  --manifest /path/to/fold_manifest.csv \
  --root /path/to/data

# ارزیابی Validation
python -m evaluation.deep_rbf \
  --checkpoint /path/to/fold01_l1_norm/last.pt \
  --manifest /path/to/fold_manifest.csv \
  --root /path/to/data \
  --decision-config /path/to/rbf_decision.json \
  --split val
```

برای Test فقط پس از Freeze شدن پروتکل، باید `--split test --confirm-heldout-test` و Decision Config انتخاب‌شده روی Development داده شود.

## اعتبارسنجی لازم

پس از اعمال Patch:

```bash
python -m compileall -q training evaluation model utils data
python -m pytest -q \
  tests/test_deep_rbf_thesis.py \
  tests/test_deep_rbf_critical_fixes.py \
  tests/test_deep_rbf_system.py \
  tests/test_rbf_cpu_l2.py \
  tests/test_rbf_readiness.py \
  tests/test_rbf_baseline_audit.py \
  tests/test_deep_rbf_final_notebook.py \
  tests/test_representation_pipeline.py
```

این Patch ساختار و ناسازگاری‌های نسخه/تست را اصلاح می‌کند؛ کیفیت علمی مدل یا عملکرد روی Cohort واقعی را اثبات نمی‌کند. آموزش واقعی، انتخاب Hyperparameter و ارزیابی مستقل باید با داده و Baselineهای واقعی انجام شود.
