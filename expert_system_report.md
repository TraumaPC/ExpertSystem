# Отчёт об экспертной системе анализа КТ лёгких

**Объект анализа:** проект `C:\Users\peace\AppData\Local\Diplom\ExpertSystem` (далее — `ExpertSystem`), конфигурация и внешние зависимости в смежных каталогах рабочей области `C:\Users\peace\AppData\Local\Diplom`.

**Метод:** чтение исходного кода проекта (`README.md`, `requirements.txt`, `run_app.bat`, `app/**`, `tests/**`), чтение конфигурации и исходного кода внешнего проекта `DeepLung`, а также фактический запуск доступных проверок. Исходный код проекта в ходе подготовки отчёта не изменялся; созданы/перезаписаны только `expert_system_report.md` и архив `expert_system_review.zip`.

**Правило ссылок:** после каждого важного утверждения указан файл и функция/класс (иногда константа/поле), на основании которых сделан вывод, в форме `путь::символ`. Внешние файлы DeepLung обозначаются префиксом `DeepLung/...` относительно `C:\Users\peace\AppData\Local\Diplom\DeepLung`.

---

## Сводка по статусу: реализовано и проверено / реализовано, но не проверено / отсутствует

### A. Реализовано и проверено (фактически запущено в текущей среде, выводы по raw-логу)

| Что проверено | Команда и фактический результат | Основание в коде |
| --- | --- | --- |
| 24 кейса правил Fleischner (18 фикстурных + 6 граничных), плюс проверки `insufficient_data`, `out_of_scope`, неподдерживаемой комбинации | `python tests/test_fleischner.py` → `cases: 24`, `failures: 0` | `tests/test_fleischner.py::main`, `app/core/fleischner.py::evaluate_fleischner` |
| Разбор `.mhd`, поиск парного `.raw`, ошибки при отсутствии/неоднозначности заголовка, ручной выбор; преобразования координат с ненулевым origin, неединичным spacing, поворотом, `isflip`; HU-окнирование реального среза; пересечение срезов в 3 плоскостях; отрисовка `QPixmap`; совпадение предобработки с кэшем DeepLung; локализация правил; встроенный кириллический шрифт PDF; состояния UI и сохранение правок | `python tests/test_desktop.py` → `проверок: 32, ошибок: 0` (README утверждает «30», цифра в README устарела) | `tests/test_desktop.py::main` и функции `test_mhd_resolution`, `test_coordinate_transforms`, `test_slice_intersection_and_window`, `test_preprocess_parity_with_deeplung`, `test_rules_and_pdf`, `test_ui_states` |
| Выбор `.raw`/`.zraw` и поиск `.mhd`, тема light/dark с сохранением в `QSettings`, предупреждающий баннер, полноэкранный просмотр, синхронизация управления, скрытие/показ меток, переход к кандидату | `python tests/test_new_features.py` → `Checks: 23, Failures: 0` | `tests/test_new_features.py::main` и функции `test_raw_zraw_resolution`, `test_theme_and_banner`, `test_fullscreen_and_markers` |
| Генерация PDF с кириллицей и встроенным TTF-шрифтом (`/FontFile2`) на синтетических данных; файл `tests/smoke_report.pdf` (92823 байта) | `python tests/smoke_report.py` → `pdf_bytes 92823`, `cyrillic_font_embedded True`, `status Рекомендация сформирована`, `rule gt0014` | `tests/smoke_report.py::main`, `app/core/report.py::build_report_pdf` |
| Сопоставление адаптера с прямым `predict_volume` на реальном кэше `preprocessed_smoke` (46 кандидатов, точное совпадение после округления до 6 знаков) | `python tests/compare_deeplung_adapter.py` → `direct_count: 46`, `adapter_count: 46`, `exact_match_after_round6: True`, `direct_timing_s: 146.96`, `adapter_timing_s: 146.59` | `tests/compare_deeplung_adapter.py::main`, `app/core/deeplung_runner.py::run_inference`, `DeepLung/deeplung/inference.py::predict_volume` |
| Сквозной конвейер `.mhd → AnalysisWorker → UI → PDF` на реальном LUNA16-скане с полным совпадением детекций с эталонным DeepLung | `python tests/test_e2e_desktop.py` → 10 проверок `OK`, `ошибок: 0`; `кандидатов=20`, `адаптер=20, direct=20`, `PDF bytes=95427` | `tests/test_e2e_desktop.py::main`, `app/core/analysis_worker.py::AnalysisWorker.run`, `app/ui/desktop_app.py::DesktopWindow._on_analysis_finished`, `app/core/report.py::build_report_pdf` |

### B. Реализовано, но не проверено (или проверено только косвенно / заявлено в README)

- Инференс на CUDA/AMP: в текущей среде проверки запускались на CPU (`resolve_device("auto")` выбирает CUDA только при `torch.cuda.is_available()` — `app/core/deeplung_runner.py::resolve_device`); ветка `amp` в `run_inference` активируется только для CUDA.
- Чтение NRRD/NHDR, NIfTI и DICOM ядром (`app/core/preprocess.py::read_image`, `app/core/preprocess.py::_read_dicom_series`) не проверено тестами; более того, файловый диалог UI ограничивает выбор шаблоном `*.mhd *.raw *.zraw` (`app/ui/desktop_app.py::DesktopWindow._browse_ct_file`).
- Резервная сегментация лёгких `_segment_lungs` / `fallback_body_threshold_convex_hull` и работа с официальной маской LUNA16 при других сканах, кроме эталонного в `test_desktop.py`, не оценивались клинически.
- Запуск `run_app.bat` как отдельного процесса и визуальная оценка окна оператором не воспроизводились; сквозной тест запускает Qt-приложение внутри того же процесса через `QApplication` и `QEventLoop` (`tests/test_e2e_desktop.py::main`). README содержит утверждение об успешном запуске батника, но в отчёте оно квалифицируется как **документация**, а не собственная проверка.
- Интерактивные диалоги `_ask_save_before_repeat`, `_save_current_results`, `_create_report` (выбор пути сохранения через `QFileDialog`) не покрыты автоматическими тестами; тесты вызывают внутренние методы напрямую.
- Загрузка метаданных из внешнего GDL2-файла (`app/core/fleischner.py::load_guideline_metadata`) в текущей среде возвращает `metadata_error`: файлы по путям `FLEISCHNER_GDL2`, `FLEISCHNER_ARCHETYPE`, `FLEISCHNER_TEST` отсутствуют (`app/core/config.py`). Сам вывод правил от этого не зависит, так как таблица `RULES` и русские локализации захардкожены в `app/core/fleischner.py`.

### C. Отсутствует или требует доработки

- **Отмена запущенного анализа**: кнопки блокируются на время работы потока (`app/ui/desktop_app.py::DesktopWindow._set_running`, `DesktopWindow._start_analysis`), но отмены `QThread` нет; это прямо указано и в `README.md`.
- **Клиническая валидация**: нет оценки чувствительности/специфичности, FROC, калибровки `score`, сравнения с аннотациями врачей внутри `ExpertSystem`; `score` явно объявлен не вероятностью рака (`app/core/deeplung_runner.py::run_inference`, `app/core/report.py::build_report_pdf`).
- **Полное покрытие Fleischner 2017**: реализованы только 11 правил локального LNDB GDL2 `v1` (`app/core/fleischner.py::RULES`, docstring модуля, `APPLICABILITY`). Нет правил для скрининга, известного рака, иммуносупрессии, возраста <35 лет, фиброза, перигиссуральных/плевральных узлов (`app/ui/desktop_app.py::LIMITATIONS`).
- **Автоматическое определение клинических признаков**: тип узла, число узлов, риск, возраст, признаки исключения вводит пользователь вручную (`app/ui/desktop_app.py::DesktopWindow._expert_inputs`; `app/core/fleischner.py::APPLICABILITY` явно указывает, что риск задаётся клинически).
- **Интеграция с PACS/DICOM в UI**: выбор файла ограничен MetaImage (`app/ui/desktop_app.py::DesktopWindow._browse_ct_file`, `DesktopWindow._resolve_selection`), хотя ядро поддерживает больше форматов (`app/core/preprocess.py::SUPPORTED_EXTENSIONS`).
- **Переносимость путей**: абсолютные пути к внешним данным и весам зашиты в `app/core/config.py` (`WORKSPACE_ROOT = PROJECT_ROOT.parent`, `DEEPLUNG_ROOT`, `LUNA_SEGMENTATION_DIR`, `FLEISCHNER_*`), а `run_app.bat` содержит жёстко заданный путь к Python `C:\Users\peace\AppData\Local\Programs\Python\Python311\python.exe`.
- **Удаление персональных данных из артефактов**: отчёт и сохраняемый JSON включают абсолютный путь к файлу КТ и клинические поля (`app/core/report.py::build_report_payload`, `app/ui/desktop_app.py::DesktopWindow._save_current_results`); в каталоге `saved_result/` лежит JSON с реальным путём LUNA16, возрастом пациента и 20 детекциями — он **не включён** в архив во избежание утечки потенциальных персональных/медицинских данных.
- **Расхождения README с кодом**: в README указаны «Выбрать файл .mhd» и «Повторить анализ» (в коде кнопки называются «Выбрать файл КТ» и «Загрузить другой файл» — `app/ui/desktop_app.py::DesktopWindow._build_left_panel`), «30 проверок» (фактически 32), перечень файлов `tests/` не упоминает `test_new_features.py`.

---

## 1. Назначение и реализованные возможности

`ExpertSystem` — исследовательский прототип гибридной экспертной системы для анализа КТ лёгких в отдельном окне Windows, без веб-браузера (`README.md`, `app/main.py::main`, `app/ui/desktop_app.py::DesktopWindow`). Объединяет три контура:

1. **Нейросетевой детектор кандидатов**: реальная модель DPN-26 из внешнего проекта `DeepLung` с реальными конфигом и весами `last.pt`, без подмены или имитации выходов (`app/core/deeplung_runner.py::load_deeplung`, `app/core/deeplung_runner.py::run_inference`).
2. **Экспертный модуль на правилах**: 11 правил Fleischner Society 2017 в интерпретации локальной LNDB GDL2 `v1`, с русскоязычными рекомендациями и объяснениями (`app/core/fleischner.py::RULES`, `app/core/fleischner.py::localize_rule_result`, `app/core/fleischner.py::localized_rules_table`).
3. **Просмотр, верификация и отчётность**: просмотр исходных КТ-срезов в настраиваемом лёгочном окне HU в трёх плоскостях, разметка кандидатов, ручная проверка статуса/размера/комментария и формирование PDF-отчёта на русском со встроенным шрифтом (`app/core/viewer.py`, `app/ui/desktop_app.py::DesktopWindow`, `app/core/report.py::build_report_pdf`).

Ограничение назначения зафиксировано в коде: `app/core/config.py::DISCLAIMER` («Исследовательский прототип. Результат не является медицинским диагнозом и предназначен только для проверки врачом»), баннер `app/ui/desktop_app.py::DesktopWindow._build_ui`, список `app/ui/desktop_app.py::LIMITATIONS`, заголовок и текст PDF `app/core/report.py::build_report_pdf`.

---

## 2. Архитектура: от загрузки КТ до отчёта

Точка входа `app/main.py::main` создаёт `QApplication`, задаёт стиль `Fusion`, имя приложения «Модуль экспертной системы» и показывает `DesktopWindow` (`app/main.py` строки 16–22). Запуск через `run_app.bat` проверяет наличие зависимостей, при необходимости ставит их из `requirements.txt` и выполняет `python -m app.main` (`run_app.bat` строки 15–27).

Сквозная цепочка обработки (вызовы и сигналы):

1. **Выбор и валидация пути.** `DesktopWindow._browse_ct_file` / поле `path_edit` (Enter → `_validate_selected_path`) → `DesktopWindow._resolve_selection` → `app/core/mhd.py::resolve_ct_selection` / `find_mhd_candidates_for_data`. Результат: проверенный `.mhd` и имя парного файла данных, выводимые в `lbl_status` (`app/ui/desktop_app.py::DesktopWindow._validate_selected_path`).
2. **Запуск фоновой работы.** `DesktopWindow._start_analysis` блокирует интерфейс (`_set_running(True)`), собирает параметры (`_inference_params`, `_device`), создаёт `AnalysisWorker` и подключает сигналы `progress`, `finished_ok`, `failed` (`app/ui/desktop_app.py::DesktopWindow._start_analysis`, `app/core/analysis_worker.py::AnalysisWorker`).
3. **Поток анализа.** `AnalysisWorker.run` последовательно: загрузка модели (`load_deeplung`, прогресс 10%) → подготовка КТ (`prepare_case`, 30%, затем 45% с сообщением о резервной сегментации) → инференс (`run_inference`, 60%) → `finished_ok.emit(case, detections, run_info, artifacts.checkpoint_meta)` (100%); все исключения преобразуются в `failed.emit("Тип: сообщение")` (`app/core/analysis_worker.py::AnalysisWorker.run`).
4. **Предобработка.** `app/core/preprocess.py::prepare_case` создаёт временный каталог (`tempfile.TemporaryDirectory`, удерживается в `case._tempdir_obj`), вызывает `preprocess_image_to_deeplung_meta`, сохраняет `.npy`-кэш в формате DeepLung и возвращает `PreparedCase` (`case_id`, `source_path`, `source_format`, `temp_dir`, `preprocessed_dir`, `clean_path`, `meta`).
5. **Инференс.** `app/core/deeplung_runner.py::run_inference` вызывает `deeplung.inference.predict_volume` и обогащает таблицу детекций полями для UI (`candidate_id`, `score`, `model_label`, `review_status`, `physician_diameter_mm`, `physician_comment`, `z_voxel`, `y_voxel`, `x_voxel`) (`app/core/deeplung_runner.py` строки 140–185).
6. **Отображение и ручная проверка.** `DesktopWindow._on_analysis_finished` читает исходный КТ через SimpleITK в `self._volume_zyx`, вызывает `_update_summary`, `_fill_table`, `_reset_plane_and_slice`, `_sync_marker_ui`, `_set_running(False)`; рендер идёт через `_render_view → candidate_slices → render_slice_pixmap` (`app/ui/desktop_app.py`, `app/core/viewer.py::render_slice_pixmap`).
7. **Экспертный вывод.** `DesktopWindow._evaluate_expert` собирает признаки `_expert_inputs`, вызывает `evaluate_fleischner` и `localize_rule_result`, результат показывается в `txt_expert` (`_show_expert_result`) (`app/ui/desktop_app.py`, `app/core/fleischner.py`).
8. **Отчёт.** `DesktopWindow._create_report` собирает `build_report_payload`, вызывает `build_report_pdf` и сохраняет PDF по пути из `QFileDialog`; дата исследования берётся из `mtime` файла КТ, дата отчёта — текущее время (`app/ui/desktop_app.py::DesktopWindow._create_report`, `app/core/report.py`).

---

## 3. Технологии, библиотеки и структура проекта

**Стек** (`requirements.txt`, `run_app.bat`, `app/main.py`, `app/core/report.py`, `app/core/preprocess.py`): Python 3.10+/3.11 на Windows; GUI — PySide6 (Qt); численные расчёты — NumPy, pandas; КТ и медицинские форматы — SimpleITK; обработка сигналов/морфология — SciPy, scikit-image; глубокое обучение — PyTorch; генерация PDF — ReportLab; кириллический TTF — из `C:\Windows\Fonts` (DejaVuSans / Arial / Calibri) или каталога шрифтов `matplotlib`; конфигурация/прочие — PyYAML. Зависимости перечислены в `requirements.txt` (PySide6>=6.6, numpy>=1.24, pandas>=2.0, torch>=2.1, SimpleITK>=2.3, scipy>=1.10, scikit-image>=0.21, matplotlib>=3.8, reportlab>=4.0, PyYAML>=6.0).

**Структура проекта** (по факту файлов в каталоге):

| Путь | Роль | Ключевые символы |
| --- | --- | --- |
| `run_app.bat` | Лаунчер Windows, проверка/установка зависимостей, запуск `python -m app.main` | — |
| `app/main.py` | Точка входа Qt | `main` |
| `app/core/config.py` | Пути к DeepLung/LUNA16/LNDB, окно HU, `DEFAULT_INFERENCE`, `DISCLAIMER` | `DEEPLUNG_CONFIG`, `DEEPLUNG_CHECKPOINT`, `DEFAULT_INFERENCE`, `DEFAULT_LUNG_WINDOW_LEVEL/WIDTH`, `FLEISCHNER_GDL2/ARCHETYPE/TEST` |
| `app/core/mhd.py` | Разбор `.mhd`, поиск `.raw`/`.zraw`, диагностические исключения | `MhdHeader`, `parse_mhd_header`, `resolve_mhd_data_file`, `find_mhd_candidates_for_data`, `resolve_ct_selection`, `MissingMhdForDataError`, `AmbiguousMhdForDataError` |
| `app/core/preprocess.py` | Чтение КТ, окнирование HU, сегментация лёгких, ресемплинг, кроп, запись кэша DeepLung | `PreparedCase`, `read_image`, `_read_dicom_series`, `deeplung_isflip`, `_sitk_to_numpy`, `_find_luna_mask_path`, `_load_luna_mask`, `lum_trans`, `resample`, `process_mask`, `_segment_lungs`, `preprocess_image_to_deeplung_meta`, `prepare_case` |
| `app/core/deeplung_runner.py` | Загрузка реальной модели/весов, инференс, обратные преобразования координат | `DeepLungArtifacts`, `resolve_device`, `load_deeplung`, `run_inference`, `world_to_original_voxel`, `world_to_flipped_voxel`, `world_to_crop_voxel` |
| `app/core/analysis_worker.py` | Асинхронный конвейер в `QThread` | `AnalysisWorker` (`progress`, `finished_ok`, `failed`, `run`) |
| `app/core/viewer.py` | Окнирование HU, 3 плоскости, пересечение среза с кандидатом, Qt-отрисовка | `window_hu_to_u8`, `plane_slice_2d`, `voxel_to_display_xy`, `slice_world_center`, `candidate_intersects_slice`, `candidate_slices`, `Marker`, `render_slice_pixmap`, `default_hu_window_stats` |
| `app/core/fleischner.py` | Таблица правил LNDB v1, проверка применимости, русская локализация | `RuleResult`, `RULES`, `evaluate_fleischner`, `localize_rule_result`, `localized_rules_table`, `load_guideline_metadata` |
| `app/core/report.py` | Сборка payload и генерация PDF с кириллицей | `build_report_payload`, `build_report_pdf`, `_ensure_fonts`, `_table` |
| `app/ui/desktop_app.py` | Окно PySide6, все элементы управления, темы, полноэкранный просмотр | `DesktopWindow`, `FullscreenViewerDialog`, `CandidateSlider`, `ClickableSliceLabel`, `CollapsibleBox`, `ExpertComboBox`, `ExpertSpinBox`, `SizeSpinBox`, `build_stylesheet` |
| `tests/` | 6 скриптов проверок + сгенерированный `smoke_report.pdf` | `test_fleischner.py`, `test_desktop.py`, `test_new_features.py`, `compare_deeplung_adapter.py`, `test_e2e_desktop.py`, `smoke_report.py` |
| `README.md`, `requirements.txt`, `run_app.bat` | Документация и запуск | — |
| `saved_result/` | Один сохранённый пользователем JSON с реальным случаем (в архив не включён) | — |

**Внешние зависимости вне каталога проекта** (`app/core/config.py`): `WORKSPACE_ROOT/DeepLung` (конфиг `configs/luna16_dpn26.json`, веса `experiments/deeplung_dpn26/holdout/last.pt`, кэши `data/preprocessed` и `data/preprocessed_smoke`), `WORKSPACE_ROOT/luna/seg-lungs-LUNA16` (официальные маски лёгких LUNA16), `WORKSPACE_ROOT/Diplom reference/LNDB/...` (GDL2, archetype, test fixture — см. раздел 7). Пути к `DeepLung` добавляются в `sys.path` функцией `app/core/deeplung_runner.py::_ensure_deeplung_importable`.

---

## 4. Загрузка КТ: форматы, разбор, предобработка

### 4.1. Поддерживаемые форматы и граница UI

На уровне ядра `app/core/preprocess.py::SUPPORTED_EXTENSIONS` перечислены `.mhd`, `.raw`, `.zraw`, `.nrrd`, `.nhdr`, `.nii`, `.nii.gz`, `.dcm`; `is_supported_input` для каталога проверяет наличие `*.dcm`, `read_image` направляет DICOM в `_read_dicom_series` (использует `sitk.ImageSeriesReader`, выбирает серию с наибольшим числом файлов), NRRD/NHDR/NIfTI читает через `sitk.ReadImage`, а для `.raw`/`.zraw` сначала находит `.mhd` (`app/core/preprocess.py`).

Однако пользовательский интерфейс **ограничен MetaImage**: `DesktopWindow._browse_ct_file` передаёт фильтр `Файлы КТ (*.mhd *.raw *.zraw);;...`, `DesktopWindow._resolve_selection` для любого иного расширения бросает `ValueError("Поддерживаются только файлы .mhd, .raw и .zraw.")`, а `describe_supported_formats` упоминает только MetaImage (`app/ui/desktop_app.py`, `app/core/preprocess.py::describe_supported_formats`). Поэтому практический формат входа — `.mhd` (+ парный `.raw`/`.zraw`), что совпадает с `README.md`.

### 4.2. Разбор MetaImage и поиск парного файла данных

`app/core/mhd.py::parse_mhd_header` читает текстовый заголовок `.mhd` в словарь `ключ = значение`, проверяя расширение и существование файла. `resolve_mhd_data_file` извлекает `ElementDataFile`, ищет файл по относительному или абсолютному пути (`_candidate_data_paths` проверяет и `mhd.parent / data_ref`, и `mhd.parent / data_ref.name`), разбирает `TransformMatrix` (3×3), вычисляет `isflip` как «округлённая матрица не равна единичной», флаг `CompressedData`, `Offset`, `ElementSpacing`, `DimSize`, `ElementType` и возвращает `MhdHeader` (`app/core/mhd.py`).

Выбор `.raw`/`.zraw` без `.mhd` невозможен: `.raw` не содержит размеров, типа пикселей и геометрии. `find_mhd_candidates_for_data` перебирает `.mhd`/`.MHD` в папке файла данных и отбирает те, чей `ElementDataFile` указывает на этот файл (`_matches_data_file`). `resolve_ct_selection` при 0 кандидатах бросает `MissingMhdForDataError`, при нескольких — `AmbiguousMhdForDataError`, при явно переданном `selected_mhd` проверяет соответствие и возвращает заголовок (`app/core/mhd.py`). В UI при неоднозначности показывается `QInputDialog.getItem` для ручного выбора (`app/ui/desktop_app.py::DesktopWindow._resolve_selection`).

### 4.3. Предобработка под DeepLung

`app/core/preprocess.py::preprocess_image_to_deeplung_meta` повторяет логику `DeepLung/deeplung/data/preprocess.py::preprocess_series`:

1. `read_image` читает КТ; `_sitk_to_numpy` возвращает массив в порядке `z,y,x`, `origin`/`spacing` в порядке ZYX (разворот `GetOrigin()/GetSpacing()`), `direction` в ZYX (`[::-1, ::-1]`), а также `isflip` через `deeplung_isflip` (для `.mhd` — по текстовому `TransformMatrix` из заголовка, для прочих — по ITK direction) (`app/core/preprocess.py`).
2. Выбор маски лёгких: сначала `_find_luna_mask_path` ищет официальную маску `luna/seg-lungs-LUNA16/<uid>.mhd` (только для `.mhd` входа); `_load_luna_mask` проверяет форму, spacing, origin, `isflip` и наличие меток 3/4. Если маска не подошла, `_segment_lungs` пробует `deeplung.data.luna16_segment_lung.segment_lung`, а при сбое переходит к резервной маске `fallback_body_threshold_convex_hull` (порог `> -500 HU` + выпуклая оболочка по срезам) и помечает `segmentation["fallback"] = True` (`app/core/preprocess.py`).
3. При `isflip` массив КТ и маска отражаются по осям Y и X (`image[:, ::-1, ::-1]`); поддерживаются метки 3/4, 1/2 или любая ненулевая маска; пустая маска вызывает `ValueError` (`app/core/preprocess.py` строки 326–346).
4. `process_mask` строит выпуклые оболочки по слоям и дилатирует маску 10 итераций; `lum_trans` переводит HU-окно `[-1200, 600]` в `uint8 [0, 255]`; вне дилатированной маски ставится `pad_value = 170`; кости в зоне `extramask` при значении `> bone_threshold = 210` тоже заменяются на 170 (`app/core/preprocess.py` строки 232–244, 363–372; `DeepLung/configs/luna16_dpn26.json`).
5. `resample` ресемплирует объём до изотропного `target_spacing = (1.0, 1.0, 1.0)` мм (порядок интерполяции 1), затем вырезается bounding box лёгких `extendbox` с запасом `crop_margin = 5` вокселей (`app/core/preprocess.py::preprocess_image_to_deeplung_meta`).
6. Временный каталог сохраняет 8 `.npy`-файлов кэша (`_clean`, `_label`, `_origin`, `_spacing`, `_extendbox`, `_isflip`, `_shape`, `_direction`) в формате, совместимом с `DeepLung/deeplung/inference.py::load_volume_metadata`; `meta` дополнительно содержит `clean` в памяти, `segmentation`, `preprocess_seconds`, `clean_shape`, `saved_files` (`app/core/preprocess.py` строки 385–422). `prepare_case` оборачивает это в `PreparedCase` (`app/core/preprocess.py::prepare_case`).

---

## 5. Детектор DPN-26: конфигурация, веса, инференс, параметры, формат результата

### 5.1. Конфигурация и веса

Пути заданы в `app/core/config.py`: `DEEPLUNG_CONFIG = .../DeepLung/configs/luna16_dpn26.json`, `DEEPLUNG_CHECKPOINT = .../DeepLung/experiments/deeplung_dpn26/holdout/last.pt`. `load_deeplung` добавляет `DEEPLUNG_ROOT` в `sys.path`, читает JSON, вызывает `deeplung.models.get_model(model_name)` (для `"dpn26"` → `DeepLung/deeplung/models/dpn3d26.py::get_model` → `DPN92_3D`), переносит из конфига `data.crop_size = [96, 96, 96]` и `data.pad_value = 170` в `model_config`, загружает веса через `deeplung.utils.checkpoint.load_checkpoint` (`strip_module_prefix`, `net.load_state_dict`), переводит модель в `net.eval()` и возвращает `DeepLungArtifacts` с `checkpoint_meta` (`model_name`, `checkpoint`, `config`, `device`, при наличии `epoch`, `best_metric`, `best_epoch`, `model`) (`app/core/deeplung_runner.py::load_deeplung`, `DeepLung/deeplung/utils/checkpoint.py::load_checkpoint`).

Фактически проверенный файл `last.pt` (11 037 367 байт) — словарь с ключами `epoch = 150`, `model = 'dpn26'`, `model_config`, `state_dict` (278 тензоров), `optimizer`, `scaler`, `best_val_loss ≈ 0.07074`, `seed = 42`, `config`, `split` (holdout LUNA16). Архитектура `DPN` (`DeepLung/deeplung/models/dpn3d26.py::DPN`): 3D Dual Path Network с якорями `anchors = [5, 10, 20]` мм, `stride = 4`, `max_stride = 16`, выходной свёрточный слой `5 * len(anchors) = 15` каналов (score + 4 смещения на якорь) и постобработкой `GetPBB` (`DeepLung/deeplung/models/layers.py::GetPBB`).

### 5.2. Параметры инференса и приоритеты

`DEFAULT_INFERENCE` (`app/core/config.py`): `side_len=144`, `margin=32`, `det_thresh=-1.5`, `nms_threshold=0.1`, `min_diameter=3.0`, `max_candidates=20`, `batch_size=1`, `amp=True`. В `run_inference` действует порядок приоритетов: `DEFAULT_INFERENCE` → секция `inference` из `luna16_dpn26.json` (где `max_candidates: null`) → явные аргументы вызывающего кода (`app/core/deeplung_runner.py::run_inference` строки 123–138). UI передаёт все 8 значений из «Дополнительные настройки» (`app/ui/desktop_app.py::DesktopWindow._inference_params`, `DesktopWindow._build_right_panel`); `AnalysisWorker.run` дополнительно мержит `DEFAULT_INFERENCE` перед вызовом. Устройство выбирается `resolve_device`: `"auto"` → CUDA при доступности, иначе CPU; запрос CUDA без доступности вызывает `RuntimeError` (`app/core/deeplung_runner.py::resolve_device`).

### 5.3. Вычисление и формат результата

`run_inference` вызывает `DeepLung/deeplung/inference.py::predict_volume`, который: дополняет объём до кратного `stride` значением `pad_value`, разбивает на перекрывающиеся кубы `side_len=144` с `margin=32` (`SplitComb`, `prepare_chunks`), нормализует `(x - 128)/128`, прогоняет сеть батчами (AMP только на CUDA), объединяет выходы (`SplitComb.combine`), декодирует proposals через `GetPBB(output, det_thresh)`, отбрасывает боксы вне реального кропа и с диаметром `<= min_diameter`, применяет 3D NMS (`nms_threshold`), ограничивает число кандидатов `max_candidates` по убыванию score и через `detections_to_dataframe` пересчитывает crop-воксели в мировые мм с учётом `extendbox`, `spacing`, `isflip`, `origin`, `direction`; `probability = 1 / (1 + exp(-score))` (`DeepLung/deeplung/inference.py::predict_volume`, `detections_to_dataframe`).

Базовый формат `DataFrame`: `seriesuid`, `coordX`, `coordY`, `coordZ` (мм), `probability`, `diameter_mm`. Адаптер `app/core/deeplung_runner.py::run_inference` добавляет:

| Колонка | Смысл | Источник |
| --- | --- | --- |
| `candidate_id` | `c1`, `c2`, … по порядку | `run_inference` |
| `score` | копия `probability` (sigmoid сырого скора после декодирования); **не вероятность рака** | `run_inference`, `run_info["notes"]` |
| `model_label` | `"DPN-26 (DeepLung), score модели (не вероятность рака)"` | `run_inference` |
| `review_status` | `"pending"` при создании; позже `pending/accepted/rejected` | `run_inference`, `app/ui/desktop_app.py::DesktopWindow._update_status_for_row` |
| `physician_diameter_mm` | изначально копия `diameter_mm`, редактируется врачом | `run_inference`, `DesktopWindow._on_cell_changed` |
| `physician_comment` | пустая строка, редактируется врачом | `run_inference`, `DesktopWindow._on_cell_changed` |
| `z_voxel`, `y_voxel`, `x_voxel` | координаты центра в кропе предобработки | `world_to_crop_voxel` |

`run_info` содержит `inference_params`, `timing` (`seriesuid`, `num_chunks`, `chunk_shape`, `num_candidates`, `inference_seconds`), `checkpoint`, `num_candidates`, `notes` с явным предупреждением о природе `score` (`app/core/deeplung_runner.py::run_inference`, `DeepLung/deeplung/inference.py::predict_volume`).

---

## 6. Просмотр срезов: окнирование HU, координатные преобразования, отображение кандидатов

### 6.1. Окнирование HU и исправление «чёрного среза»

Исходный объём КТ хранится в HU (`int16`, отрицательные значения), и прямая запись в 8-битный буфер обрезала бы их в ноль. `app/core/viewer.py::window_hu_to_u8` применяет формулу `clip((HU - (level - width/2)) / width, 0, 1) * 255`. По умолчанию `level = -600`, `width = 1800` (`app/core/config.py::DEFAULT_LUNG_WINDOW_LEVEL/WIDTH`), что соответствует окну DeepLung `[-1200, 600]`. Пользователь может менять ширину (200–4000) и уровень (−1500…500) в основном окне и полноэкранном диалоге, а также нажимать «Сбросить окно» (`app/ui/desktop_app.py::DesktopWindow._build_left_panel`, `_reset_window`, `FullscreenViewerDialog`). `default_hu_window_stats` считает медиану HU, среднее/СКО отображения и долю чёрных пикселей; `_render_view` добавляет предупреждение при почти чёрном срезе (`display_mean < 3` и `display_std < 3`) (`app/core/viewer.py`, `app/ui/desktop_app.py::DesktopWindow._render_view`).

### 6.2. Плоскости и координатные преобразования

`PLANE_AXIS` задаёт соответствие `axial→0 (Z)`, `coronal→1 (Y)`, `sagittal→2 (X)`; `plane_slice_2d` возвращает срез в исходных HU (для корональной/сагиттальной плоскости с разворотом по вертикали, чтобы сверху были верхние отделы) (`app/core/viewer.py::plane_slice_2d`).

Координаты проходят цепочку, обратную `DeepLung/deeplung/inference.py::detections_to_dataframe`:

- `world_to_original_voxel(world_zyx, meta)` (`app/core/deeplung_runner.py`): `(world - origin) @ inv(direction.T) / spacing` — индексы неизменённого исходного КТ-массива `z,y,x`;
- `world_to_flipped_voxel` учитывает `isflip` (`original_shape[1] - y`, `original_shape[2] - x`);
- `world_to_crop_voxel` вычитает `extendbox[:, 0]` и делит на `spacing`, давая `z/y/x_voxel` в кропе;
- `voxel_to_display_xy` переводит воксель в `(col, row)` 2D-среза с учётом разворота (`app/core/viewer.py::voxel_to_display_xy`).

`slice_world_center` вычисляет физический центр среза по `origin + direction @ (voxel * spacing)`, а `candidate_intersects_slice` проверяет, пересекает ли сфера кандидата (радиус = `physician_diameter_mm` или `diameter_mm`, минимум 3 мм) плоскость с учётом нормали `direction[:, axis]` и половины толщины среза (`app/core/viewer.py`). `candidate_slices` ищет только вокруг центра кандидата и возвращает множество индексов срезов, где есть метки (`app/core/viewer.py::candidate_slices`). При смене плоскости `DesktopWindow._on_plane_changed` проецирует физический центр прежнего среза на новую ось, с учётом `isflip`, чтобы сохранить анатомическую позицию (`app/ui/desktop_app.py`).

### 6.3. Отображение кандидатов и навигация

`render_slice_pixmap` (`app/core/viewer.py`) превращает срез в `QPixmap` с сохранением пропорций, центрирует его на тёмном холсте и для каждого кандидата, пересекающего срез, рисует окружность и крестик с подписью `candidate_id`. Цвет по статусу `STATUS_COLORS`: `pending` — жёлтый `#ffd54f`, `accepted` — зелёный `#66bb6a`, `rejected` — красный `#ef5350` (`app/core/viewer.py`). Радиус окружности рассчитывается из диаметра, `spacing` и масштаба отображения, с ограничением 7–80 px.

`CandidateSlider` (`app/ui/desktop_app.py`) рисует постоянные оранжевые метки на шкале для всех срезов с кандидатами (`candidate_slices`) независимо от текущего среза. `ClickableSliceLabel` (`app/ui/desktop_app.py`) обрабатывает клик по метке (`mousePressEvent` → сигнал `marker_clicked`) и колесо мыши (`wheelEvent` → `wheel_delta` → `DesktopWindow._step_slice`). `DesktopWindow._jump_to_candidate` находит ближайший пересекающий срез, выставляет ползунок и подсвечивает строку таблицы. `FullscreenViewerDialog` (`app/ui/desktop_app.py`) синхронизирует плоскость, HU-окно, метки, ползунок и список кандидатов с главным окном; закрытие по `Esc` или кнопке «Обычный размер» (`QShortcut`, `closeEvent`).

---

## 7. База медицинских знаний / правила: источник, версия, применимость, входы, поддерживаемые правила

**Источник и версия.** Заявленный источник — локальный файл LNDB GDL2 `Fleischner_Society_Guidelines_for_Incidental_Pulmonary_Nodules.v1.gdl2.json`, архетип `openEHR-EHR-OBSERVATION.fleischner_society_guidelines_for_incidental_pulmonary_nodules.v0.adl`, тестовая фикстура `...v1.test.yml` (`app/core/fleischner.py` docstring, `SOURCE_FILES`, `GUIDELINE_ID`, `GUIDELINE_VERSION = "v1 (local LNDB GDL2 file)"`, `app/core/config.py::FLEISCHNER_GDL2/ARCHETYPE/TEST`). Первоисточник: MacMahon H, Naidich DP, Goo JM, et al. *Radiology*. 2017;284(1):228–243 (`app/core/fleischner.py::GUIDELINE_REFERENCE`).

**Важно (факт текущей среды):** каталог `Diplom reference/LNDB/...` по указанным в `config.py` путям отсутствует. Само правило **не читает GDL2 в момент вычисления**: таблица `RULES`, категории размеров, проверки применимости и русские формулировки захардкожены в `app/core/fleischner.py`. Функция `load_guideline_metadata()` пытается прочитать GDL2 для метаданных (`gdl_id`, `gdl_version`, `purpose`, `use`, `misuse`, `references`), но при отсутствии файла записывает `meta["metadata_error"] = repr(exc)` и всё равно возвращает встроенные 11 правил. PDF-отчёт берёт источник из `RuleResult.source` → `_base_source()`, то есть из констант Python (`app/core/report.py::build_report_pdf`, `app/core/fleischner.py::_base_source`).

**Применимость** (`app/core/fleischner.py::APPLICABILITY`): случайно выявленные узелки на КТ у пациентов ≥35 лет, солидные/субсолидные, одиночные/множественные в пределах закодированных в LNDB v1 комбинаций. Не применяется: скрининг рака лёгкого, известная первичная опухоль, иммуносупрессия, возраст <35 лет, неполные данные. Уровень риска (`low`/`high`) задаёт врач, система его не вычисляет; выбор самого подозрительного узла при множественных узлах — задача врача.

**Входы** `evaluate_fleischner(inputs)` (`app/core/fleischner.py`):

| Ключ | Допустимые значения | Когда обязателен |
| --- | --- | --- |
| `nodule_type` | `solid` / `subsolid` | всегда |
| `nodule_count` | `single` / `multiple` | всегда |
| `size_mm` | число ≥0, мм | всегда |
| `risk_level` | `low` / `high` | для `solid` |
| `subsolid_features` | `ground_glass` / `part_solid` | для одиночного `subsolid` |
| `age_years` | число или `None` | опционально; <35 → `out_of_scope`, `None` → предупреждение |
| `lung_cancer_screening`, `known_primary_cancer`, `immunocompromised` | `bool` | опционально; `True` → `out_of_scope` |

UI-поля и их внутренние коды заданы в `app/ui/desktop_app.py::DesktopWindow._build_right_panel` (`expert_type`, `expert_count`, `expert_size` — `SizeSpinBox` 0–200 мм с «Не указан» при 0, `expert_risk`, `expert_subsolid`, `expert_age` — `ExpertSpinBox` 0–120 лет, три чекбокса исключений); сборка словаря — `DesktopWindow._expert_inputs`.

**Поддерживаемые правила (11, `app/core/fleischner.py::RULES`, русские тексты — `RU_RECOMMENDATION`, `RU_RULE_NAME`):**

| ID | Условие (сокращённо) | Рекомендация (русская, по `RU_RECOMMENDATION`) |
| --- | --- | --- |
| `gt0002` | solid, low, <6 мм, single/multiple | Рутинное наблюдение не требуется. |
| `gt0013` | solid, high, <6 мм, single/multiple | Опционально КТ через 12 месяцев. |
| `gt0014` | solid, single, 6–8 мм, low/high | КТ через 6–12 месяцев, затем рассмотреть КТ через 18–24 месяца. |
| `gt0017` | solid, single, >8 мм, low/high | Рассмотреть КТ через 3 месяца, ПЭТ/КТ или забор ткани. |
| `gt0025` | solid, multiple, low, 6–8 или >8 мм | КТ через 3–6 месяцев, затем рассмотреть КТ через 18–24 месяца. |
| `gt0026` | solid, multiple, high, 6–8 или >8 мм | КТ через 3–6 месяцев, затем КТ через 18–24 месяца. |
| `gt0029` | subsolid, single, ground_glass/part_solid, <6 мм | Рутинное наблюдение не требуется. |
| `gt0031` | subsolid, single, ground_glass, ≥6 мм | КТ через 6–12 месяцев для подтверждения персистенции, затем КТ каждые 2 года до 5 лет. |
| `gt0032` | subsolid, single, part_solid, ≥6 мм | КТ через 3–6 месяцев для подтверждения персистенции. Если без изменений и солидный компонент <6 мм — ежегодная КТ в течение 5 лет. |
| `gt0033` | subsolid, multiple, <6 мм | КТ через 3–6 месяцев; при стабильности рассмотреть КТ через 2 и 4 года. |
| `gt0034` | subsolid, multiple, ≥6 мм | КТ через 3–6 месяцев; дальнейшая тактика по наиболее подозрительному(ым) узлу(ам). |

Категории размеров: `solid_size_category`: `<6`, `6–8` (включая границы 6.0 и 8.0), `>8`; `subsolid_size_category`: `<6`, `≥6` (`app/core/fleischner.py::solid_size_category`, `subsolid_size_category`).

---

## 8. Механизм вывода (инференса правил): неполные данные, объяснение

`evaluate_fleischner` (`app/core/fleischner.py`) работает детерминированно, без нечёткой логики, байесовских оценок или ML-классификатора:

1. Нормализует `size_mm` (`normalize_size_mm`), вычисляет `solid_size_category` и `subsolid_size_category` и сохраняет их в `applied_inputs` (`norm`).
2. Проверяет исключения (`lung_cancer_screening`, `known_primary_cancer`, `immunocompromised` → `status="out_of_scope"`), затем `age_years < 35` → `out_of_scope`; при неуказанном возрасте добавляет предупреждение о применимости ≥35 лет (`app/core/fleischner.py` строки 282–342).
3. Проверяет обязательные поля через `_required_fields` / `_missing`: базовые `nodule_type`, `nodule_count`, `size_mm`; для solid — `risk_level`; для subsolid — `subsolid_size_category`, а при `single` — `subsolid_features`. При наличии пропусков возвращает `status="insufficient_data"`, `recommendation=None` и список `missing_fields` (`app/core/fleischner.py` строки 234–259, 344–360).
4. Строит `match_input` и перебирает `RULES` в порядке списка, возвращая первое совпадение `_matches` со `status="recommendation"`, `rule_id`, `rule_name`, `recommendation`, `explanation`, `applied_inputs`, `warnings`, `source` (`app/core/fleischner.py` строки 362–385).
5. Если ни одно правило не совпало → `status="not_applicable"`, `recommendation=None`, объяснение с требованием ручной оценки врачом (`app/core/fleischner.py` строки 387–402).

Результат — датакласс `RuleResult` (`status`, `recommendation`, `recommendation_group`, `rule_id`, `rule_name`, `explanation`, `applied_inputs`, `missing_fields`, `warnings`, `source`; методы `to_dict`, `to_russian_dict`). `localize_rule_result` переводит в русский язык статус (`RU_STATUS`), рекомендацию (`RU_RECOMMENDATION`), название правила (`RU_RULE_NAME`), названия недостающих полей (`RU_FIELD_LABEL`) и значения признаков (`format_input_value`, `RU_FIELD_VALUE`), сохраняя `raw_status` и технические `rule_id` (`app/core/fleischner.py::localize_rule_result`). В UI `DesktopWindow._show_expert_result` выводит статус, рекомендацию (только при `raw_status == "recommendation"`), сработавшее правило, объяснение, недостающие данные, предупреждения и источник правил; при неполных данных явно печатает «Окончательная рекомендация не сформирована» (`app/ui/desktop_app.py`).

**Объяснимость:** система возвращает не только текст рекомендации, но и идентификатор правила, русское объяснение (`explanation`), список применённых входов, пропущенных полей, предупреждений и ссылку на источник/версию (`app/core/fleischner.py::RuleResult`, `app/core/report.py::build_report_pdf`).

---

## 9. Пользовательский интерфейс и действия пользователя

Реализован в `app/ui/desktop_app.py` (`DesktopWindow` — `QMainWindow`, `FullscreenViewerDialog` — `QDialog`). Заголовок окна: «Модуль экспертной системы»; минимальный размер 1024×700, стартовый 1360×820, подгонка под доступную геометрию экрана (`_fit_to_available_screen`, `showEvent`). Вверху — предупреждающий баннер (закрывается на время сеанса) и кнопка настроек «⚙»; тема `light`/`dark` сохраняется в `QSettings("ExpertSystem", "LungNoduleDesktop")` (`_open_settings`, `_apply_theme`, `LIGHT_THEME`, `DARK_THEME`, `build_stylesheet`).

**Левая панель** (`DesktopWindow._build_left_panel`):

- «Выбор и запуск анализа КТ»: поле пути (Enter проверяет файл), «Выбрать файл КТ», «Запустить анализ», «Загрузить другой файл» (повторный анализ с предложением сохранить текущие результаты в JSON — `_start_analysis(repeat=True)`, `_ask_save_before_repeat`, `_save_current_results`), `QProgressBar` и статусная строка.
- «Просмотр срезов»: выбор плоскости (`Аксиальная/Корональная/Сагиттальная`), `CandidateSlider` с жёлтыми метками срезов кандидатов, «Окно (HU)», «Уровень (HU)», «Сбросить окно», «Скрыть/Показать метки», «Во весь экран», область отображения `ClickableSliceLabel` (клик по метке → переход к кандидату, колесо → смена среза), легенда цветов.

**Правая панель** (`DesktopWindow._build_right_panel`, прокручиваемая `QScrollArea`):

- «Результат нейросети»: сводка «Обнаружено кандидатов: N…», статусы, время инференса, тип сегментации, предупреждение «НЕ вероятность рака и НЕ диагноз» (`_update_summary`).
- «Список кандидатов»: `QTableWidget` (8 колонок: ID, Статус, Оценка модели, Размер модели мм, Размер (врач) мм, X/Y/Z мм, Комментарий, «Переход»). Редактируются статус (`ExpertComboBox`: «На проверке/Подтверждено/Отклонено» → `pending/accepted/rejected`), размер врача и комментарий; обработчики `_update_status_for_row`, `_on_cell_changed`, `_on_cell_clicked`, `_jump_to_candidate`, `_highlight_row`. Правки хранятся в `self._detections` и переживают смену срезов/плоскостей.
- «Дополнительные настройки» (`CollapsibleBox`, свёрнут по умолчанию): устройство (`auto`/`cpu`/`cuda`) и 8 элементов настроек инференса (7 числовых: `side_len`, `margin`, `det_thresh`, `nms_threshold`, `min_diameter`, `max_candidates`, `batch_size`, плюс чекбокс `amp`).
- «Модуль экспертной системы»: клинические поля и чекбоксы исключений, кнопка «Рассчитать экспертный вывод»; «Результат экспертного модуля» — `QPlainTextEdit` (`txt_expert`).
- «Отчёт»: кнопка «Сформировать PDF-отчёт» (`btn_report`), доступна после завершения анализа (`_set_running`).

**Типичный сценарий пользователя** (по коду): выбрать `.mhd`/`.raw`/`.zraw` → «Запустить анализ» → дождаться завершения → просмотреть срезы в 3 плоскостях, при необходимости изменить окно HU → выставить статусы/размеры/комментарии кандидатов → заполнить клинические признаки и рассчитать экспертный вывод → сформировать PDF; при смене исследования «Загрузить другой файл» предложит сохранить результаты в JSON.

---

## 10. Содержимое отчёта

PDF формируется `app/core/report.py::build_report_payload` и `build_report_pdf` на формате A4, полностью на русском языке со встроенным кириллическим TTF-шрифтом (`_ensure_fonts` ищет `DejaVuSans*.ttf`, `arial*.ttf`, `calibri*.ttf` в `C:\Windows\Fonts` и каталоге шрифтов `matplotlib`; при отсутствии бросает `RuntimeError`). Содержимое (секции в `build_report_pdf`):

- **Заголовок и дисклеймер**: «Модуль экспертной системы — отчёт по анализу КТ лёгких», «Исследовательский прототип, не медицинское изделие», `DISCLAIMER`.
- **Раздел 1 «Исходные данные и модель»**: дата исследования (из `mtime` файла КТ в `_create_report`, иначе «Не указана»), дата/время формирования, файл КТ, формат входа, идентификатор серии, модель (`DeepLung DPN-26 (3D DPN)`), путь к весам `last.pt`, путь к конфигу, устройство вычислений.
- **Раздел 2 «Подтверждённые находки» и «Все кандидаты нейросетевого модуля»**: пояснение, что `score` — выход детектора после постобработки, **не вероятность рака и не диагноз**; таблица подтверждённых (`review_status == "accepted"`) и полная таблица кандидатов с колонками ID, Статус, Оценка модели (4 знака), Размер модели мм, Размер (врач) мм, Координаты X/Y/Z мм, Комментарий.
- **Раздел 3 «Модуль экспертной системы (Fleischner, локальная версия LNDB v1)»**: статус, рекомендация, ID и название правила, объяснение, недостающие данные, предупреждения; отдельная таблица «Введённые пользователем данные» с русскими подписями/значениями (`RU_FIELD_LABEL`, `format_input_value`); таблица «Источник и версия правил» (`guideline_id`, `guideline_version`, `reference`, пути к `gdl2`/`archetype`/`test_fixture` из `SOURCE_FILES`).
- **Раздел 4 «Исследовательский статус и ограничения»**: текст о необходимости проверки врачом, маркированный список `LIMITATIONS` (`app/ui/desktop_app.py`), строка «Проверка врачом: ____ Дата: ____», время формирования.

Имя файла по умолчанию: `отчёт_<case_id>.pdf` (`DesktopWindow._create_report`). Имеющийся в проекте `tests/smoke_report.pdf` (92823 байта) — результат `tests/smoke_report.py` на синтетических данных, не клинический отчёт.

---

## 11. Проведённые проверки и фактические результаты

Все команды запускались из каталога проекта с `PYTHONIOENCODING=utf-8`. Ниже различаются **собственные запуски** и **утверждения README**.

### 11.1. Фактически запущено в ходе подготовки отчёта

| Команда | Результат (raw-вывод / итог) | Что покрывает |
| --- | --- | --- |
| `python tests/test_fleischner.py` | `cases: 24`, `failures: 0` | 18 фикстурных кейсов из 11 правил + 6 граничных (`5.99/6.0/8.0/8.01` и т.д.), `insufficient_data`, `age_years=20` → `out_of_scope`, `lung_cancer_screening=True` → `out_of_scope`, `multiple subsolid >=6` → `gt0034` (`tests/test_fleischner.py::main`) |
| `python tests/test_desktop.py` | `проверок: 32, ошибок: 0`. В том числе: `hu_median: -677.0, display_mean: 144.8, display_std: 65.3, black_fraction: 0.0`; `shape=(1, 331, 236, 323), seg=LUNA16 official segmentation (seg-lungs-LUNA16)`; ошибки координат `<1.14e-13`; `PDF: bytes=92929`; правки UI `status=accepted, d=9.5, c= Checks OK` | `tests/test_desktop.py::test_mhd_resolution`, `test_coordinate_transforms`, `test_slice_intersection_and_window`, `test_preprocess_parity_with_deeplung`, `test_rules_and_pdf`, `test_ui_states` |
| `python tests/test_new_features.py` | `Checks: 23, Failures: 0` | `test_raw_zraw_resolution`, `test_theme_and_banner`, `test_fullscreen_and_markers` (`tests/test_new_features.py`) |
| `python tests/smoke_report.py` | `pdf_bytes 92823`, `cyrillic_font_embedded True`, `status Рекомендация сформирована`, `rule gt0014`; перезаписан `tests/smoke_report.pdf` | `tests/smoke_report.py::main`, `app/core/report.py::build_report_pdf` |
| `python tests/compare_deeplung_adapter.py` | `seriesuid: 1.3.6.1.4.1.14519.5.2.1.6279.6001.100225287222365663678666836860`, `direct_count: 46`, `adapter_count: 46`, `exact_match_after_round6: True`, `direct_timing_s: 146.955`, `adapter_timing_s: 146.594` | Прямой `predict_volume` на кэше `preprocessed_smoke` против адаптера `run_inference`: полное совпадение всех 46 детекций с округлением до 6 знаков (`tests/compare_deeplung_adapter.py::main`) |
| `python tests/test_e2e_desktop.py` | 10 проверок `OK`, `ошибок: 0`: `кандидатов=20, этапов=5`; `adapter=20, direct=20`; `срезов=61`; `mean=144.8, std=65.3`; `воксель zyx=[77.5, 211.8, 46.6], форма=(194, 512, 512)`; `PDF bytes=95427` | Реальный `.mhd` + LUNA16-маска → `AnalysisWorker` → `DesktopWindow` → сверка с эталонным кэшем DeepLung → экспертный вывод → PDF (`tests/test_e2e_desktop.py::main`) |

### 11.2. Заявлено в `README.md` и сопоставлено с собственными запусками

- `compare_deeplung_adapter.py`: в README `direct_count: 46`, `adapter_count: 46`, `exact_match_after_round6: True` — **подтверждено собственным запуском** (см. 11.1).
- `test_e2e_desktop.py`: в README «20 кандидатов и полное совпадение с прямым `predict_volume`…; метки на нескольких срезах и отсутствие на далёких; PDF со встроенной кириллицей сформирован» — **подтверждено собственным запуском** (10/10 проверок, см. 11.1).
- «Запуск `run_app.bat`: окно с заголовком «Модуль экспертной системы» открывается и отвечает» — **только документация**, отдельным процессом не воспроизводилось.
- Время инференса на CPU «около 1,5–2 минут на скан» (`README.md`) — в текущей среде измерено `146.6–147.0 с` (~2,45 мин) на одном и том же скан-кэше (`tests/compare_deeplung_adapter.py::main`), то есть оценка в README занижена.

### 11.3. Что не проверено

- CUDA/AMP-ветка инференса и работа на видеокарте; реальные клинические DICOM через UI; NRRD/NHDR/NIfTI через UI; произвольные неортогональные наклонные ориентации на реальных сканах (проверены синтетические метаданные в `test_desktop.py::test_coordinate_transforms`); клиническая оценка корректности разметки и лёгочного окна врачом; интерактивные `QFileDialog`-сценарии сохранения JSON/PDF; загрузка внешнего GDL2 в `load_guideline_metadata` (файлы отсутствуют). Перечень совпадает с разделом «Что осталось непроверенным» в `README.md` с уточнением по GDL2 и диалогам.

---

## 12. Ограничения и направления развития

**Ограничения, вытекающие из кода:**

1. **Не медицинское изделие**: disclaimer, баннер, предупреждения в сводке и PDF (`app/core/config.py::DISCLAIMER`, `app/ui/desktop_app.py::LIMITATIONS`, `app/core/report.py::build_report_pdf`). `score` не является вероятностью рака (`app/core/deeplung_runner.py::run_inference`).
2. **Домен модели — LUNA16**: обобщаемость на другие протоколы КТ и дозы не оценена; при наличии официальной маски LUNA16 предобработка повторяет DeepLung, иначе включается резервная сегментация с пониженной точностью и явным предупреждением (`app/core/preprocess.py::_segment_lungs`, `AnalysisWorker.run`, `DesktopWindow._on_analysis_finished`).
3. **Ограниченное покрытие правил**: 11 правил LNDB v1, без скрининга, известного первичного рака, иммуносупрессии, возраста <35 лет и др.; риск вводится вручную (`app/core/fleischner.py::APPLICABILITY`, `app/ui/desktop_app.py::LIMITATIONS`).
4. **Ограниченный UI по форматам**: фактически ядро поддерживает DICOM/NIfTI/NRRD, но выбор файла в окне — только MetaImage (`app/ui/desktop_app.py::DesktopWindow._browse_ct_file`, `_resolve_selection`).
5. **Нет отмены анализа**: защита от параллельного запуска реализована блокировкой кнопок (`DesktopWindow._start_analysis`, `_set_running`), но прерывания `QThread` нет.
6. **Жёстко заданные внешние пути и ошибки метаданных правил**: `app/core/config.py` и `run_app.bat` привязаны к конкретному каталогу пользователя; файлы GDL2/архетипа/фикстуры по заданным путям отсутствуют, `load_guideline_metadata` возвращает `metadata_error` (`app/core/fleischner.py`).
7. **Потенциальная утечка путей/клинических данных**: путь к КТ и введённые клинические поля попадают в PDF и JSON (`app/core/report.py::build_report_payload`, `DesktopWindow._save_current_results`); каталог `saved_result/` исключён из архива.

**Направления развития (логически вытекают из пропусков, не заявлены как реализованные):**

- добавить отмену анализа и прогресс по этапам предобработки/инференса с возможностью отмены `QThread`;
- пробросить в UI поддержку DICOM-каталогов, NRRD/NIfTI с выбором серии и предпросмотром;
- сделать пути к DeepLung/LNDB/GDL2 настраиваемыми (вместо абсолютных путей в `config.py`) и включать GDL2-источник в состав проверок при его наличии;
- расширить экспертный модуль за пределы 11 правил LNDB v1 и добавить проверку согласованности выбранного узла с кандидатами детектора;
- провести клиническую валидацию (FROC, калибровка score, оценка на независимых данных и не-LUNA протоколах) перед любым медицинским применением;
- обезличивать и нормализовать абсолютные пути в сохраняемых JSON и PDF.

---

## Приложение: состав архива `expert_system_review.zip`

Архив сохраняет структуру папок и включает: `expert_system_report.md`, `README.md`, `requirements.txt`, `run_app.bat`, исходный код `app/` (включая `app/main.py`, `app/core/*`, `app/ui/desktop_app.py`), все скрипты проверок `tests/*.py`, существующий результат проверки `tests/smoke_report.pdf`, а также необходимый внешний конфиг детектора `DeepLung/configs/luna16_dpn26.json` (без весов и данных). Исключены: `.git`, `.idea`, `__pycache__`, `*.pyc`, КТ-исследования и бинарные данные (`.mhd`/`.raw`/`.zraw`/`.npy`), веса моделей (`.pt`/`.pth`), виртуальное окружение, временные файлы и каталог `saved_result/` с сохранённым реальным случаем (абсолютный путь к КТ, возраст пациента и 20 детекций — потенциальные персональные/медицинские данные).
