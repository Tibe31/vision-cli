# AGENTS.md — Piano di refactoring vision-cli

> Documento di continuità per l'agente. Descrive **obiettivo, piano concordato,
> cosa è già fatto, cosa resta** e le decisioni prese con l'utente. Se perdo la
> memoria, riparto da qui. Lingua di lavoro con l'utente: **italiano**.

## Contesto

`vision-cli` è una piattaforma Computer Vision (monorepo `engine/` + `data/`)
per classification, object detection, segmentation, anomaly detection. Prima del
refactor **~45k righe su ~55k erano due librerie clonate** (vendored) dentro
`engine/scripts/`: anomalib (~26k, mai modificata) e YOLOv5 (~18k, solo 5 file
integrati). L'orchestrazione era in ~8 file `.bat` fragili (scambio dati
Python↔batch via `set "..."` + file temporanei).

## Obiettivo concordato con l'utente

1. **De-vendoring**: eliminare i cloni, usare i pacchetti come dipendenze uv pinnate.
2. **Pluggabilità di versione**: poter scegliere per progetto la **versione del
   modello** (YOLO v5/v8/v11/v26…, e modello anomalib) e la **versione del
   pacchetto**. Sono **due assi distinti**:
   - Asse A (modello) → campo in `config.yaml`, a runtime, gratis.
   - Asse B (pacchetto) → pin nell'ambiente uv del task, a build-time.
3. **Manutenibilità**: unificare l'orchestrazione `.bat` in una CLI Python testabile.
4. L'utente **accetta il cambio di baseline** dei modelli YOLO (per poter passare
   ad ultralytics unificato).

## Preferenze dell'utente (IMPORTANTI)

- **MAI** firma nei commit: niente `Co-Authored-By`, niente "Generated with Claude".
  (vedi memoria `no-commit-signature`).
- **Commit per step, senza push**, su branch dedicato (non su `develop`).
- Validare le cose davvero (uv sync + smoke test) prima di dichiararle fatte;
  essere onesti su ciò che non è verificabile qui (training completi: servono
  GPU + dataset reali dell'utente → validati solo a livello import / e2e sintetico).

## Stato attuale

- **Branch**: `refactor/de-vendor-anomalib` (NON ancora su `develop`, NON pushato).
- **Ambiente**: Windows, Python-per-task via **uv** (ogni task = progetto uv in
  `engine/envs/<task>/`, `.venv` isolato). L'orchestrazione gira nell'env `engine`.

### Commit fatti (in ordine)
| Hash | Step | Sintesi |
|---|---|---|
| `06b71ed` | 1 — anomalib de-vendor | −26k righe; `anomalib==0.7.0` pinnato + fix shadowing |
| `b364034` | 2 — YOLOv5→ultralytics | −18k righe; wrapper sottili, scelta versione via `config.yaml` |
| `bcb3247` | 3A — CLI Python | `scripts/cli.py` + `cli_utils.py`, rimossi 6 `.bat` |
| `e534c59` | fix classification (TF) | pin `tensorflow-io-gcs-filesystem==0.31.0` — poi superato dal porting |
| `de58237` | build(uv) | `uv.lock` dei 7 env restanti |
| `1c32f35` | docs | AGENTS.md |
| `3d397f9` | 4 — classification → PyTorch | porting TF→torch (GPU Blackwell), rimosso `onnx_converter` |
| `d3425dd` | docs | AGENTS.md aggiornato (step 4) |
| `564ab73` | 5 — segmentation cu128 | env cu118→cu128 (GPU Blackwell), torch 2.8/py3.11, drop torchaudio |

### Roadmap completa (priorità → dettaglio)
1. ✅ **anomalib de-vendor** — FATTO (`06b71ed`).
2. ✅ **YOLOv5 → ultralytics** (strada A) — FATTO (`b364034`).
3. **Orchestrazione**:
   - ✅ **3A CLI Python** — FATTO (`bcb3247`). Scelta dell'utente: fare solo 3A.
   - ✅ **3B backend registry** — FATTO. `scripts/backends.py`: tabella dichiarativa
     `tipo → Backend(env, train, test, conf_flag, needs_test_folder, input_size)`.
     La CLI usa il registry al posto delle chiavi `config_paths *_train/_test` +
     `if model_type`. NOTA: env isolati → è metadati di orchestrazione, NON adapter
     in-process (i task girano in env uv diversi via subprocess).
4. ✅ **classification → PyTorch** — FATTO (`3d397f9`). Motivo: TF 2.10 (ultima con
   GPU nativa Windows) non supporta la GPU **Blackwell (RTX 5060)** dell'utente →
   girava su CPU. Portato su torch cu128 (GPU nativa). Env, wrapper, export ONNX
   nativo, `.pt` al posto di SavedModel. Validato end-to-end su GPU.
5. ⬜ **Pin/lock ambienti** — lockati: tutti gli env attivi (anomaly_detection,
   object_detection, classification, segmentation, openvino_*, preprocessing,
   labelimg, mask_painter, tests, engine). `onnx_converter` rimosso.
5. ⬜ **Pulizia ruff** — 184 problemi pre-esistenti (per lo più W293 auto-fixabili)
   in file NON toccati dal refactor. Non urgente. E402 è ignorato globalmente di
   proposito (idioma sys.path-bootstrap in tutti gli entry-script).

## Decisioni tecniche chiave (per non ri-scoprirle)

### anomalib (env `envs/anomaly_detection`)
- Pin **obbligatori**: `anomalib==0.7.0` (ultima con API legacy
  `get_configurable_parameters`/`get_model`/`get_datamodule` usata dai wrapper),
  `numpy==1.26.4` (imgaug usa `np.sctypes`, tolto in NumPy 2), `setuptools<81`
  (pytorch-lightning 1.9.x importa `pkg_resources`, tolto in setuptools 81),
  `scikit-learn`+`requests` (importati ma non dichiarati upstream).
- Wrapper `train.py`/`test.py` **invariati**.

### classification (env `envs/classification`) — PyTorch
- `torch==2.8.0`+`torchvision==0.23.0` da indice **cu128** (Blackwell), Python 3.11.
  MobileNetV2 transfer-learning; input in [0,1] (no normalizzazione ImageNet).
- Checkpoint = singolo `.pt` (dict: state_dict, num_classes, input_shape,
  class_names); nome `{batch}_{H}_{W}_{C}_{timestamp}.pt`. Export ONNX nativo
  `torch.onnx` in-process (niente più `tf2onnx`/env `onnx_converter`, rimosso).
- **GPU Blackwell**: TF 2.10 (ultima con GPU nativa Windows) copre solo CUDA 11.2/
  Ampere → non usa la RTX 5060. torch cu128 sì. Modern TF su Windows = solo WSL2.
- **Nota download**: il wheel torch cu128 è ~3GB; su rete instabile il downloader
  uv riparte da zero (non riprende). Rimedio: `curl -C -` del `.whl` + `uv pip
  install <file>`, oppure `UV_HTTP_TIMEOUT` alto + `UV_CONCURRENT_DOWNLOADS=1`.

### object_detection (env `envs/object_detection`)
- `ultralytics==8.3.166` + `onnx>=1.12,<1.18` (evita l'AutoUpdate runtime di
  ultralytics) + `onnxslim` + `onnxruntime`. `environments=["sys_platform=='win32'"]`.
- `train.py`/`test.py` riscritti come wrapper sottili sull'API `YOLO`. Il modello
  si sceglie in `config.yaml` col campo **`model:`** (es. `yolo11s`, `yolov8s`,
  `yolov5su`, `yolo11s-seg`). Template aggiornato: `weights:` → `model:`.
- Versioni intercambiabili senza toccare codice: v5 (`yolov5su`), v8 (`yolov8s`),
  v9/v10 (`yolov9s`/`yolov10s`), v11 (`yolo11s`, senza "v"); taglie n<s<m<l<x.
- `yolo_segmentation`: segmentation Ultralytics (ex `yolov5_segmentation`, rinominato
  perché il nome v5 era fuorviante ed era **non funzionante** — mancavano template e
  blueprint). Ora ha `data/templates/yolo_segmentation/config.yaml` (`model: yolo11s-seg`)
  + blueprint in `ml_pipeline.yaml`; riusa i wrapper/env di object_detection. **Distinto**
  dalla `segmentation` PyTorch (quella usa maschere + ImageNet norm; questa usa label
  poligoni YOLO + `zero_one`).
- **GPU** ✅: `torch==2.8.0`+`torchvision==0.23.0` cu128 pinnati (py3.11) → ultralytics
  usa la GPU Blackwell. Validato: train YOLO su `CUDA:0 (RTX 5060)`.

### object_detection_rfdetr (env `envs/object_detection_rfdetr`) — RF-DETR
- Secondo backend di object detection (transformer DETR, Roboflow), **pluggable**
  accanto a ultralytics. Nel menu "Nuovo Progetto", dopo "Object detection", si
  sceglie il backend: `1. Ultralytics (YOLO)` / `2. RF-DETR`. RF-DETR → nuovo
  model type **`object_detection_rfdetr`** (registry `backends.py`, env proprio).
- Env: `rfdetr[train]` (porta pytorch_lightning, pycocotools, albumentations,
  torchmetrics…) su torch **2.8.0/torchvision 0.23.0 cu128** (GPU Blackwell).
  `rfdetr` **non pinna torch** → accetta il cu128. `environments=["win32"]`.
- Le label si continuano a fare in **YOLO** (`dataset/{images,labels}`).
  `yolo_coco.py` converte gli split (post auto-split) nel layout **COCO roboflow**
  (`{train,valid,test}/_annotations.coco.json`) prima del training, tramite
  **`supervision`** (`DetectionDataset.from_yolo→as_coco`, dipendenza di rfdetr). Variante scelta
  in `config.yaml` (`model: rfdetr_nano|small|medium|large`; tutte block=32, quindi
  `resolution` multipla di 32). `num_classes` è dedotto da RF-DETR da `len(categories)`.
- **Mappatura classi**: COCO `category_id = yolo_class + 1` (1-based); `predict`
  ritorna il category_id originale → `test.py` sottrae 1 per tornare alla classe YOLO.
- Wrapper forzano **UTF-8** su stdout/stderr (le tabelle metriche Unicode di RF-DETR
  crashavano sulla codepage cp1252 di Windows).
- **GPU** ✅ validato e2e su `CUDA:0 (RTX 5060)`: train sintetico → `checkpoint_best_total.pth`
  → export ONNX; inferenza → immagini annotate + label YOLO con classe corretta.
- **OpenVINO** ✅: il path ONNX→OpenVINO→INT8 esistente funziona **senza modifiche**
  (verificato e2e). `mo` converte l'ONNX RF-DETR (deformable attention inclusa) in IR;
  la calibrazione di `quant_openvino.py` usa normalizzazione ImageNet = **esattamente**
  l'input di RF-DETR (`means=[.485,.456,.406]`, `stds=[.229,.224,.225]`), quindi INT8 accurata.
- **names dict o lista**: `yolo_coco._names_to_classes` / `test._class_name` accettano
  sia `{0: cane}` sia `[cane, gatto]` (le label `.txt` hanno sempre l'id intero; i nomi
  sono solo display).

### Comando `remove-model` (2026-07-22)
- Menu 13 / `vision remove-model <c> [m] [--keep-data] [--yes]`: rimuove un modello
  da un progetto (voce in ml_pipeline.yaml + cartella data/<c>/<m> + artifacts/<c>/<m>).
  Distruttivo → mostra cosa rimuove (con dimensioni) + conferma (`--yes` per script);
  `--keep-data` rimuove solo la voce registro. Gestisce il caso "cartella già cancellata
  a mano" (pulisce comunque ml_pipeline). Logica testabile in
  `create_project.remove_model_entry()`. Ricorda il re-save DVC. Validato e2e via CLI.

### Comando `compare` — tool decisionale (2026-07-22)
- Menu 12 / `vision compare <c> <m> --backends yolo11n,rfdetr_nano [--epochs N]`:
  allena N backend sullo STESSO dataset e confronta mAP / ms-img / dimensione +
  verdetto tradeoff. Solo famiglie confrontabili (detection: object_detection vs
  object_detection_rfdetr; seg: yolo_segmentation vs rfdetr_segmentation).
  **Sequenziale by design** (1 GPU: parallelo → OOM + timing falsato). Equità:
  auto_split seedato condiviso (stesso split) + `--epochs` condiviso. Ogni config
  è generato dal template del tipo (compare_utils.build_backend_config) con
  names/nc/epochs/seed iniettati; il config del progetto è ripristinato in finally
  (write in-place con backup del testo originale). Output: tabella a schermo +
  `artifacts/<c>/<m>/compare/comparison.{md,json}`. Funzioni pure in
  `compare_utils.py` (mapping model→tipo, config-gen, tabella, verdetto — unit
  tested). `evaluate` ora scrive `inference_ms_per_image` in metrics.json (YOLO:
  results.speed di Ultralytics; RF-DETR: loop cronometrato CUDA-synced, salta la
  1a immagine per il warm-up). Validato e2e su GPU via CLI (yolo11n vs rfdetr_nano).
  NOTA: il timing RF-DETR è rumoroso su val set minuscoli (warm-up); affidabile su
  dataset reali. NOTA: README inglese è sul branch docs/readme-english (non ancora
  mergiato) — la voce compare va aggiunta lì al merge.

### Comando `demo` — modelli COCO pretrained (2026-07-14)
- Menu 11 / `vision demo --task detection|segmentation --backend yolo|rfdetr
  --variant V --images DIR [--conf]`: matrice 2×2 (task × backend) su cartella
  immagini qualsiasi, senza progetto/config. Standalone (`DEMO_BACKENDS` in cli.py:
  backend→env+demo.py, non dal registry). Segmentation: YOLO usa modelli `-seg`
  (Ultralytics disegna le maschere), RF-DETR usa `RFDETRSeg*` + `sv.MaskAnnotator`.
  YOLO: annotazione Ultralytics nativa (auto-download `yolo11n.pt`/`-seg.pt`).
  RF-DETR: legge `detections.data["class_name"]` (RF-DETR risolve gli id COCO
  SPARSI da sé — NON usare `-1` come nei modelli custom). GPU default. Validato su
  bus.jpg tutte 4 le combo (RF-DETR-seg nano → 5 maschere 1080×810, nomi COCO ok).
  Nota: RFDETRSeg emette un warning innocuo su `_kp_active_mask` (param keypoint).
- **RF-DETR instance segmentation nel pipeline** (2026-07-16): tipo
  `rfdetr_segmentation` (menu Segmentation → 3). Condivide env+script di
  object_detection_rfdetr; il comportamento (variante `RFDETRSeg*`, I/O maschere)
  è guidato dal campo `model` del config (`rfdetr_seg_nano|small|medium|large`)
  via helper `is_segmentation`/`resolve_variant_class_name` in yolo_coco.
  yolo_coco porta già i poligoni in COCO-segmentation (supervision, nessuna
  modifica). test.py: label poligoni YOLO-seg (da maschere, cv2.findContours) +
  MaskAnnotator. evaluate.py: mask mAP (MeanAveragePrecision MASKS, GT poligoni
  rasterizzati). Schema pydantic condiviso (RFDETRConfig, +varianti seg); il
  check resolution %32 è stato RIMOSSO (divisore = patch_size*num_windows: 32
  detection, 12/24 seg → lo valida RF-DETR al train con messaggio chiaro).
  Fix latente: `_gather_images` in test.py guarda anche `<path>/images/` (la CLI
  copia lo split val con sottocartella images/). Validato e2e su GPU: train
  (monitor val/segm_mAP_50_95) → ONNX → auto-evaluate mask mAP50 0.83 → test
  poligoni. GATE preliminari confermati (YOLO-seg→COCO-seg, RFDETRSeg.train, predict maschere).

### Trasparenza device in inferenza (2026-07-14)
- Ogni `test` stampa GPU/CPU reale. Classification/OD(YOLO)/RF-DETR/seg-PyTorch → GPU
  auto. **Eccezione**: seg in `--mode onnx` gira su **CPU** perché l'env ha `onnxruntime`
  (non `-gpu`): prima ripiegava in silenzio, ora chiede CUDAExecutionProvider solo se
  disponibile e **avvisa** del fallback. Per GPU vera su ONNX seg: aggiungere
  `onnxruntime-gpu` all'env segmentation (non fatto: tradeoff peso/compatibilità).

### GPU per task (stato)
- classification ✅ cu128 · segmentation ✅ cu128 · object_detection ✅ cu128 ·
  object_detection_rfdetr ✅ cu128 · anomaly_detection ⬜ (CPU: torch legato ad
  anomalib 0.7 / pytorch-lightning 1.9, aggiornare la GPU lì richiederebbe una
  versione più nuova di anomalib).

### export-dataset (YOLO→COCO)
- Menu **9** / `vision export-dataset <commessa>`: converte il dataset YOLO
  (`dataset/{images,labels}`) in un COCO flat (`_annotations.coco.json` + immagini)
  in `artifacts/<commessa>/<modello>/coco_export`. Riusa `yolo_coco.export_coco`
  (stessa via `supervision` del training rfdetr). YOLO resta la **sorgente unica**;
  il COCO è un deliverable derivato. Gira nell'env `object_detection_rfdetr`.

### Audit pre-pubblicazione (2026-07-10) — bug corretti
- Audit completo del repo in vista della pubblicazione GitHub. Fix (tutti validati,
  segmentation con e2e sintetico su GPU): auto-split segmentation non collegato al
  training (splits_dir/output_dir); test split ora opzionale; `persistent_workers`
  con `num_workers: 0`; `training.lr` era ignorato (hardcoded 2e-4); preview
  augmentation su file (era `plt.show()` bloccante); nome ONNX da arch/backbone
  (era hardcoded `unet_resnet34`); `run_capture` non cattura più stderr (i menu
  export erano invisibili — regressione BAT→Python); classification test con
  classi non numeriche; metadati ONNX = metriche dell'epoca salvata;
  `torch.load(weights_only=True)`; suite verde (test_quantization riscritto su IR
  reale, 33 pass/0 fail); ruff 126→0 + job lint in CI; regex pre-commit corrette
  (prima non matchavano nulla); rimosso shim `parse_yaml.py`.
- **LICENSE**: **MIT** (2026-07-15). File `LICENSE` alla root, copyright "Andrea
  Tiberti"; aggiornati `engine/pyproject.toml` (`license = "MIT"`), badge
  `engine/README.md` e sezione License nel README root.
- **Splitter unificato** (2026-07-10): `data_splitter.py` ora contiene il motore
  unico (`_partition` + `split_paired_folders`/`split_class_folders`) e i tre
  entry point per task (`perform_auto_split`, `perform_classification_auto_split`,
  `perform_segmentation_auto_split`) con firme invariate. Garanzie comuni: split
  deterministico (`auto_split.seed`, default 42), val mai vuoto se ratio>0, output
  ricreato fresco. Rimossi: splitter locale in classification/train.py, split_dataset
  in segmentation/dataset_utils, CLI rotto segmentation/split_dataset.py.
  13 unit test (`tests/test_split.py`) + e2e GPU su tutti e tre i task.
- **Modalità non-interattiva** (2026-07-10): `modello` sulla riga di comando =
  nessun prompt (selezione per nome via `choose_model(commessa, modello)`, default
  per i flag mancanti). Flag `test`: `--conf-thres/--threshold`, `--model-path`
  (bypass selezione nei 5 test.py), `--input-size`, `--mode pytorch|onnx` (seg).
  Menu interattivo invariato. Job CI `e2e-smoke` (workflow_dispatch + lunedì 05:00
  UTC): progetto sintetico → train CPU → ONNX → inference via CLI reale
  (`engine/tests/e2e/make_classification_project.py`). Validato locale con stdin
  chiuso su classification e segmentation (entrambi i mode).
- **Validazione schema config** (2026-07-10): `scripts/config_schemas.py` (pydantic,
  env engine+tests) — schemi per classification/od/yolo_seg/rfdetr/segmentation,
  `extra="forbid"` con suggerimento "forse intendevi" (difflib), vincoli di valore
  (input_size %32, variante rfdetr, nc vs names...). Gate in `cli._check_model_config`
  → blocca il lancio PRIMA di provisionare l'env task. anomaly_detection esclusa di
  proposito (config OmegaConf di anomalib, validata dalla libreria). Test: ogni
  template deve validare col suo schema (pin template↔schema). NOTA: annotations
  `typing.Optional/Union` obbligatorie in config_schemas.py (pydantic le valuta a
  runtime su py3.9) — per-file-ignore UP006/UP007/UP035 in ruff. Config 111 reale
  verificato: valida.
- **Comando `evaluate`** (2026-07-13): menu 10 / `vision evaluate <c> [m]
  [--model-path] [--split]` → metriche vere su split etichettato +
  `artifacts/<c>/<m>/metrics/metrics.json`. Per task: od/yolo_seg = `YOLO.val`
  ufficiale (mAP50/50-95/P/R, + mask per -seg); rfdetr = supervision
  `MeanAveragePrecision` (GT da label YOLO, pred a soglia ~0, rimappatura
  COCO→YOLO); segmentation = IoU/Dice dataset + media per immagine;
  classification = accuracy/P/R/F1 per classe, confusion matrix, AUC+soglia
  ottima (binario). Script evaluate NON interattivi (checkpoint più recente se
  manca --model-path). Registry: campo `Backend.evaluate` (+`evaluate_path`);
  anomaly esclusa (AUROC/F1 dallo stage test di anomalib). Helper condivisi in
  `eval_utils.py`. Validato e2e via CLI reale sui 4 flussi; controprova rfdetr:
  ckpt 1 epoca → mAP 0.0, 6 epoche → mAP 1.0 (pipeline metrica corretta).
  **Auto-evaluate post-training** (2026-07-14): dopo ogni training riuscito la
  CLI lancia l'evaluate sul val split (skip: `--no-evaluate`; train fallito o
  task senza evaluate → salta). L'inferenza (`test`) resta senza metriche di
  proposito (gira su cartelle anche non etichettate).
- Restano aperti (proposti, non richiesti): supporto Linux/macOS, GIF nel README,
  LICENSE.

### Quantizzazione OpenVINO INT8 — calibrazione model-aware
- Il preprocessing di calibrazione deve combaciare con l'input reale del modello.
  Profilo per tipo in `Backend.calib_normalization`:
  - `zero_one` (`[0,1]`, no mean/std): classification, object_detection (YOLO), yolo_segmentation.
  - `imagenet` (`[0,1]` + ImageNet mean/std): segmentation, object_detection_rfdetr.
- `cmd_export_openvino` risolve il tipo da `ml_pipeline.yaml` (`_model_type_for`) e
  passa `--normalization` a `quant_openvino.py`. Prima era sempre ImageNet (giusto per
  seg/rfdetr, **sbagliato** per classification/YOLO). Entrambi i profili validati e2e.

### CLI (3A)
- `scripts/cli.py` = menu interattivo (uguale a prima) + sottocomandi:
  `new/train/test/export-onnx/export-openvino/dvc-save/preprocessing/labeling`.
- `scripts/cli_utils.py` = risoluzione env uv (come `_resolve_py.bat`) + lancio
  task con `scripts/` su PYTHONPATH. Testabile (`tests/test_cli.py`).
- `model_selector.choose_model()` ritorna il dict in-process (basta l'hack `set`).
- `vision.bat` = shell sottile: `uv run --project engine python scripts/cli.py %*`.
- Rimossi: `run_training/testing/exporting/openvino_export/labeling.bat`,
  `tools/preprocessing-tool.bat`. Tenuti: `_resolve_py.bat`, `run_pytest.bat`.
- `scripts/cli.py` usa `from __future__ import annotations` (Python 3.9 non
  supporta `str | None` a runtime).

### Fix collaterali (utili sapere)
- Rinominati `scripts/onnx/`→`scripts/onnx_export/` e `scripts/openvino/`→
  `scripts/openvino_export/`: con `scripts/` su PYTHONPATH facevano **shadowing**
  dei pacchetti reali (`find_spec("openvino")` risolveva alla cartella locale).
- classification: pin `tensorflow-io-gcs-filesystem==0.31.0` (ultima con wheel win).

## Come testare / lanciare (Windows)

```bat
cd C:\Users\Andrea\Documents\Develop\Mio\vision-cli
git checkout refactor/de-vendor-anomalib
vision.bat                         REM menu interattivo
vision.bat new 1230 st1 object_detection
vision.bat train 1230              REM comando diretto
vision.bat test 1230
cd engine & scripts\bat\run_pytest.bat   REM test suite
```
- Dati: `vision-cli\data\data\<commessa>\<modello>\dataset\{images,labels}`.
  Radice dati sovrascrivibile con `set VISION_DATA_ROOT=...`.
- Env creati on-demand al primo uso (uv sync). Tutto isolato nei `.venv` uv;
  nulla nel Python di sistema (eccezione nota: ultralytics può auto-installare a
  runtime DENTRO il suo venv; il caso onnx è già pinnato).

## Note di validazione
- Suite engine: **22 pass**, 2 fail **pre-esistenti** (`test_dvc_add_flow`,
  `test_quantization` — mock/dvc, non legati al refactor; confermato su baseline).
- Training reali NON eseguibili qui (GPU/dataset). Validati: import API, e2e
  sintetico YOLO (auto-split→data.yaml→train→ONNX+metadata), import TF/anomalib.

## Prossimo passo
L'utente sta **testando manualmente su dati reali** (prende lui le immagini).
In attesa di: esito test manuali; decisione su **3B** (registry) e sul commit dei
`uv.lock` restanti. Vedi anche i file in `.claude/.../memory/` (`refactor-direction`,
`no-commit-signature`).
