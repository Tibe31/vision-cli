# ARTIFACT – Imago Deep Learning Platform

**ARTIFACT** è una piattaforma modulare per la gestione di progetti di Machine Learning, sviluppata per garantire **riproducibilità**, **scalabilità** e **semplicità d’uso**.

Il sistema fornisce un’interfaccia unica (`ARTIFACT.bat`) che astrae la complessità della gestione di ambienti, percorsi e comandi, consentendo di governare l’intero ciclo di vita di un progetto ML:
- Creazione e strutturazione del progetto
- Etichettatura dei dati
- Versionamento di dati e modelli con DVC
- Training, test ed esportazione dei modelli

## Filosofia
- **Separazione tra Codice e Dati**: Il codice risiede in `ai-engine`, mentre dati, modelli e artefatti sono in `ai-data`.
- **Automazione**: L’interfaccia testuale automatizza le operazioni ripetitive e gestisce autonomamente gli ambienti Conda.
- **Tracciabilità**: DVC e Git garantiscono la piena riproducibilità di esperimenti e dataset.
- **Modularità**: Supporto nativo per diversi task di Computer Vision:
    1.  **Classification**
    2.  **Object Detection**
    3.  **Segmentation**
    4.  **Anomaly Detection**

---

## Guida all'Utilizzo

L'interfaccia principale è `ARTIFACT.bat`. All'avvio, lo script verifica automaticamente la presenza degli ambienti di Anaconda necessari. Se mancanti, guiderà l'utente nell'installazione.

### 1. Train
Questa opzione avvia il processo di addestramento di un modello.

**Flusso di lavoro:**
1.  **Selezione Commessa**: Lo script chiede il numero della commessa su cui lavorare.
2.  **Selezione Modello**: Viene presentato un elenco dei modelli disponibili per quella commessa. L'utente ne seleziona uno.
3.  **Attivazione Ambiente**: Il sistema determina il tipo di task (es. `object_detection`) associato al modello e attiva l'ambiente Conda corrispondente (es. `conda activate object_detection`). Questo processo è automatico.
4.  **Esecuzione Training**: Viene lanciato lo script di training specifico per il task (es. `ai-engine/scripts/object_detection/train.py`), passando come argomenti la commessa e il nome del modello. Lo script di training leggerà la configurazione dal file `ml_pipeline.yaml` del progetto per ottenere iperparametri, percorsi del dataset e altre impostazioni.
5.  **Output**: Al termine, i modelli addestrati, i log e altri artefatti vengono salvati nella cartella `ai-data/artifacts/<commessa>/<modello>`.

### 2. Test
Questa opzione esegue il test di un modello addestrato su un set di immagini.

**Flusso di lavoro:**
1.  **Selezione Commessa e Modello**: Come per il training, l'utente seleziona la commessa e il modello da testare.
2.  **Attivazione Ambiente**: Viene attivato l'ambiente Conda corretto in base al tipo di modello.
3.  **Esecuzione Test**: Lo script lancia il file di test specifico per il task (es. `ai-engine/scripts/object_detection/test.py`).
4.  **Input/Output**: Lo script di test utilizza:
    -   **Immagini di input**: Dalla cartella `ai-data/artifacts/<commessa>/<modello>/test_folder`.
    -   **Modelli**: Dalla cartella `ai-data/artifacts/<commessa>/<modello>/models`.
    -   **Output**: I risultati (es. immagini con inferenze, metriche) vengono salvati in `ai-data/artifacts/<commessa>/<modello>/output`.

### 3. Crea Nuovo Progetto
Inizializza la struttura di cartelle e file per un nuovo progetto di machine learning.

**Flusso di lavoro:**
1.  **Input Utente**: Vengono richiesti tre parametri:
    -   Numero della nuova **commessa**.
    -   Nome del nuovo **modello**.
    -   Tipo di **algoritmo** (Classification, Object Detection, ecc.).
2.  **Creazione Struttura**: Lo script `create_project.py` genera la seguente struttura:
    -   `ai-data/data/<commessa>/<modello>`: Cartella per il dataset.
    -   `ai-data/artifacts/<commessa>/<modello>`: Cartella per gli artefatti del modello.
    -   Copia un template di `ml_pipeline.yaml` nella cartella del dato, da personalizzare.
3.  **Versionamento DVC**:
    -   Il sistema attiva l'ambiente `dvc`.
    -   La nuova cartella del dataset (`ai-data/data/<commessa>`) viene automaticamente aggiunta al tracciamento di DVC. Questo crea un file `.dvc` corrispondente che deve essere committato su Git.

### 4. Salva Modifiche Dati (DVC)
Guida l'utente nel processo di versionamento dei dati tramite DVC e Git.

**Flusso di lavoro:**
1.  **Attivazione Ambiente**: Viene attivato l'ambiente `dvc`.
2.  **Esecuzione DVC Manager**: Viene lanciato lo script `dvc_manager.py`, che offre un'interfaccia guidata per eseguire i seguenti passaggi:
    -   `dvc add`: Aggiungere o aggiornare i file tracciati.
    -   `dvc commit`: Registrare una nuova versione dei dati (senza pushare).
    -   `dvc push`: Caricare i dati nello storage remoto di DVC.
    -   `git commit & push`: Lo script ricorda all'utente di committare e pushare i file `.dvc` e `.gitignore` modificati per finalizzare il versionamento.

### 5. Labeling dei dati
Fornisce accesso a strumenti per l'etichettatura delle immagini.

**Flusso di lavoro:**
1.  **Sottomenù**: L'utente sceglie il tipo di labeling:
    -   **Object Detection (labelImg)**: Per disegnare bounding box.
    -   **Segmentation (Mask Painter)**: Per creare maschere di segmentazione.
2.  **Attivazione Ambiente e Avvio Tool**:
    -   Viene attivato l'ambiente Conda dedicato (`labelimg` o `mask_painter`).
    -   L'applicazione corrispondente (`labelImg` o `Mask Painter`) viene avviata.
    -   Al termine, l'ambiente viene disattivato automaticamente.

### 6. Esporta Modello in ONNX
Converte un modello addestrato (solitamente in formato PyTorch) nel formato ONNX (Open Neural Network Exchange) per l'inferenza cross-platform.

**Flusso di lavoro:**
1.  **Selezione Commessa e Modello**: L'utente seleziona la commessa e il modello da esportare.
2.  **Selezione Checkpoint**: Lo script `export_model.py` chiede quale specifico file di modello (checkpoint, es. `best.pt` o `last.pt`) si desidera convertire.
3.  **Attivazione Ambiente**: Viene attivato l'ambiente Conda corretto.
4.  **Esecuzione Esportazione**: Lo script esegue la conversione e salva il file `.onnx` risultante nella cartella degli artefatti del modello (`ai-data/artifacts/<commessa>/<modello>/models`).