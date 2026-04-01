# Logos Engine – Vision Learning Platform

**Logos Engine** è una piattaforma modulare per la gestione di progetti di Machine Learning, sviluppata per garantire **riproducibilità**, **scalabilità** e **semplicità d’uso**.

Il sistema fornisce un’interfaccia unica (`ARTIFACT.bat`) che astrae la complessità della gestione di ambienti, percorsi e comandi, consentendo di governare l’intero ciclo di vita di un progetto ML:
- Creazione e strutturazione del progetto
- Etichettatura dei dati
- Versionamento di dati e modelli con DVC
- Training, test ed esportazione dei modelli

## Filosofia
- **Separazione tra Codice e Dati**: Il codice risiede in `logos-engine`, mentre dati, modelli e artefatti sono in `arche-data`.
- **Automazione**: L’interfaccia testuale automatizza le operazioni ripetitive e gestisce autonomamente gli ambienti Conda.
- **Tracciabilità**: DVC e Git garantiscono la piena riproducibilità di esperimenti e dataset.
- **Configurazione centralizzata**: L'intero comportamento di un modello è definito da due file YAML, garantendo chiarezza e riproducibilità.
- **Modularità**: Supporto nativo per diversi task di Computer Vision:
    1.  **Classification**
    2.  **Object Detection**
    3.  **Segmentation**
    4.  **Anomaly Detection**

---

## I File di Configurazione: `ml_pipeline.yaml` e `config.yaml`

La configurazione di ogni progetto è governata da due file principali, che lavorano in sinergia.

### `ml_pipeline.yaml`
- **Scopo**: È il file di **registro a livello di commessa**. Si trova in `arche-data/data/<numero_commessa>/` e contiene l'elenco di tutti i modelli (o "stazioni") associati a quella specifica commessa.
- **Struttura**: Funge da "indice". Per ogni modello, definisce attributi di alto livello come il nome, il tipo di task (es. `object_detection`) e l'ambiente Conda da utilizzare.
- **Utilizzo**: Quando si avviano operazioni come il training o il test, questo file viene letto per primo per permettere all'utente di scegliere su quale modello della commessa operare.

### `config.yaml`
- **Scopo**: È il file di **configurazione tecnica a livello di modello/stazione**. Si trova in `arche-data/data/<commessa>/<nome_modello>/` e contiene tutti gli iperparametri e le impostazioni specifiche per un singolo modello.
- **Struttura**: Questo file definisce in dettaglio il comportamento del modello e del processo di training/testing. Esempi di parametri includono:
    - **Percorsi**: Path alle cartelle di training, validazione e test.
    - **Iperparametri di Training**: `batch_size`, numero di `epochs`, `learning_rate`.
    - **Data Augmentation**: Elenco delle tecniche di augmentation da applicare (rotazioni, flip, cambi di luminosità, ecc.).
    - **Architettura del Modello**: Parametri specifici della rete neurale.
- **Utilizzo**: Una volta che il modello è stato selezionato tramite `ml_pipeline.yaml`, lo script di training/test legge questo file per ottenere tutte le direttive operative.

---

## Guida all'Utilizzo

L'interfaccia principale è `ARTIFACT.bat`. All'avvio, lo script verifica automaticamente la presenza degli ambienti Conda necessari. Se mancanti, guiderà l'utente nell'installazione.

### 1. Train
Questa opzione avvia il processo di addestramento di un modello.

**Flusso di lavoro:**
1.  **Selezione Commessa**: Lo script chiede il numero della commessa.
2.  **Selezione Modello**: Legge `ml_pipeline.yaml` e presenta un elenco dei modelli disponibili. L'utente ne seleziona uno.
3.  **Attivazione Ambiente**: Il sistema determina il tipo di task dal `ml_pipeline.yaml` e attiva l'ambiente Conda corrispondente.
4.  **Esecuzione Training**: Viene lanciato lo script di training specifico, che a sua volta legge il file `config.yaml` del modello per ottenere tutti i parametri (batch size, augmentations, percorsi, ecc.).
5.  **Output**: Al termine, i modelli addestrati e i log vengono salvati nella cartella `arche-data/artifacts/<commessa>/<modello>`.

### 2. Test
Esegue il test di un modello addestrato su un set di immagini.

**Flusso di lavoro:**
1.  **Selezione Commessa e Modello**: Come per il training, l'utente seleziona la commessa e il modello da testare.
2.  **Attivazione Ambiente**: Viene attivato l'ambiente Conda corretto.
3.  **Esecuzione Test**: Lo script di test viene eseguito usando i parametri definiti nel `config.yaml` del modello.
4.  **Input/Output**:
    -   **Immagini di input**: Dalla cartella `arche-data/artifacts/<commessa>/<modello>/test_folder`.
    -   **Output**: I risultati vengono salvati in `arche-data/artifacts/<commessa>/<modello>/output`.

### 3. Crea Nuovo Progetto
Inizializza la struttura per un nuovo progetto.

**Flusso di lavoro:**
1.  **Input Utente**: Vengono richiesti: numero commessa, nome modello, tipo di algoritmo.
2.  **Creazione Struttura**: Lo script `create_project.py` genera le cartelle e, soprattutto:
    -   **Crea/Aggiorna `ml_pipeline.yaml`**: Aggiunge il nuovo modello al file di registro della commessa.
    -   **Copia `config.yaml`**: Copia il template di `config.yaml` appropriato per il tipo di task in `arche-data/data/<commessa>/<nome_modello>/`.
3.  **Versionamento DVC**: La nuova cartella dati (`arche-data/data/<commessa>`) viene automaticamente aggiunta al tracciamento di DVC.

### 4. Salva Modifiche Dati (DVC)
Guida l'utente nel versionamento dei dati.

**Flusso di lavoro:**
1.  **Attivazione Ambiente**: Viene attivato l'ambiente `dvc` (`conda activate dvc`).
2.  **Esecuzione DVC Manager**: Lo script `dvc_manager.py` astrae i comandi `dvc add`, `dvc commit`, `dvc push` e `git commit/push` in un'interfaccia guidata.

### 5. Pull di un Dataset Esistente (DVC)
Scarica i dati di una commessa esistente dal remote storage di DVC.

**Flusso di lavoro:**
1.  **Apri un terminale** nella cartella `arche-data` e attivate l'ambiente virtuale (`conda activate dvc`).
2.  **Aggiorna il repository Git** per ottenere i file `.dvc` più recenti con il comando: `git pull`
3.  **Scarica i dati** usando DVC. Specifica il file `.dvc` della commessa che ti interessa (es. `data/1234.dvc`): `dvc pull data/1234.dvc`
4.  **Attendi il completamento**: DVC scaricherà i file necessari nella cartella `arche-data/data/<numero_commessa>`.

### 6. Labeling dei dati
Fornisce accesso a strumenti per l'etichettatura.

**Flusso di lavoro:**
1.  **Sottomenù**: L'utente sceglie tra **Object Detection (labelImg)** e **Segmentation (Mask Painter)**.
2.  **Attivazione Ambiente e Avvio Tool**: Viene attivato l'ambiente Conda dedicato e avviata l'applicazione corrispondente.

### 7. Esporta Modello in ONNX
Converte un modello addestrato nel formato ONNX per l'inferenza.

**Flusso di lavoro:**
1.  **Selezione Commessa e Modello**: L'utente seleziona il modello da esportare.
2.  **Selezione Checkpoint**: Lo script chiede quale specifico file di modello (es. `best.pt`) convertire.
3.  **Attivazione Ambiente** e **Esecuzione**: Lo script esegue la conversione e salva il file `.onnx` nella cartella degli artefatti del modello.
