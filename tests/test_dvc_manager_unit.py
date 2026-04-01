import pytest
import subprocess
from unittest.mock import patch, MagicMock
import sys
import os
from pathlib import Path

# Aggiungi la cartella degli script al sys.path per importare dvc_manager
SCRIPTS_PATH = Path(__file__).parent.parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS_PATH))

import dvc_manager

# Mock per la funzione msvcrt.getch() che blocca l'esecuzione su Windows
# Non e' presente su Linux/macOS, quindi e' meglio mockarla sempre per i test
@pytest.fixture(autouse=True)
def mock_msvcrt_getch():
    with patch('msvcrt.getch', return_value=b'\r') as mock_getch:
        yield mock_getch

class TestRunCommand:

    @patch('subprocess.run')
    def test_run_command_success(self, mock_subprocess_run):
        mock_subprocess_run.return_value = MagicMock(stdout="Success", stderr="", returncode=0)
        
        with patch('builtins.print') as mock_print:
            result = dvc_manager.run_command(["echo", "hello"])
            assert result is True
            mock_subprocess_run.assert_called_once_with(["echo", "hello"], check=True, capture_output=True, text=True, cwd=None)
            mock_print.assert_any_call("> Eseguo: echo hello")
            mock_print.assert_any_call("--- STDOUT ---")
            mock_print.assert_any_call("Success")

    @patch('subprocess.run')
    def test_run_command_generic_failure(self, mock_subprocess_run):
        mock_subprocess_run.side_effect = subprocess.CalledProcessError(returncode=1, cmd=["bad_cmd"], stderr="Error")
        
        with patch('builtins.print') as mock_print:
            result = dvc_manager.run_command(["bad_cmd"])
            assert result is False
            mock_print.assert_any_call("[ERRORE] Il comando ha fallito con codice 1")
            mock_print.assert_any_call("--- STDERR (from error) ---")
            mock_print.assert_any_call("Error")

    @patch('subprocess.run')
    def test_run_command_dvc_no_changes(self, mock_subprocess_run):
        mock_subprocess_run.side_effect = subprocess.CalledProcessError(returncode=1, cmd=["dvc", "add"], stderr="No changes to track")
        
        with patch('builtins.print') as mock_print:
            result = dvc_manager.run_command(["dvc", "add", "data"])
            assert result is True
            mock_print.assert_any_call("Nessuna modifica rilevata, loperazione è considerata riuscita.")

    @patch('subprocess.run')
    def test_run_command_git_no_changes(self, mock_subprocess_run):
        mock_subprocess_run.side_effect = subprocess.CalledProcessError(returncode=1, cmd=["git", "commit"], output="nothing to commit, working tree clean")
        
        with patch('builtins.print') as mock_print:
            result = dvc_manager.run_command(["git", "commit", "-m", "msg"])
            assert result is True
            mock_print.assert_any_call("Nessuna modifica rilevata, loperazione è considerata riuscita.")


class TestDvcCommitWorkflow:

    @pytest.fixture(autouse=True)
    def setup_mocks(self):
        # Mock input() per simulare l'utente
        self.mock_input = patch('builtins.input').start()
        # Mock run_command per controllare il flusso dei comandi
        self.mock_run_command = patch('dvc_manager.run_command').start()
        # Mock subprocess.run per dvc status e git status
        self.mock_subprocess_run = patch('subprocess.run').start()

        # Imposta i valori di default per i mock
        self.mock_input.side_effect = ["1230", "s", "Test commit message"]
        self.mock_run_command.return_value = True
        self.mock_subprocess_run.return_value = MagicMock(stdout="", stderr="", returncode=0)

        # Mock per i percorsi in modo dinamico
        project_root = Path(__file__).parent.parent.parent
        scripts_path = project_root / "logos-engine" / "scripts"
        ai_engine_path = project_root / "logos-engine"

        self.mock_path_resolve = patch('pathlib.Path.resolve', return_value=scripts_path).start()
        self.mock_path_parents = patch.object(Path, 'parents', new_callable=MagicMock).start()
        self.mock_path_parents.return_value = [ai_engine_path, project_root]

        yield
        patch.stopall()

    @patch('pathlib.Path.exists', return_value=True)
    @patch('builtins.print')
    def test_dvc_commit_workflow_no_changes(self, mock_print, mock_exists):
        # Simula che DVC e Git siano puliti
        self.mock_subprocess_run.side_effect = [
            MagicMock(stdout="Data and pipelines are up to date.", stderr="", returncode=0), # dvc status
            MagicMock(stdout="nothing to commit, working tree clean", stderr="", returncode=0) # git status
        ]
        self.mock_input.side_effect = ["1230"]

        dvc_manager.dvc_commit_workflow()

        mock_print.assert_any_call("\n--- Tutto aggiornato. Nessuna modifica da salvare. ---")
        self.mock_run_command.assert_not_called() # Nessun comando dvc/git dovrebbe essere eseguito

    @patch('pathlib.Path.exists', return_value=True)
    @patch('builtins.print')
    def test_dvc_commit_workflow_user_cancels(self, mock_print, mock_exists):
        # Simula modifiche presenti
        self.mock_subprocess_run.side_effect = [
            MagicMock(stdout="Modified: data/1230", stderr="", returncode=0), # dvc status
            MagicMock(stdout="Changes not staged for commit", stderr="", returncode=0) # git status
        ]
        self.mock_input.side_effect = ["1230", "n"]

        dvc_manager.dvc_commit_workflow()

        mock_print.assert_any_call("Operazione annullata.")
        self.mock_run_command.assert_not_called()

    @patch('pathlib.Path.exists', return_value=True)
    @patch('builtins.print')
    def test_dvc_commit_workflow_full_success(self, mock_print, mock_exists):
        # Simula modifiche presenti
        self.mock_subprocess_run.side_effect = [
            MagicMock(stdout="Modified: data/1230", stderr="", returncode=0), # dvc status
            MagicMock(stdout="Changes not staged for commit", stderr="", returncode=0) # git status
        ]
        self.mock_input.side_effect = ["1230", "s", "Test commit message"]
        self.mock_run_command.return_value = True # Tutti i comandi dvc/git hanno successo

        dvc_manager.dvc_commit_workflow()

        mock_print.assert_any_call("\n--- Salvataggio DVC e Git completato con successo! ---")
        assert self.mock_run_command.call_count == 5 # dvc add, dvc push, git add, git commit, git push

    @patch('pathlib.Path.exists', return_value=True)
    @patch('builtins.print')
    def test_dvc_commit_workflow_dvc_add_fails(self, mock_print, mock_exists):
        self.mock_subprocess_run.side_effect = [
            MagicMock(stdout="Modified: data/1230", stderr="", returncode=0), # dvc status
            MagicMock(stdout="Changes not staged for commit", stderr="", returncode=0) # git status
        ]
        self.mock_input.side_effect = ["1230", "s", "Test commit message"]
        self.mock_run_command.side_effect = [False, True, True, True, True] # dvc add fallisce

        dvc_manager.dvc_commit_workflow()

        mock_print.assert_any_call("Salvataggio fallito durante 'dvc add'.")
        assert self.mock_run_command.call_count == 1 # Solo dvc add viene chiamato

    @patch('builtins.print')
    def test_dvc_commit_workflow_invalid_commessa(self, mock_print):
        self.mock_input.side_effect = [" "] # Commessa vuota
        dvc_manager.dvc_commit_workflow()
        mock_print.assert_any_call("Nome commessa non valido. Operazione annullata.")
        self.mock_run_command.assert_not_called()

    @patch('builtins.print')
    def test_dvc_commit_workflow_target_path_not_exists(self, mock_print):
        self.mock_input.side_effect = ["1230"]
        dvc_manager.dvc_commit_workflow(_path_exists_func=lambda p: False)
        
        # Verifica che la funzione di print sia stata chiamata con un messaggio di errore
        print_calls = [call[0][0] for call in mock_print.call_args_list]
        assert any(c.startswith("[ERRORE] La cartella della commessa non esiste:") for c in print_calls)
        self.mock_run_command.assert_not_called()
