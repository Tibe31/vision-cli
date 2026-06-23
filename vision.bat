@echo off
REM ============================================================================
REM  Vision CLI — single top-level entry point.
REM  Delegates to the engine launcher; all menus and tasks live there.
REM ============================================================================
call "%~dp0engine\scripts\bat\vision.bat" %*
