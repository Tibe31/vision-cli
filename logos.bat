@echo off
REM ============================================================================
REM  Logos — single top-level entry point.
REM  Delegates to the engine launcher; all menus and tasks live there.
REM ============================================================================
call "%~dp0engine\scripts\bat\logos.bat" %*
