Aby utworzyć i uruchomić venv w windowsie:

```
python -m venv .venv
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements.txt
```
