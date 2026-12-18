# PocketNPU engine CLI

Extract the archive before running it. On Windows, open PowerShell in the extracted directory.

```powershell
.\pocketnpu.exe version
.\pocketnpu.exe run --self-test --max-tokens 8
.\pocketnpu.exe run --model "model.gguf" --prompt "Hello" --max-tokens 32
```

On ARM64 Android, copy the executable to a directory where execution is allowed, such as your Termux home. Run `chmod +x pocketnpu` and substitute `./pocketnpu` in these commands. Supply a local GGUF file for real inference.
