# PocketNPU Windows x64 SDK

Extract the archive. For Python 3.10 or later, open PowerShell in the SDK directory.

```powershell
python -c "from pocketnpu import PocketNPU; print(PocketNPU().version())"
```

C clients can use `include/pocketnpu.h` and the included MinGW import library, or load the DLL dynamically. Keep the DLL beside the caller. The SDK has no chat app or GGUF language model.
