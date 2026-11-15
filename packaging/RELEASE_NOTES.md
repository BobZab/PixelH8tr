## PixelH8tr for Windows

Standalone pixel-art texture filter for glTF/GLB models and images (Blockbench → PixelH8tr → Godot). No Python install needed.

### Install
1. Download **`PixelH8tr-<version>-windows.zip`** below.
2. Unzip it anywhere (keep the folder together — the exe needs the `_internal` folder next to it).
3. Run **`PixelH8tr.exe`**.

### Is it safe?
- This exe is **built automatically by GitHub Actions from the public source code in this repository** — see the *Build & Release* workflow run for this tag. Nothing is added by hand.
- Check your download against **`SHA256SUMS.txt`**: in PowerShell run `Get-FileHash .\PixelH8tr-<version>-windows.zip` and compare the hash.
- It is a normal folder build (not a self-extracting single exe) and is not packed/compressed, which avoids most antivirus false positives.
- The app is not code-signed yet, so Windows SmartScreen may say *"Windows protected your PC"* the first time. Click **More info → Run anyway**. If you prefer, you can run it from source instead (see the README).

### Workflow tips
- Export from Blockbench as **binary .glb** with embedded textures, open it here, then *Save Output* (Ctrl+S).
- In Godot, set the .glb's embedded image handling to **Embed as Uncompressed** for exact palette colors.
