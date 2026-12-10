# External Windows phone tools

`setup.ps1` provisions scrcpy and ADB into this folder when they are not already available on PATH.

- **scrcpy 5.0.1 x64** is downloaded from the official [Genymobile release](https://github.com/Genymobile/scrcpy/releases/tag/v5.0.1) and SHA-256 verified as `b12a2c4ee8be317422451fc7dcf8ee20a71b5ea7ef9ad73ddd825a25316227a5`.
- **Android Platform-Tools** is downloaded directly from Google's official download endpoint only when ADB is not already available. Setup asks the user to accept Google's Android SDK license first; the package is not redistributed in this repository.

Downloaded executable packages are ignored by Git and stay local to the checkout. The app automatically checks `tools/platform-tools/adb.exe` and `tools/scrcpy/scrcpy.exe` before searching PATH.
