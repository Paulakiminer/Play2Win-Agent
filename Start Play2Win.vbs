Option Explicit

Dim fso, shell, root, python, mainModule, command
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
root = fso.GetParentFolderName(WScript.ScriptFullName)
python = fso.BuildPath(root, ".venv\Scripts\pythonw.exe")
mainModule = fso.BuildPath(root, "play2win\application.py")

If Not fso.FileExists(mainModule) Then
    MsgBox "Play2Win could not be found beside this launcher." & vbCrLf & _
           "Move this file back into the Play2Win project folder.", vbCritical, "Play2Win"
    WScript.Quit 1
End If

If Not fso.FileExists(python) Then
    MsgBox "The project's Python environment is missing." & vbCrLf & _
           "Follow the one-time setup steps in START_HERE.md, then click this launcher again.", vbCritical, "Play2Win"
    WScript.Quit 1
End If

shell.CurrentDirectory = root
command = """" & python & """ -m play2win.application --mode dashboard"
On Error Resume Next
shell.Run command, 0, False
If Err.Number <> 0 Then
    MsgBox "Play2Win could not be started:" & vbCrLf & Err.Description, vbCritical, "Play2Win"
    WScript.Quit 1
End If
On Error GoTo 0
