; LiveWall Studio as an installer for one person: no administrator, nothing outside its own folder but the shortcuts.
;   iscc packaging\windows\studio.iss /DFrom=C:\built\folder /DVersion=0.9.0 /O.
#ifndef Version
  #define Version "0.9.0"
#endif
[Setup]
AppId={{6B0B7C0E-2F0C-4F0E-9C55-6E6C3E1A7D21}
AppName=LiveWall Studio
AppVersion={#Version}
AppVerName=LiveWall Studio {#Version}
AppPublisher=Nguyễn Văn Sơn
VersionInfoVersion={#Version}
DefaultDirName={localappdata}\Programs\LiveWall Studio
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableWelcomePage=no
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
Compression=lzma2/max
SolidCompression=yes
OutputBaseFilename=LiveWall-Studio-{#Version}-Setup
SetupIconFile={#From}\studio.ico
UninstallDisplayIcon={app}\studio.ico
WizardStyle=modern
CloseApplications=yes
; livewall/studio/product.py, first(): while the program is open it is neither replaced nor removed
AppMutex=LiveWallStudioIsOpen
[Files]
Source: "{#From}\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion
[InstallDelete]
; livewall/studio/product.py, crashed(): after a new driver an installation tries the graphics card again
Type: files; Name: "{localappdata}\livewall\studio\opengl-*.txt"
; an older version: no file of it may stay between the new ones
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\livewall"
Type: filesandordirs; Name: "{app}\tools"
Type: filesandordirs; Name: "{app}\scripts"
[UninstallDelete]
Type: files; Name: "{localappdata}\livewall\studio\opengl-*.txt"
Type: filesandordirs; Name: "{localappdata}\livewall\studio\logs"
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\livewall"
Type: filesandordirs; Name: "{app}\tools"
[Icons]
Name: "{userprograms}\LiveWall Studio"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m livewall studio --start"; WorkingDir: "{app}"; IconFilename: "{app}\studio.ico"
Name: "{userdesktop}\LiveWall Studio"; Filename: "{app}\python\pythonw.exe"; Parameters: "-m livewall studio --start"; WorkingDir: "{app}"; IconFilename: "{app}\studio.ico"
[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: "-m livewall studio --start"; WorkingDir: "{app}"; Description: "Mở LiveWall Studio"; Flags: nowait postinstall skipifsilent
[Messages]
SetupAppTitle=Cài đặt
SetupWindowTitle=Cài đặt %1
UninstallAppTitle=Gỡ cài đặt
UninstallAppFullTitle=Gỡ %1
WelcomeLabel1=LiveWall Studio
WelcomeLabel2=Chương trình này cài [name/ver] cho riêng tài khoản của bạn trên máy này. Không cần quyền quản trị, không cần mạng.%n%nBấm Tiếp tục.
ButtonNext=&Tiếp tục
ButtonBack=&Quay lại
ButtonCancel=Hủy
ButtonInstall=&Cài đặt
ButtonFinish=&Xong
ButtonYes=&Có
ButtonNo=&Không
WizardReady=Sẵn sàng cài
ReadyLabel1=Sẵn sàng cài [name] lên máy này.
ReadyLabel2b=Bấm Cài đặt để bắt đầu.
WizardInstalling=Đang cài
InstallingLabel=Đợi một chút, [name] đang được cài.
StatusExtractFiles=Đang chép tệp...
StatusCreateIcons=Đang tạo lối tắt...
StatusSavingUninstall=Đang lưu thông tin để gỡ sau này...
StatusRunProgram=Đang hoàn tất...
FinishedHeadingLabel=Đã cài xong
FinishedLabelNoIcons=[name] đã được cài.
FinishedLabel=[name] đã được cài. Mở bằng biểu tượng LiveWall Studio trên màn hình nền.
ClickFinish=Bấm Xong để đóng.
ExitSetupTitle=Dừng cài đặt
ExitSetupMessage=Chưa cài xong. Dừng ở đây?
ConfirmUninstall=Gỡ %1? Các tệp kết quả trong thư mục Documents được giữ lại.
SetupAppRunningError=%1 đang mở.%n%nĐóng chương trình đó, rồi bấm OK để cài tiếp, hoặc Cancel để dừng.
UninstallAppRunningError=%1 đang mở.%n%nĐóng chương trình đó, rồi bấm OK để gỡ tiếp, hoặc Cancel để dừng.
UninstalledAll=%1 đã được gỡ.
StatusUninstalling=Đang gỡ %1...
