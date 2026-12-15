# 自动布点（独立版）

仅用于对 Live2D Cubism `.cmo3` 工程执行自动布点。程序支持拖放或选择工程文件，并在源文件所在目录生成新的 `*_布点.cmo3`；不会覆盖源文件。

本项目只包含自动布点界面、可调布点参数、自动布点算法、CAFF/Cubism 工程读取与保存所需代码，以及 Python、NumPy、SciPy、Pillow 运行依赖。界面提供普通图层内部/圈密度、固定外圈/内圈距离、线稿自适应参数、封闭线稿识别及识别阈值。它不包含妙妙工具的菜单入口、内存工具、循环偏移、自动飘动、骨骼或其他功能。

参数定义、操作步骤和扫描说明见 [使用说明.md](使用说明.md)。

## 构建

在 Windows 上安装 .NET 8 SDK 后执行下列命令，生成包含 .NET 运行时的 EXE：

```powershell
dotnet publish .\AutoPointStandalone.csproj -c Release -r win-x64 --self-contained true
```

发布目录需要与 `engine` 目录一起分发。`engine` 内的 Python 运行时为嵌入式运行时；程序不要求用户另装 Python。若需要单文件发布，可后续将引擎目录作为随附资源解包，避免大体积数值库重复展开。

算法依赖随项目提供的 Python 运行时、NumPy、SciPy 和 Pillow。对应许可证与版权信息见 `THIRD_PARTY_NOTICES.md` 及各依赖目录内保留的原始许可证文件。
## 使用方法
在文件中双击自动布点.exe后将未布点的.cmo3文件放入工具中，先点击自动扫描，这一步会检测你的文件中有哪几种类型的图层，再弹出的窗口中全新，然后关闭该窗口点击开始布点。等待大约1-2分钟后会弹出完成提示框。

<img width="801" height="920" alt="image" src="https://github.com/user-attachments/assets/2a1dd0e1-00bb-4922-8a25-c1c610bbbd2b" />

<img width="1254" height="804" alt="image" src="https://github.com/user-attachments/assets/8cc9caac-46d6-42bc-b682-97856a3133d7" />


## Live2D 源码与格式边界

本项目不包含 Live2D Cubism Editor、Cubism SDK 或 Cubism Core 的源代码和二进制文件。项目自带的 CAFF/`.cmo3` 处理代码是本项目的读写实现，用于读取工程数据并更新网格；它会公开本工具实际用到的部分 `.cmo3` 结构和写回方法。开源版本也会公开自动布点算法本身。请不要把该格式读写代码误称为 Live2D 官方源码或 SDK。



## 许可证

本项目自有代码按 GPL-3.0-only 发布，完整文本见 [LICENSE](LICENSE)。随附的 CPython、NumPy、SciPy、Pillow 和 typing_extensions 运行组件保留各自许可证及版权声明，清单见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)；GPL-3.0 不替代这些第三方许可证。
