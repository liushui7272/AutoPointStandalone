# 功能边界与源文件白名单

本独立版只实现自动布点。整合包中其他功能不进入本项目。

## 手写应用代码

- `src/Program.cs`：独立桌面程序入口。
- `src/MainForm.cs`：拖放/选择 `.cmo3`、启动布点、显示结果。

## 从布点引擎提取的代码

- `engine/app/rework_rings.py`：自动布点主流程与工程写回调用。
- `engine/app/scan_missing.py`：扫描仍为默认四点矩形网格的图层。
- `engine/app/rings_only.py`：网格布点算法。
- `engine/app/caff.py`：`.cmo3` CAFF 容器读取。
- `engine/app/cmo3_project.py`：ArtMesh 数据读取。
- `engine/app/mesh_coverage.py`：布点结果覆盖检查。
- `engine/app/xmlpatch.py`：保持工程 XML 其余内容不变的局部更新。
- `engine/app/writeback.py`：更新网格并重新打包 `.cmo3`。

`engine/.pylibs` 仅包含上述代码运行所需的 Python 数值/图像依赖；`engine/python` 仅包含嵌入式 Python 运行时。没有复制整合包 Java 源码、入口、菜单或其他工具模块。

## 输出保护

程序采用新文件输出，文件名为 `<原文件名>_布点.cmo3`；同名文件已存在时自动递增编号。布点先写临时文件，成功后再移动为最终文件名。

## Live2D 代码边界

未复制或打包 Live2D Cubism Editor、Cubism SDK、Cubism Core 的源码或二进制。`caff.py`、`cmo3_project.py`、`xmlpatch.py`、`writeback.py` 是本项目用来处理 `.cmo3` 文件的代码。公开源码会让读者看到本工具使用的部分文件结构、网格更新逻辑和自动布点算法，不会提供 Live2D 编辑器源码。

