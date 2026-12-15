# ZeroInfer 本地工作台

这是 ZeroInfer 的本地 Windows GUI，调用同一套 CLI 与规则生成算法。当前界面支持 JSONL/CSV 导入、字段预览、老师预标注草稿、分页人工复核、可行性检查、规则训练、独立测试评估、规则审查、单条试跑和规则包导出。

## 使用流程

0. 先配置模型（不预填）：把 `zeroinfer.env.example` 复制为 `zeroinfer.env` 填模型名 / 兼容地址 / API Key 后启动；或在标题页展开「自定义模型地址与 API Key」手动填写。
1. 在“数据与标注”选择 CSV 或 JSONL，检查文本/标签字段。
2. 无标签时填写类别，生成老师建议，并逐条复核；未确认样本不能训练。
3. 在“检查与训练”运行 `check`，再训练规则。Path C 默认关闭，确认需要时再勾选。
4. 在“评估与规则”选择独立测试集，查看覆盖率、直出准确率、回退老师结果和类别差异。
5. 审查规则并导出规则包。

API Key 只在应用运行期间保存在内存/子进程环境中，不写入配置文件。CSV 会转换到临时目录供 CLI 使用。程序默认本地处理数据，但老师模型配置为远程服务时，预标注文本会发送到该服务。

## 开发运行

```powershell
\.venv\Scripts\python.exe .\zeroinfer_app.py
```

## 打包 Windows EXE

在项目根目录运行（把输出目录改成你希望保存 exe 的位置）：

```powershell
$publishDir = "C:\Users\<用户名>\Downloads"
.\build_windows.ps1 -OutputDir $publishDir
```

构建依赖安装在项目 `.venv` 中；用户发布文件为单文件 `ZeroInfer.exe`。
