# Encrypted archive · 2026-12-17

此分支只用于加密文件交付。解密密码单独传递，请勿在仓库、议题或评论区发布。

## 在 Windows 上解压

1. 用本分支的 Code → Download ZIP 下载整个分支，先将 GitHub 下载的外层 ZIP 完整解压到短路径。
2. 确认 parts 目录中的 Archive.zip.001 至 Archive.zip.076 位于同一目录。在 7-Zip 中打开第一卷 Archive.zip.001 并解压，按提示输入密码。其余分卷会自动读取。
3. 若第一步解开分卷只得到 Archive.zip，再用 7-Zip 打开它。将解密得到的 A.zip、B.zip 分别解压到同一目录，合并同名文件夹。

如果系统自带的解压器不支持 AES，请用 7-Zip。不要分别解压 76 个分卷。若单个分卷损坏，可单独取回该卷，按 SHA256SUMS.txt 核对。

## 校验

将所有分卷按编号以二进制方式顺序拼接，所得 Archive.zip 长度应为 922577632 字节。

|文件|SHA-256|
|---|---|
|Archive.zip|988dd53ea542523689488b4a5e4d60aa66fd3e8cfc6108b6f6e6c855c919353c|
|A.zip|d3f0ffc3bb6e7e0cf9fc51dcb5fca967dfd244b8fc42b75397d2a919b222641c|
|B.zip|209ce8b9bdb1e4508e459cfa2f4fae07eac68d3aa6bc8b874a319dbaab387ac4|
