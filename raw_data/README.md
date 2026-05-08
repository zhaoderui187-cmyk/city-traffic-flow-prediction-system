# 数据集准备说明

本目录用于存放 LibCity 原子文件格式的数据集。仓库默认主线使用 `PEMSD4`。

## 为什么仓库里没有直接放完整数据集

完整 `PEMSD4.dyna` 文件约 299 MB，超过 GitHub 普通仓库单文件 100 MB 的限制，因此不随代码仓库提交。`.gitignore` 会继续排除 `raw_data` 下的真实数据文件，只保留本说明文件。

## 下载地址

请从 LibCity 官方数据集入口下载 `PEMSD4`：

- Google Drive: https://drive.google.com/drive/folders/1g5v2Gq1tkOq8XO0HDCZ9nOTtRpB6-gPe?usp=sharing
- 百度网盘: https://pan.baidu.com/s/1qEfcXBO-QwZfiT0G3IYMpQ ，提取码：`1231`

## 放置位置

下载并解压后，目录应为：

```text
raw_data/
  PEMSD4/
    config.json
    PEMSD4.dyna
    PEMSD4.geo
    PEMSD4.rel
```

注意：

- 目录名必须是 `PEMSD4`。
- 文件名必须保持 `PEMSD4.dyna`、`PEMSD4.geo`、`PEMSD4.rel`、`config.json`。
- 不要把数据文件提交到 GitHub；本项目只提交代码、配置说明和小型资源。

## 本地检查

Windows PowerShell:

```powershell
Get-ChildItem .\raw_data\PEMSD4
```

应能看到：

```text
config.json
PEMSD4.dyna
PEMSD4.geo
PEMSD4.rel
```

如果启动预测接口时报 `No such file`、`raw_data` 缺失、`PEMSD4` 找不到，通常就是数据集没有放到上述位置。
