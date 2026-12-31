# rime-lm-data

[![License: BSD-3-Clause](https://img.shields.io/badge/License-BSD--3--Clause-lightgrey.svg)](./LICENSE)

**rime-lm-data** 是 [`rime-lm`](https://github.com/imfuxiao/rime-lm) 语言模型插件的数据发布仓库，提供预构建的语言模型数据文件 `lm.bin`。

- **GitHub 仓库**：[`imfuxiao/rime-lm-data`](https://github.com/imfuxiao/rime-lm-data)（[Releases](https://github.com/imfuxiao/rime-lm-data/releases)）
- **CNB 国内镜像**：[`cnb.cool/ihsiao/rime-lm-data`](https://cnb.cool/ihsiao/rime-lm-data)（[国内高速 Releases](https://cnb.cool/ihsiao/rime-lm-data/-/releases)）
- **配套引擎插件**：[`imfuxiao/rime-lm`](https://github.com/imfuxiao/rime-lm) / [`cnb.cool/ihsiao/rime-lm`](https://cnb.cool/ihsiao/rime-lm)

---

## 下载 `lm.bin`

模型默认不内置于客户端安装包中，用户或输入法前端可直接下载最新发布的 `lm.bin`：

| 下载源 | 适用网络 | 直接下载链接 |
| :--- | :--- | :--- |
| **CNB Release（推荐国内用户，始终最新）** | 中国大陆高速直连 | [`https://cnb.cool/ihsiao/rime-lm-data/-/releases/latest/download/lm.bin`](https://cnb.cool/ihsiao/rime-lm-data/-/releases/latest/download/lm.bin) |
| **CNB Release（固定版本）** | 中国大陆高速直连 | [`https://cnb.cool/ihsiao/rime-lm-data/-/releases/download/v3.0.0/lm.bin`](https://cnb.cool/ihsiao/rime-lm-data/-/releases/download/v3.0.0/lm.bin) |
| **GitHub Release（始终最新）** | 全球 CDN | [`https://github.com/imfuxiao/rime-lm-data/releases/latest/download/lm.bin`](https://github.com/imfuxiao/rime-lm-data/releases/latest/download/lm.bin) |
| **GitHub Release（固定版本）** | 全球 CDN | [`https://github.com/imfuxiao/rime-lm-data/releases/download/v3.0.0/lm.bin`](https://github.com/imfuxiao/rime-lm-data/releases/download/v3.0.0/lm.bin) |

每个 Release 同时附带：
- `lm.bin`：预构建语言模型数据文件
- `lm.bin.sha256`：SHA-256 校验文件（可通过 `shasum -a 256 -c lm.bin.sha256` 校验完整性）
- `lm-manifest.json`：供客户端自动更新与完整性校验读取的 JSON 元信息（含文件大小、校验值与双源下载地址）

---

## 安装与替换方法

1. 下载 `lm.bin` 并放入 Rime 共享数据目录 **`RimeSharedSupport/lm.bin`**（或用户配置目录）；
   - **元书输入法（Hamster3）**：放入 `RimeSharedSupport/lm.bin` 后执行「重新部署」，部署时会自动同步至键盘扩展共享目录。
   - **鼠须管（Squirrel）/ 小狼毫（Weasel）/ Fcitx5-Android / Trime**：放入 Rime 用户目录或共享目录，在配置中启用 `lm/enabled: true` 并重新部署。
2. 详细配置说明请参考 [`rime-lm` 文档](https://github.com/imfuxiao/rime-lm#yaml-配置方式)。
