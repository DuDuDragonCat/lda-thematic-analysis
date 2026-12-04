# 第三方授權聲明（Third-Party Licenses）

本專案（LDA 中文主題模型分析工具）以 **GNU General Public License v3.0（GPL-3.0）** 釋出，全文見 [`LICENSE`](LICENSE)。

本專案依賴下列第三方套件與模型。各套件版權歸原作者所有，並依其各自授權條款使用；其授權均與 GPL-3.0 相容。
預編譯執行檔（macOS `.app` / Windows `.exe`）內含下列「執行期」套件的二進位檔案。各套件完整授權條款請見其原始碼庫或 PyPI 頁面。

版本依 `uv.lock`（v1.2.1）。

## 為何本專案採用 GPL-3.0

本專案使用 [CKIP Transformers](https://github.com/ckiplab/ckip-transformers) 及其中文斷詞／詞性標記模型，兩者皆以 GPL-3.0 授權。依 GPL-3.0 規定，引用並散布 GPL-3.0 元件的衍生作品亦須以 GPL-3.0 釋出。

## CKIP 模型（執行期由使用者自 Hugging Face 下載，未內含於執行檔）

| 模型 | 授權 | 來源 |
|---|---|---|
| ckiplab/bert-base-chinese-ws | GPL-3.0 | https://huggingface.co/ckiplab/bert-base-chinese-ws |
| ckiplab/bert-base-chinese-pos | GPL-3.0 | https://huggingface.co/ckiplab/bert-base-chinese-pos |

## 執行期套件（內含於執行檔）

| 套件 | 版本 | 授權 | 來源 |
|---|---|---|---|
| ckip-transformers | 0.3.4 | GPL-3.0 | https://github.com/ckiplab/ckip-transformers |
| customtkinter | 5.2.2 | MIT | https://github.com/TomSchimansky/CustomTkinter |
| darkdetect | 0.8.0 | BSD-3-Clause | https://github.com/albertosottile/darkdetect |
| tomotopy | 0.14.0 | MIT | https://github.com/bab2min/tomotopy |
| torch (CPU) | 2.10.0 | BSD-3-Clause（含 Apache-2.0、MIT 等元件） | https://github.com/pytorch/pytorch |
| transformers | 5.3.0 | Apache-2.0 | https://github.com/huggingface/transformers |
| tokenizers | 0.22.2 | Apache-2.0 | https://github.com/huggingface/tokenizers |
| safetensors | 0.7.0 | Apache-2.0 | https://github.com/huggingface/safetensors |
| huggingface-hub | 1.7.1 | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| hf-xet | 1.4.2 | Apache-2.0 | https://github.com/huggingface/xet-core |
| numpy | 2.4.3 | BSD-3-Clause（含 0BSD、MIT、Zlib、CC0-1.0 元件） | https://github.com/numpy/numpy |
| scipy | 1.17.1 | BSD-3-Clause | https://github.com/scipy/scipy |
| pandas | 3.0.1 | BSD-3-Clause | https://github.com/pandas-dev/pandas |
| openpyxl | 3.1.5 | MIT | https://foss.heptapod.net/openpyxl/openpyxl |
| et-xmlfile | 2.0.0 | MIT | https://foss.heptapod.net/openpyxl/et_xmlfile |
| matplotlib | 3.10.8 | Matplotlib License（PSF 類） | https://github.com/matplotlib/matplotlib |
| contourpy | 1.3.3 | BSD-3-Clause | https://github.com/contourpy/contourpy |
| cycler | 0.12.1 | BSD-3-Clause | https://github.com/matplotlib/cycler |
| fonttools | 4.62.1 | MIT | https://github.com/fonttools/fonttools |
| kiwisolver | 1.5.0 | BSD-3-Clause | https://github.com/nucleic/kiwi |
| pillow | 12.1.1 | MIT-CMU | https://github.com/python-pillow/Pillow |
| pyparsing | 3.3.2 | MIT | https://github.com/pyparsing/pyparsing |
| mpmath | 1.3.0 | BSD-3-Clause | https://github.com/mpmath/mpmath |
| sympy | 1.14.0 | BSD-3-Clause | https://github.com/sympy/sympy |
| networkx | 3.6.1 | BSD-3-Clause | https://github.com/networkx/networkx |
| tqdm | 4.67.3 | MPL-2.0 AND MIT | https://github.com/tqdm/tqdm |
| regex | 2026.2.28 | Apache-2.0 AND CNRI-Python | https://github.com/mrabarnett/mrab-regex |
| pyyaml | 6.0.3 | MIT | https://github.com/yaml/pyyaml |
| jinja2 | 3.1.6 | BSD-3-Clause | https://github.com/pallets/jinja |
| markupsafe | 3.0.3 | BSD-3-Clause | https://github.com/pallets/markupsafe |
| filelock | 3.25.2 | MIT | https://github.com/tox-dev/filelock |
| fsspec | 2026.2.0 | BSD-3-Clause | https://github.com/fsspec/filesystem_spec |
| packaging | 26.0 | Apache-2.0 OR BSD-2-Clause | https://github.com/pypa/packaging |
| python-dateutil | 2.9.0.post0 | BSD-3-Clause AND Apache-2.0 | https://github.com/dateutil/dateutil |
| six | 1.17.0 | MIT | https://github.com/benjaminp/six |
| tzdata | 2025.3 | Apache-2.0 | https://github.com/python/tzdata |
| typing-extensions | 4.15.0 | PSF-2.0 | https://github.com/python/typing_extensions |
| httpx | 0.28.1 | BSD-3-Clause | https://github.com/encode/httpx |
| httpcore | 1.0.9 | BSD-3-Clause | https://github.com/encode/httpcore |
| h11 | 0.16.0 | MIT | https://github.com/python-hyper/h11 |
| anyio | 4.12.1 | MIT | https://github.com/agronholm/anyio |
| idna | 3.11 | BSD-3-Clause | https://github.com/kjd/idna |
| certifi | 2026.2.25 | MPL-2.0 | https://github.com/certifi/python-certifi |
| typer | 0.24.1 | MIT | https://github.com/fastapi/typer |
| click | 8.3.1 | BSD-3-Clause | https://github.com/pallets/click |
| rich | 14.3.3 | MIT | https://github.com/Textualize/rich |
| markdown-it-py | 4.0.0 | MIT | https://github.com/executablebooks/markdown-it-py |
| mdurl | 0.1.2 | MIT | https://github.com/executablebooks/mdurl |
| pygments | 2.19.2 | BSD-2-Clause | https://github.com/pygments/pygments |
| shellingham | 1.5.4 | ISC | https://github.com/sarugaku/shellingham |
| annotated-doc | 0.0.4 | MIT | https://github.com/fastapi/annotated-doc |
| colorama（Windows） | 0.4.6 | BSD-3-Clause | https://github.com/tartley/colorama |
| Python 直譯器 | 3.12+ | PSF-2.0 | https://www.python.org |

## 建置工具（僅用於打包）

| 套件 | 版本 | 授權 | 說明 |
|---|---|---|---|
| pyinstaller | 6.19.0 | GPL-2.0-or-later，附 bootloader 例外條款 | 執行檔內含其 bootloader；例外條款允許以任意授權散布打包後的程式 |
| pyinstaller-hooks-contrib | 2026.3 | GPL-2.0-or-later / Apache-2.0 | 打包用 hooks |
| altgraph | 0.17.5 | MIT | PyInstaller 相依 |
| macholib（macOS） | 1.16.4 | MIT | PyInstaller 相依 |
| pefile（Windows） | 2024.8.26 | MIT | PyInstaller 相依 |
| pywin32-ctypes（Windows） | 0.2.3 | BSD-3-Clause | PyInstaller 相依 |
| setuptools | 82.0.1 | MIT | 建置相依 |

## 備註

- 預編譯執行檔使用 **CPU 版 PyTorch**，不含 NVIDIA CUDA 函式庫。`uv.lock` 中的 `nvidia-*`、`cuda-*`、`triton` 套件僅在 Linux 平台才會安裝，不會打包進 macOS／Windows 執行檔。
- Apache-2.0 與 GPL-3.0 相容，但與 GPL-2.0 不相容，因此本專案採用 GPL-3.0。
