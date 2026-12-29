# 编译、运行和开发文档

给想自己编译 BAE、或者参与开发的人看。只想用 BAE 的话，回到[首页](../README.md)下载安装包就行。

## 开发文档

- [产品愿景与需求](VISION.md)
- [技术架构](ARCHITECTURE.md)
- [工作流拆分与分支](WORKSTREAMS.md)（每个分支的任务书在 [docs/workstreams/](workstreams/)）
- [给开发 Agent 的规则](../AGENTS.md)

## 准备

- 用 [rustup](https://rustup.rs) 安装 Rust。工具链版本固定在 `rust-toolchain.toml`（Rust 1.100，带 rustfmt、clippy 和 aarch64-apple-darwin / x86_64-pc-windows-msvc 两个目标），第一次运行 `cargo` 时会自动安装。
- macOS 12 及以上：安装 Xcode 命令行工具（`xcode-select --install`）。
- Windows 10 21H2 及以上 / Windows 11（x64）：安装 Visual Studio Build Tools 的「使用 C++ 的桌面开发」（MSVC 和 Windows SDK）。

## 常用命令

```sh
cargo run -p bae                         # 打开界面（工作区默认成员就是 bae，所以 cargo run 也可以）
cargo run -p bae -- --headless           # 不开窗口运行（批处理 / CI）
cargo run -p bae -- gpu-info             # 显卡、后端、特性和限制
cargo run -p bae -- gpu-info --json      # 同上，输出 JSON
cargo run -p bae -- --smoke-test 60      # 渲染 60 帧后退出（冒烟测试）
cargo run -p bae -- --version

cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all

cargo xtask size                         # release 构建 + 体积报告，并对照 tools/size-budget/budget.toml 检查
cargo xtask dist                         # 打包：macOS 生成 ad-hoc 签名的 BAE.app 和 DMG，Windows 生成 zip
cargo xtask bench                        # 性能基准入口（criterion）
```

- `cargo xtask size`：M0 阶段应用本体（strip 后的 release 可执行文件）的预算是 15 MB（按 MiB 计，见 [技术架构](ARCHITECTURE.md) 第 11 节和 `tools/size-budget/budget.toml`），超出就失败。装了 cargo-bloat（`cargo install cargo-bloat`）时会附带按 crate 的体积分解。新增依赖的 PR 要写明这个命令给出的体积变化。
- `cargo xtask dist` 的产物在 `<target 目录>/dist/`。macOS 包组装好后用 ad-hoc 签名（`codesign --sign -`，必须在 macOS 上打包），并用 `codesign --verify --deep --strict` 校验；它没有经过公证，第一次打开要到“系统设置 ▸ 隐私与安全性”里点“仍要打开”。Windows 的 exe 没有签名。安装器、Developer ID 签名和公证以后再做。
- 运行 `cargo xtask help` 查看全部参数。

## 环境变量

| 变量 | 作用 |
|---|---|
| `BAE_LOG` | 日志过滤，例如 `info,bae_gpu=debug`。命令行 `--log` 优先于它；都没设置时再看 `RUST_LOG` |
| `BAE_LOG=info,bae::pace=debug` | 查“播放卡在第几帧”：每个迟到的帧一行（第几帧、时间码、隔了多少毫秒、画了多久、等素材多久、窗口最长多久没刷新），停止播放时一行列出全部间隔 |
| `BAE_HOME` | 把配置、数据、缓存、日志、插件目录都放到这一个目录下（便携模式、测试） |
| `BAE_GPU_BACKEND` | 指定图形后端：`metal`、`dx12` 或 `vulkan`（`vulkan` 需要用 `--features bae-gpu/vulkan` 构建） |
| `BAE_GPU_ADAPTER` | 只用名字里包含这段文字的显卡（不区分大小写）；`software` 表示软件光栅器（WARP 等） |
| `BAE_GPU_POWER` | 显卡偏好：`high`（独显，默认）或 `low`（集显） |
| `BAE_GPU_VALIDATION` | `1` 打开、`0` 关闭图形 API 校验层（Metal 校验层 / D3D12 调试层）；debug 构建默认打开 |
| `BAE_FRAME_MEMORY` | 一帧的图层图最多占多少显存（MiB），超过就分批合成；`off`：从不分批。不设时：显存和系统共用的机器是显存限额的八分之一、最多 512 MiB，独立显卡是限额的八分之一。用来对比速度和排查问题 |
| `BAE_GPU_EDGES` | 图层边上的取样：`load` 逐格读，`filter` 用显卡自己的取样。不设时软件光栅器逐格读，真显卡用自己的取样；这个变量用来在同一台机器上比较两种 |
| `BAE_NATIVE_FLOATING` | `0`：浮动面板画在主窗口里（macOS 默认是独立的系统窗口，出问题时用它退回）；`1`：在 Windows 上试用独立的系统窗口（还没在实机上验证）。见 [崩溃修复与安全模式](user/crash-recovery.md#浮动面板窗口出问题时) |

## 日志和崩溃报告

每次运行在用户日志目录里写一个 `bae-<UTC 时间>-<进程号>.log`，崩溃报告在它下面的崩溃目录：

- macOS：`~/Library/Logs/BAE/`，崩溃报告在 `~/Library/Logs/BAE/Crashes/`
- Windows：`%LOCALAPPDATA%\BAE\Logs\`，崩溃报告在 `%LOCALAPPDATA%\BAE\Logs\Crashes\`
- 设置了 `BAE_HOME` 时：`<BAE_HOME>/logs/` 和 `<BAE_HOME>/logs/crashes/`

完整的目录表（配置、缓存、插件目录等）见 `crates/bae-platform/src/dirs.rs`。

## 构建配置

- debug 构建里所有第三方依赖按 `opt-level = 2` 优化（根 `Cargo.toml` 的 `[profile.dev.package."*"]`），工作区自己的 crate 不优化、带行号信息。第一次构建慢一些，但 wgpu / egui / vello 在 debug 下也够流畅，日常开发用 debug 构建即可。
- release 构建用 fat LTO、`codegen-units = 1` 并去掉符号，构建时间较长，主要给 `cargo xtask size` / `dist` 和性能测试用。

## 开发约定

以下为日常开发必须遵守的核心约定，完整规则见 [AGENTS.md](../AGENTS.md) 与 [技术架构](ARCHITECTURE.md)：

- **命令与分层隔离**：所有对工程数据的修改都必须通过 `bae-model` 的 Command，不要在界面或其他 crate 里直接修改状态。命令只能定义在不依赖界面和 GPU 的 crate 里，界面 crate 只调用命令；`bae-model`、`bae-anim`、`bae-sync` 及各领域命令 crate 不得依赖 GPU、窗口或平台 API。
- **语言与国际化**：代码、标识符、代码注释使用英文；面向用户的文档使用中文。界面文字走 `bae-i18n`，中英文都要提供，中文术语统一参考 [术语表](glossary.md)。
- **依赖、体积与合规**：
  - 新增依赖前先确认是否已有同类库；不得打包 Chromium/CEF、Node.js、Qt、静态链接的 FFmpeg、OpenColorIO、OpenUSD 等大型运行时（CEP 扩展面板仅复用系统 WebView，不打包）。
  - 涉及依赖变更时运行 `cargo xtask size`，在 PR 中写明 release 体积变化（单个 PR 增幅超过 0.3 MiB 时需说明理由和已做的去浪费措施）。
  - 不复制 Adobe 的图标、图片、示例工程、SDK 代码或头文件（唯一例外是 Apache-2.0 开源的 Spectrum 1 图标，仅通过 `tools/icons/fetch_spectrum.py` 获取）。
  - 不提交大于 1 MB 的二进制文件，测试素材尽量用脚本生成。
- **分支、提交与测试**：
  - 提交信息格式：`<领域>: <做了什么>`（例如 `render: add track matte pass`）；提交时显式写出文件名，不使用 `git add -A`。
  - 首次克隆需安装推送前隐私与体积检查钩子：
    ```sh
    cp tools/git/pre-push tools/git/prepush-check.sh "$(git rev-parse --git-common-dir)/hooks/"
    ```
  - 提交前运行 `cargo fmt`、改到的 crate 的 `cargo clippy -p <crate> --all-targets -- -D warnings`，以及对应功能的定向测试（`cargo test -p <crate> --test <文件>` 或 `cargo test -p <crate> <名字>`）。平时不跑全量测试，全量测试只在阶段节点安排。
  - 多个 Git worktree 不要共用同一个编译目录：每个工作树使用各自的 `target/`，或在仓库外的 cargo 配置中设置 `build.build-dir = "{workspace-root}/target"`。

## 相关文档

- [依赖版本规范](spec/dependencies.md)：每个依赖为什么是这个版本、开了哪些 feature、怎么升级，以及「只有一个 wgpu」的约束。
- [应用外壳](spec/app-shell.md)：`apps/bae` 的启动流程、窗口和事件循环、模块注册。
