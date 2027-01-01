<!-- markdownlint-disable MD033 MD041 -->

<div align="center">
    <img src="assets/logo.png" alt="StellaSora-Auto-Helper" width="200" />
    <h1>MaaStellaSora</h1>
    <p>星塔助手（MaaStellaSora）提供自动签到、清理日常等功能，由 MaaFramework 强力驱动</p>
    <p><strong>简体中文</strong> | <a href="docs/ko_kr/한국_서버_사용_안내.md">한국어</a></p>
</div>

## 交流与反馈

使用问题可通过 [Issues](https://github.com/MaaStellaSora/MaaStellaSora/issues) 或 QQ 交流群反馈。

- 用户交流群：**1063132902**（入群密码：**星塔旅人**）
- 开发交流群：**985406858**

## 功能

- [x] 登录游戏并签到
- [x] 清理活动
- [x] 赠礼
- [x] 五次邀约
- [x] 领取&发送好友干劲
- [x] 领取委托并重新派遣
- [x] 领取任务
- [x] 领取基金奖励
- [x] 自动爬塔
- [x] 自动进行指定关卡
- [x] 真格挑战
- [x] 猎影合围
- [x] 魔王之塔
- [x] 灾变防线（官服前台限定测试版）
- [x] 多语言支持

> **灾变防线需要在「桌面端（前台）」控制器下运行**：运行前先在控制器里选中它；目前只支持简体中文服务器 Windows 版与 1280×720 分辨率；运行期间请保持游戏窗口在前台（会接管真实键盘，鼠标不受影响），切到后台可能导致键盘被接管。

## 安装与使用

### 桌面端（Windows/Linux/macOS）  / 安卓模拟器
> 星塔助手桌面端目前只对比例为16:9的游戏客户端提供支持，如果你的游戏客户端比例不为16:9请自行寻找改分辨率方法或是使用模拟器

1. 前往 [GitHub Releases](https://github.com/MaaStellaSora/MaaStellaSora/releases) 下载对应系统的压缩包。
2. 当前构建与发行基于 **MFAAvalonia**：下载 `MaaStellaSora-{系统}-{架构}-vX.Y.Z.zip`（Windows）或对应的 `.tar.gz`（Linux/macOS），支持现有全部发布平台及自动更新。MXU 构建暂时停用，历史版本的可用包以对应 Release 为准。
3. 将压缩包完整解压到独立目录，运行包内的 `MaaStellaSora` 主程序（Windows 为 `MaaStellaSora.exe`，Linux/macOS 为 `MaaStellaSora`）。
4. 使用 ADB 操控模拟器时可直接启动 `MaaStellaSora`；如果需要操控 Windows 版《星塔旅人》，请使用管理员权限运行它。

### 安卓端（手机/平板）
> 安卓端目前只构建手机与平板用户使用的arm64-v8a架构版本，如果你是使用安卓模拟器，请使用上面的**桌面端**版本
1. 前往 [GitHub Releases](https://github.com/MaaStellaSora/MaaStellaSora/releases) 下载 `MaaStellaSora-android-arm64-v8a-vX.Y.Z.apk`。
2. 安卓端构建与发行使用 **MaaFwApp**，暂时只支持通过GitHub更新。
3. 下载后，直接打开安装，即可使用。
4. 使用前，需要先根据提示，使用内置的**Shizuku**权限管理工具获取权限，然后授权MaaStellaSora才能正常使用。
5. 注意：任何调整手机屏幕颜色的功能（包括但不限于护眼模式、省电模式、特殊色彩模式等）都会影响到识别精度，从而出现问题，请在使用时关闭这些功能。

## 参与开发或贡献

请查阅 [参与贡献指南](docs/CONTRIBUTING.md)：反馈问题请参考 [调试截图与日志提取](docs/CONTRIBUTING.md#调试截图与日志提取)，提交修改请参考 [提交 Pull Request (PR)](docs/CONTRIBUTING.md#提交-pull-request-pr) 了解审查标准与提交说明。

参考文档：[项目结构](docs/zh_cn/项目结构.md) · [Pipeline 编写规范](docs/zh_cn/Pipeline编写规范.md) · [Custom 函数编写规范](docs/zh_cn/custom函数编写规范.md) · [AI 工具入口](AGENTS.md)

## 鸣谢

本项目由 **[MaaFramework](https://github.com/MaaXYZ/MaaFramework)** 强力驱动！

本项目部分功能使用 **[MaaPipelineEditor](https://github.com/kqcoxn/MaaPipelineEditor)** 进行辅助编辑

感谢以下开发者对本项目作出的贡献:

[![Contributors](https://contrib.rocks/image?repo=SodaCodeSave/StellaSora-Auto-Helper&max=1000)](https://github.com/SodaCodeSave/StellaSora-Auto-Helper/graphs/contributors)

## 相关项目

- **[MaaFramework](https://github.com/MaaXYZ/MaaFramework)** 基于图像识别的自动化黑盒测试框架
- **[MFAAvalonia](https://github.com/MaaXYZ/MFAAvalonia)** 基于 Avalonia 的通用 GUI，由 MaaFramework 强力驱动
- **[MXU](https://github.com/MistEO/MXU)** 基于 Web 技术的 MaaFramework 通用 GUI
- **[MaaFwApp](https://github.com/Aliothmoon/MaaFwApp)** 基于 Android 的 MaaFramework 通用 GUI
- **[MaaPipelineEditor](https://github.com/kqcoxn/MaaPipelineEditor)** 可视化阅读与构建 Pipeline，功能完备，极致轻量跨平台，提供渐进式本地功能扩展，无缝兼容新旧项目

## 免责声明

1. **用途声明**：本项目（MaaStellaSora）仅用于个人学习交流图像识别与自动化测试技术，属于非营利性的开源学习工具，请勿将本项目用于商业盈利或任何非法用途。
2. **版权归属**：本项目所涉及的游戏画面、文本、图标及相关素材的著作权均归游戏开发商与运营商所有。本项目为第三方开源项目，与《星塔旅人》官方运营团队没有任何关联。
3. **风险自担**：请合理使用辅助工具，并遵守游戏《用户服务协议》与相关法律法规。由于使用本项目所可能导致的任何风险（包括但不限于账号异常、游戏封禁、数据异常或设备问题等），均需由使用者自行评估并承担，本项目开发者及贡献者不承担任何形式的法律责任。
4. **完全免费**：本项目在 GitHub 完全免费开源。若您未被告知以上内容并付费获取了本项目或其衍生修改版本，请立即申请退款并向我们反馈。
