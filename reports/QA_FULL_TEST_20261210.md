# Seed / Taiji 全量测试与安全审计报告（2026-12-10）

> 执行者：DSH Agent（root=lead + 7 个并行子代理）
> 代码基线：`main` @ `64d692624`（2026-12-08）**+ 工作树中未提交的在飞 v5/v6 改动**（3 M + 9 ??）
> 机器：Windows / 24 逻辑核 / 无 GPU / 系统 Python 3.12.10 / torch 2.13.0+cpu / pytest 9.1.1
> **前置事实：本机正在运行 v6 训练进程（PID 10440，`distill_v5_to_v6_stage1 --resume`，BelowNormal，本报告结束时 step≈63.4k）**。全部测试都在与其共享 CPU 的前提下完成；发现资源争抢后改为「线程钉扎 + Idle 优先级 + 串行/少量并行」。
> 产物根目录：`.seed_test_tmp/qa_20261210/`（日志、junit、复现脚本、各专项报告、本报告副本）

---

## 0. 结论摘要

1. **⚠ 已修正的判断：R2 归档误伤不是 CI 阻断项，而是「开发机环境阻断项」**。初判曾认为它会中止 CI 全量回归；在独立 worktree（干净检出）复核后确认：**干净检出 `pytest tests --collect-only` = 6301 项 / 0 收集错误**，CI 不受影响。它只在「本机 `reports/` 里仍留有未跟踪的 v1.2/v1.3 预算修订件」时触发——此时导入期会去强校验已被 `5ddda87ff` 归档的 contract，于是 19 个 `test_r2_*` 模块导入失败、整轮收集中止（本机实测 `6068 collected, 19 errors`）。**已修复**（见 §8）：读取回退到 `reports/archive/**`，本机 `6301 collected, 0 errors`。
2. **产品主推的 Workbench / MCP / 工具执行面在真实启动后开箱即 503**，且错误被认证中间件伪装成 `Authentication service unavailable`（已独立复现 3/3 端点 + 服务端 traceback）。**已修复**：恢复后归一整 dynamics 读出 + 中间件不再吞路由异常（见 §8）。
3. **认证中间件把“所有路由异常”吞成 503**：`api/app.py:94` 的 `return await self.app(...)` 位于 `try` 内（auth 未启用时）→ 任何路由异常都被改写为认证故障，监控与排障被系统性误导。**已修复**（见 §8）。
4. **未鉴权路径穿越写**：`POST /api/chat/sessions` 用请求体 `id` 直接拼 `user_data/chat_history/<id>.json`（`api/routes_chat.py:615-617`，同文件其它端点有 `_safe_session_id` 却没用）。已复现文件逃逸；安全专项进一步证明可覆盖 `data/app_settings.json` 关掉认证。**已修复**（见 §8）。
5. **不安全反序列化面仍在**：taiji/ 下 15+ 处 `weights_only=False`（含在飞 `event_graph_v6.py:3965`）+ `seed/surface_gate.py:75` 直接 `pickle.loads(lzma…)`。
6. **在飞 v6 训练代码有 3 个“打死/污染 live 训练”的坑**：外部读 checkpoint 会让写端 `os.replace` 抛 `PermissionError`（Windows 实测）且未捕获；`--resume` 缺失时静默 fresh start 并覆盖 `best_v6.pt`；`run_local_v6_stage1.ps1` 默认即训练、无锁 → 可双实例同写。
7. **N36 交付 bundle 的 `build` 不可重复执行**：二次 build 抛 `IndexError`，且失败前已多提交一个 session。**已修复**：build 改为一次性，二次 build 明确拒绝（见 §8）。
8. **模块级基础面健康**：548 个包内模块全量导入 0 失败；`ruff` 全绿；`mypy seed taiji` 0 错误（345 文件）；9 个 CI 原生验证门全部 pass；README `Seed()` 兼容路径与 v4 backbone 加载/存档/续态全通。
9. **测试面本身是健康的**：主分片合计 **6086 项**（root 912 / platform 244 / native 4930），红 105 项；**除 P0-1 的 R2 归档误伤外，其余红项全部可归因为「CI deselect 已登记的布局迁移债 / 本机工作树残留 / 本机环境差异 / 测试脚手架（runner）缺陷」**；在飞 v5/v6 改动未造成任何一条失败。
10. **训练并发有可测代价**：4 分片并行期 `bps` 18.7k→16.7k（-12%），改线程钉扎后稳定在 ~16.4k；本轮结束时 15.9k（-15%），测试停止后应回升到基线——**训练期间跑测试必须限线程/降优先级，且绝不能 torch.load 训练目录**。

---

## 1. 测试执行矩阵与计数

### 1.1 静态门禁（CI 同口径，本地实跑）

| 门禁 | 命令 | 结果 |
|---|---|---|
| ruff | `python -m ruff check .` | **PASS**（0 error） |
| black | `python -m black --check .` | **FAIL** — 8 个文件 would reformat，**全部是在飞 v6**；HEAD 已跟踪文件全绿 |
| mypy 核心棘轮 | `python -m mypy --follow-imports=silent seed taiji` | **PASS** — `Success: no issues found in 345 source files` |
| 冻结标记 vs 格式化器 | `audit_frozen_marker_formatter_conflict.py --no-write` | **PASS** — 12 markers（11 ok / 1 fragile_but_excluded） |
| deselect 守卫 | `verify_ci_deselect_list.py` | **exit 0** — 149 条、MISS 0、NOFILE 0、**UNCOLLECTABLE 11（全部 R2）** |
| 报告运行条件 | `check_report_run_conditions.py --check` | **PASS** — scanned 5215、new_violations 0、stale 0 |
| 依赖 CVE | `pip-audit --desc` | **未执行**（无网络；CI 该步 advisory） |

### 1.2 模块级导入冒烟（本轮新增，非 CI 覆盖）

- 遍历导入 `taiji / seed / seed_platform / api / instruments / neuroplex` 全部子模块：**548 个成功，0 失败，0 缺失依赖**。
- 证据：`lead/import_smoke.json`、`logs/lead/import_smoke.log`

### 1.3 分片计数（runner 口径：PYTHONUTF8=1、OMP/MKL=2、torch 2 线程、Idle 优先级、basetemp 在 `%TEMP%`）

| 分片 | 范围 | collected | passed | failed | error | skipped | 用时 |
|---|---|---|---|---|---|---|---|
| root | `tests/test_*.py`（124 文件） | 912 | **897** | 5 | 0 | 10 | 18:28 |
| platform | `tests/{seed,seed_platform,resonance}`（47 文件） | 244 | **239** | 1 | 0 | 4 | 2:03 |
| native A | `tests/taiji_native` 1/3（282 文件） | 1542 | **1527** | 5 | 0 | 10（含 1 xfail） | 24:22 |
| native B fast | 2/3 前 276 文件 | 1753 | **1702** | 48 | 2 | 1 | 19:34 |
| native B heavy | 2/3 后 6 文件（全仓 AST 审计） | 59 | **59** | 0 | 0 | 0 | 23:37 |
| native C | 3/3（282 文件） | 1576 | **1520** | 24 | 20 | 12 | ~62 min |
| fix-up 回归 | 7 个受脚手架影响的文件（修 runner 后重跑） | 106 | **105** | 1（CRLF 假红，见 §2.9） | 0 | 0 | 1:37 |
| v6 专项 | `tests/test_v6_*20261208/09.py` | 19 | **19** | 0 | 0 | 0 | 43.8s |
| v5 回归子集 | event_graph / full_22 / pressure_growth / alignment / audit22 | 67 | **67** | 0 | 0 | 0 | 22.9s |

> 主分片合计 **6086 项 / 红 105 项**（root 5 + platform 1 + A 5 + B 50 + C 44）。

### 1.4 红项归因分类（105 项）

| 类别 | 数量 | 说明 |
|---|---|---|
| Ⓐ R2 归档误伤（P0-1） | **20** | 19 条 collection error + 1 条 `test_r2_dialogue_continuation_source_validation_contract` 用例；**仅本机（有 v1.2/v1.3 修订件）触发，CI 干净检出不受影响** |
| Ⓑ CI deselect 已登记的布局迁移/冻结哈希债 | **65** | 45(B) + 15(C) + 5(A)；均为 `e1749ca67`(11-26 移动 5644 文件)、`39dc1b483`、`88aa942e9` 之后冻结常量未同步；CI 侧被 deselect masks |
| Ⓒ 本机工作树残留 | **2** | 仓库根空目录 `out/`；`scripts/training/_fix_p0*.py`（`.gitignore:188 _fix_*.py` 忽略但仍在遍历面）。干净检出不存在 |
| Ⓓ 本机环境差异 | **7** | PYTHONUTF8 未设 2 条；basetemp 在仓库内 1 条；未安装包（`import taiji`）2 条；autocrlf 字节哈希 1 条；时序敏感 flaky 1 条（n41 p95） |
| Ⓔ 测试脚手架（runner）缺陷 | **9** | 8 条 multiprocessing spawn 递归（runner 缺 `__main__` 守卫）+ 1 条 `torch.set_num_interop_threads` 冲突 |
| Ⓕ 需本机完整训练产物（CI 会 skip） | **2** | `test_native_local_checkpoint_integration` 2 条：runner/code-identity 冻结哈希漂移 |

> 修 runner 后 Ⓔ 与 Ⓓ 中 4 条已实测转绿（`fixprobe` 105 passed）；仅剩 1 条 CRLF 假红（§2.9）。

### 1.5 原生验证门（CI “Verify …” 系列，本地实跑全绿）

`verify_taiji_native_v7` / `n7_context` / `n8_delayed_trace` / `n9_long_free_run` / `n10_sparse_migration` / `n11_active_environment` / `m5_episodic_field` / `m6_endogenous_replay` / `eval_taiji_internalization` —— **9/9 pass**（checks 分别 13/3/5/8/9/7/6/10/gate）。
证据：`logs/verify/*.log`，输出 JSON 在 `reports/ci_verify/`。

### 1.6 安全定向测试

`pytest tests/test_repo_secret_guard.py tests/test_secure_storage_key_source.py tests/test_seed_platform_auth.py -q` → **27 passed**
`pytest tests/taiji_native/test_evolution_ledger.py test_evolution_adapters.py -q` → **9 passed**（脱敏契约）

### 1.7 用户级全流程 E2E

| 流程 | 结果 |
|---|---|
| ① README 兼容路径 `Seed()` learn→checkpoint→restore→generate | **PASS 16/16**（online_accuracy 0.985；原/恢复模型生成一致 `b'bcdabcda'`；未训练基线不同；坏格式抛 ValueError） |
| ② README v4 backbone open→observe→save→reload→续写 | **PASS 28/28**（20,540,645 params；tick 1→2；84MB 原子写；重载权重/状态 sha256 逐位相同） |
| ③ API 全路由（TestClient + 真实 uvicorn） | 130 paths / 137 ops；119 探测；**唯一 5xx = workbench 三端点 503**；其余错误路径全 4xx 无 500 |
| ③b 认证 enable/login/401/refresh/改密/audit/disable | **PASS 21/22**（唯一异常见 §2.3） |
| ③c legacy 路由（`SEED_ENABLE_LEGACY=1`） | **PASS 7/7**（130→235 paths） |
| ④ N36/N37 CLI 全命令 | **PASS 30/31**（重复 build 即 IndexError → §2.7） |
| ⑤ 持久化/恢复/崩溃注入/篡改检测 | **PASS 24/24** |

---

## 2. 发现清单（按严重度）

### P0-1 【已修正：开发机阻断，非 CI 阻断】【已修复】reports 归档误伤 → 本机 pytest 收集中断

> **修正说明（重要）**：初判为「CI 全量回归必红」。在独立 worktree（`64d692624` 干净检出）复核后确认 **CI 不受影响**——干净检出没有 `reports/*source_revision_v1_2/v1_3.json`（它们是从未被跟踪的本机运行产物），导入期不会进入强校验分支，`pytest tests --collect-only` = **6301 项 / 0 收集错误**。本机之所以炸，是「本机留有 v1.2/v1.3 修订件 + contract 已被归档」这个组合。该问题已按“读取回退归档目录”修复，见 §8。

- **本机证据（修复前）**：`pytest tests --collect-only -q` → `6068 tests collected, 19 errors`，`Interrupted: 19 errors during collection`，exit 2；19 个 ERROR 全是 `tests/taiji_native/test_r2_*` 模块导入失败。
- **根因栈**：`taiji_r2_dialogue_continuation_extension.py:1558`（模块顶层）→ `effective_budget_limits()` `:694` → 见本机 `source_revision_v1_3.json` 存在 → `_base_contract()` `:724` → `_read_json(CONTRACT_PATH)` `:549`/`:141-145` 抛 `ExtensionLedgerRefuse`；`CONTRACT_PATH` 由 `:77` 的 f-string 前缀拼出。
- **缺失文件**：`reports/taiji_r2_daily_dialogue_recovery_v2_20261021_extension_v1_contract.json`，被 `5ddda87ff` 移到 `reports/archive/legacy_n1_n30/by-month/2026-10/`。
- **对照实验**：本机放回该文件 → `6320 collected`、0 error、`test_r2_resume_contract.py` 8/8 passed；移除 → 立即复现。干净 worktree（无修订件）→ 6301 / 0 error。
- **影响面**：仅影响“本机跑全量测试”这一场景（252 个测试项被吞、任何本地 `pytest tests` 直接中止）；对 CI 无影响（干净检出）。同族风险：归档的 307 个文件里 **204 个**属 R2 family，被脚本以前缀常量动态引用，静态 grep 判“零引用”才被误归档；另有 1 个字面引用同源。
- **修复（已落地，§8）**：`_read_json`/`_sha256_file` 读不到活路径时回退到 `reports/archive/**`；写入仍走 `reports/` 规范路径。修复后本机 `6301 collected, 0 errors`，R2 的 37 个模块 385 passed（其余失败均为 CI deselected 债务或 CRLF 本机差异）。
- **遗留建议**：A) 归档 census 必须覆盖“常量前缀拼出的文件名”；B) 长期在 `scripts/training/` 引入统一 `resolve_report_path()`，把 26 处 `reports/` 常量钉死点收敛掉。

### P0-2 【产品主链路】【已修复】Workbench / MCP / 工具面真实启动后首调即 503

- **复现**（独立）：等 `/api/health` 返回 `model_loaded=true` 后，`GET /api/workbench/{files,mcp,stat}` → **3/3 = 503** `{"detail":"Authentication service unavailable"}`；服务端日志 `JWT auth exception: readout changed inside an active dynamics episode; reset before switching`。
- **根因链**：默认检查点 `checkpoints/seed_a31self_with_circuit.pt` 持久化了一个未收尾 dynamics episode（`tick=273, readout_kind='predictive'`）→ `api/seed_runtime.py:295-319` 恢复后未 `reset_dynamics()` → `api/routes_workbench.py:50-96` → `taiji/adapter.py:8248 self.observe(...)` → `taiji/model.py:2144-2149` 抛 `RuntimeError` → 被 P0-3 中间件兜底成 503。
- **影响**：文档主推的工具执行面开箱不可用，且症状伪装成认证故障。
- **修复（已落地）**：新增 `taiji.model.ensure_action_readout_ready()`（只归一整“非 action 且未收尾”的态，其余档保持逐位精确恢复）；`SeedRuntime.load()` 末尾与 `execute_workbench_intent` 进入前各调用一次。修复后实测 3/3 端点 **200**。
- 证据：`lead/verify_p0_claims_b.json`、`logs/lead/verify_p0b.log`、`fix/` 下修复后验证日志

### P0-3 【掩盖所有服务端异常】【已修复】认证中间件把路由异常统一改写为 503

- **代码**：`api/app.py:91` `try:`；auth 未启用时 `:93-94` **在 try 内** `return await self.app(...)`；`:127-146` `except Exception` → 503 `Authentication service unavailable`（仅 `logger.error` 一行，无 traceback）。
- **验证**：P0-2 的 RuntimeError 即被此处吞掉；安全专项另用必抛动态路由得到同样 503。
- **影响**：任何未捕获异常 → 503 伪认证故障；与注释声明的“仅认证链路 fail-closed”相反。
- **修复（已落地）**：把 `return await self.app(...)` 移出 `try`（只把 token 解析/校验包进去）；异常改 `logger.exception` + 503（fail-closed 语义保留）。修复后业务路由抛错返回 **500**，不再是 503 伪认证故障。

### P0-4 【安全·可远程】【已修复】未鉴权路径穿越写（chat session id）

- **代码**：`api/routes_chat.py:615-617`：`sid = str(body.get("id") or int(time.time()))` → `os.path.join(_history_dir, f"{sid}.json")`；`:544-550` 已有 `_safe_session_id` 且其余端点都在用。
- **复现**（独立）：`POST /api/chat/sessions {"id":"../../qa_verify_traversal"}` → 200，`<data_root>/qa_verify_traversal.json` 被创建。
- **升级链**：`id="../../data/app_settings"` 可覆盖 `seed_platform/settings.py:41` 的 `app_settings.json`，抹掉 `auth_enabled` → 未鉴权关认证；默认 auth 关闭、Docker 绑定 `0.0.0.0`（`Dockerfile:61`）。
- **修复（已落地）**：创建入口复用 `_safe_session_id`（非法 id 返回 400），缺省 id 仍回落到时间戳。修复后实测：穿越 id → 400 且不落盘；合法 id → 200。

### P0-5 【安全】不安全反序列化面（RCE 前置）

- **证据（grep 实测）**：`weights_only=False` → `taiji/foundation_training.py:612,953,1504,2581,2714`、`language_alignment.py:2595,2607`、`event_graph_v6.py:3965`（在飞）、`event_graph_v5.py:3031`、`native_content_core.py:1346`、`native_content_training.py:667`、`ordinary_baseline.py:210`、`corrected_old_baseline.py:904`、`session_store.py:141`、`u2_history.py:136`、`api/seed_runtime.py:402`；隐式未传参 `seed_platform/training_checkpoint.py:244`；直接 pickle `seed/surface_gate.py:75`。
- 安全专项复现两条路径均可执行 canary 命令；同载荷 `weights_only=True` 被拒。
- **修复**：统一 `weights_only=True`（必要时白名单 `add_safe_globals`）；工件改 JSON/npz；加载前校验 digest。

### P0-6 【在飞 v6·会打死/污染 live 训练·**未修复，属未跟踪在飞文件**】

1. **外部读 checkpoint 可让训练进程直接退出**（Windows 实测）：写端 `distill_v5_to_v6_stage1.py:46-49` `tmp_path.replace(path)`（调用点 `:1005/:1008/:1124/:1138`），只捕 `KeyboardInterrupt` `:1136`；目标被只读句柄打开时 `os.replace` 抛 `PermissionError [WinError 5]` 未捕获 → 训练崩溃。每次 eval 有 ~2-5s 危险窗口（~4 分钟一次）。
2. **`--resume` 缺失 → 静默 fresh start → 覆盖 `best_v6.pt`**：`distill:612-619` 无 warn，`best_val=inf` `:610` → 首次 eval 无条件写 `best_v6.pt` `:1006-1008`（81.8MB）。
3. **ps1 默认即训练、无锁 → 双实例同写**：`run_local_v6_stage1.ps1:3` 默认 `distill`、`:5` 默认 live 目录、`:121-147` 自动 resume、`:130-144` 门禁可被更大的 `-TotalSteps` 绕过；双进程同写 `latest/best/metrics`，`.tmp` 同名竞争可产出损坏 ckpt。
- **修复**：写端 retry+捕获 `PermissionError` 或改“新文件名+指针”发布；resume 缺失即 `parser.error`，已有 latest/best 时 fresh start 需显式 `--force`；ps1 加 `.trainer.lock`/PID 检查/`-WhatIf`。

### P1-1 【安全·网络形态】认证默认关 + Docker 0.0.0.0

`seed_platform/auth.py:483-495` 默认 `enabled=False`；`api/app.py:93-94` 放行；`Dockerfile:61 --host 0.0.0.0`；`docker-compose.yml` 映射 8000。桌面入口回环安全，Docker/局域网 = 未鉴权全 API（settings、workspace 路径、上传、训练/内存操作）。
修复：非回环绑定 + 认证关闭时拒绝启动。

### P1-2 【安全】首启管理员抢占 + 启用前 JWT 仍有效

`auth.py:528-531` 空哈希时 `verify_password` 返回 True；`login():544-560` 未启用且未设密码时对任意凭据发 token；`enable_auth()` 不轮换密钥。安全专项复现无 token 改密→无 token 启用→抢占；E2E 复现“启用前签发的 token 在启用后仍有效（`/api/settings` 200）”。
修复：首启仅回环 + 一次性令牌；空哈希 fail-closed；token 带 auth-epoch，启用时轮换 `.jwt_secret`。

### P1-3 【安全】`web_fetch` 无内网/保留地址过滤（SSRF）

`neuroplex/tools/web.py:561-609` 仅校验 scheme + `urlopen` 跟随 3xx；复现 `169.254.169.254` / `127.0.0.1:8000` / `192.168.1.1` 均被真实发起（未对真实网络发流量）。
修复：复用 `api/routes_update.py:48-93` 的 `_validate_update_url`（含 getaddrinfo 防 rebinding）+ 每跳重定向复检。

### P1-4 【安全】Agent 文件工具路径护栏 fail-open

`neuroplex/body/limbs.py:79-83` `except ImportError: return True  # 安全模块不可用时放行`；`sandbox_security.py:92-93` 项目根内一律放行；`limbs.py:89-127` 任意绝对路径读。实测 `is_path_allowed(E:\Seed\security\.jwt_secret)==True`。
修复：白名单子目录 + fail-closed。

### P1-5 【可用性】【已修复】N36 `build` 不可重复执行

二次 `taiji_n36_takeover.py build` → rc=1、原始 traceback、无提示，且失败前已多提交一个 session（100→101）。栈：`scripts/taiji_n36_takeover.py:70` → `taiji/bounded_delivery_runtime.py:126-130` → `taiji/long_run_trained_subject.py:427-431`（`start_i=s*30` 越界，claim 上界在 `:214-215`）。
**修复（已落地）**：`build_delivery_bundle` 在目录已有 `manifest.json` 时拒绝重建（`FileExistsError`），CLI 捕获后输出 `{"status":"error","reason":...}` 并返回 1（无 traceback）。修复后实测：二次 build 立即拒绝且 bundle 字节未变。

### P1-6 【工程】在飞 v6 未过 black 门禁（提交即红）

8 个文件 would reformat：`taiji/{event_v6_runtime,event_graph_v6,v6_growth_controller}.py`、`scripts/training/{distill_v5_to_v6_stage1,build_v9_curriculum_zh_bin,eval_v6_capability_suite}.py`、`tests/test_v6_*.py` ×2。同一批 ruff/mypy 全绿 → 仅格式化。提交前 `python -m black <8 文件>`。

### P1-7 【性能/可测试性】全仓 AST 审计准二次复杂度

`scripts/training/audit_taiji_write_only_key_face.py:314-362` 对 4137 个 tracked py 逐键 `ast.walk`，每个命中点又 2 次整树 walk（`:333/:338/:347/:356`；helper `:279-296` 每次重建全树）。实测单次 **398s CPU / ≈447s 墙**（模型 226.7M 节点访问）；测试侧 6 文件 / 10 次全仓扫描（heavy 分块 1417s 中 ~1250s 是 4 次扫描）。附带 sub-bug：`main():572` 先全扫、`:579` 才判“已存在拒绝”，白烧一次 ~335s。
修复：一遍 `ast.walk` 建行号→函数/类索引，或 `NodeVisitor` 单遍；先做覆盖检查再扫描。

### P1-8 【安全·加固】限流绕过 / Windows 权限无效 / 遗留弱加密

- 限流桶键取自**未校验**的 `X-API-Key`（`api/middleware/security.py:67-72`）：轮换伪造 key 可绕过。
- `os.chmod(0o600)` 在 Windows 无效（`auth.py:76,229,269`）：实测密钥 ACL 含 `BUILTIN\Users: ReadAndExecute`、`Authenticated Users: Modify` → 本机用户可读 JWT 密钥伪造 token。
- 遗留：机器指纹 PBKDF2（`auth.py:276-292`）、XOR+硬编码盐 `taiji-salt-2024`（`:350-356`）、密码 legacy `sha256("taiji-pwd-salt-2024"+pw)`（`:539-542`）。
- JWT 无 jti/吊销/aud/iss；PBKDF2 100k 偏低；`/docs`、`/openapi.json`、`/api/auth/status` 认证开启后仍公开；`/workspace_data` 静态挂载公开。

### P1-9 【在飞 v6·语义漂移，需确认意图】

| 项 | v5 | v6（在飞） | 位置 |
|---|---|---|---|
| ridge λ 初值 | `clamp(λ,min)` ≈0.25 | `λ_min+softplus(λ)` ≈0.8359（3.3×） | `event_graph_v6.py:1394/:1728` |
| `encode_record` 写权重 | bound+sigmoid（≤1） | 无 bound + softplus（无上界） | `:1714-1723` |
| subject schema | 带 `schema` | **丢失** | `:592-600` |
| bus 参数估算 | — | 低估 11.8%（91,992 vs 102,888），用于 `grow_max_params` | `v6_growth_controller.py:183-220`，`:948` |
| `solve_F` | — | 强制 float32 + 静默 fallback | `:1730-1737` |
| op_flow detach | 有 | 缺失 | `:1696-1699` |

### P2 观察项

1. **README 数字与真实资产不符**：README 称 `opt_step=3750 / 22,693,675 params / 2 growth`；实测 `data/n38_native_zh_v4_l4/checkpoints/best.pt` = 278,258,115B / `opt_step=16500` / 20,540,645 params / 70 growth；`checkpoint_manifest.json` 的字节数与 sha256 也对不上。
2. **legacy 路由需手工开**：RAG/agent/life/multimodal/neuroplex 需 `SEED_ENABLE_LEGACY=1`（`api/app.py:205-216`、`api/legacy_bridge.py:38-53`），README 未说明（默认 130 paths vs 235）。
3. OpenAPI 仍暴露 8 个已退役 `/api/plugins*`（全 410）→ `include_in_schema=False`。
4. `POST /api/system/validate_path` 对不存在路径返回 200 `{"status":"error"}`（`api/routes_system.py:201-212`）→ 建议 4xx。
5. 陈旧状态：`data/n38_native_zh_v4_s2/native_backbone_status.json` 仍写 `status:"running", pid:23256`（进程已不在）并被 API 透出；`/api/system/version` 报 `No module named 'build_scripts'`。
6. CPU 上 `--bf16` / `--cuda-graph` 静默无效（`distill:596-598/807/860` 门控正确但无提示）；`:867` 用 `assert` 做控制流。
7. v6 测试健壮性：`test_v6_event_graph_and_growth_20261208.py:437` `subprocess.run` 无 timeout；`:459-460` 只断言 key 不验数值；`test_v6_full_22_live_wiring_audit_20261209.py:211/489` 未 `manual_seed`。
8. v6 未接线到产品入口（除 `taiji/event_v5_runtime.py:26`）；“22 条 live wiring”目前是测试级保证。**注意：该 tracked 文件 import 未跟踪的 `taiji.event_graph_v6`——只提交 tracked 改动会让 CI import 阶段红。**
9. 本机残留（干净检出不存在）：仓库根空目录 `out/`；`scripts/training/_fix_p0cf.py`、`_fix_p0cz.py`（`.gitignore:188 _fix_*.py`）→ `test_folder_structure_guard` / `test_source_face_is_the_git_face_not_the_whole_disk` 红；该守卫无文件级 ignore 逻辑，`.seed_test_tmp/` 也不在 `SKIP_PARTS`（潜伏 40 个 local-only 文件）。
10. `tests/taiji_native/test_cap0_inventory_contract.py:76-90` xfail(DEBT-I9) 自述“套件会重写产品默认检查点 `checkpoints/seed_corpus.pt`”：断言 xfail 了但写副作用照旧 → 每次跑片污染默认件（与 v6 训练三目录无关）。
11. **`pip install -e . --no-deps` 在本机挂起 >10 分钟**（setuptools `packages.find` 走过 `taiji-harness/node_modules` 等大目录）；CI 干净检出不受影响，但本机按 README 安装会卡住。建议在 `[tool.setuptools.packages.find]` 加 `exclude`，或文档要求干净检出安装。

### P3 测试口径问题（会误导本地复跑）

1. **`PYTHONUTF8` 未设** → `split_ci_junit_faces.py` 裸 `print()` 中文在 cp936 控制台变 U+FFFD，2 条契约测试必红；CI job 级已设 `PYTHONUTF8=1`（`ci.yml:23-25`）。
2. **`--basetemp` 在仓库内** → pytest rootdir 上溯改变 nodeid → 1 条契约测试假红；而 `tests/conftest.py:23-38` 显式允许 `.seed_test_tmp/<purpose>`，两处口径打架。另 2 条 `test_n1_plan177_*` 依赖 `cwd=tmp_path.parents[2]` 恰好嵌在仓根下两层，basetemp 出仓即 `ModuleNotFoundError: taiji`（本机未做 editable 安装；CI 有 `pip install -e .` 故绿）。
3. **autocrlf 与字节哈希钉**：`test_n1_plan162f1::test_plan_and_prior_runner_drift_are_frozen` 读**工作树字节**，本机 `core.autocrlf=true` 把 765 行 LF 换成 CRLF → sha `c9e877…` ≠ 冻结的 blob LF sha `a99518…`，**只在 CRLF 检出上红**（本题的 LF blob 哈希与冻结值完全一致）。建议此类字节钉读取 `git show HEAD:<path>`，或在 `.gitattributes` 给被钉源码加 `text eol=lf`。
4. **时序敏感 flaky**：`test_n41_1_01_...under_1ms...` p95 e2e 墙钟在负载下 1.1075ms（阈值 1.0ms）；空载/线程钉扎后 2/2 通过。该 nodeid 不在 deselect 清单内。
5. **`scripts/training/baseline_identity_22_4_4.py:37` 模块级 `torch.set_num_interop_threads(1)`**：任何先配置过 interop 的进程内 import 该模块即抛 RuntimeError（本轮导致 `test_u2_pricing` 收集失败）；测试进程内不应有模块级全局线程配置。

---

## 3. 与训练并发的资源纪律（本轮实测）

1. **现象**：4 分片并行（默认线程）时训练 `bps` 18.7k→16.7k，200 步间隔 200s→430–480s；`metrics.jsonl` 一度 13 分钟不更新。停掉测试后 1–2 分钟内恢复写入。
2. **处置**：runner 内置 `OMP/MKL/OPENBLAS/NUMEXPR=2` + `torch.set_num_threads(2)` + Idle 优先级 + 同时最多 3 个分片 + `--basetemp` 出仓。
3. **结果**：训练稳定在 ~16.4k bps；本轮结束时（分片仍在跑）15.9k，step 60400→63400 正常推进。
4. **硬约束**：训练写盘窗口内**禁止任何 `torch.load`/复制读取** `latest_v6.pt`/`best_v6.pt`；监控只读 `metrics.jsonl`/`growth_diag.jsonl`（追加写，安全）。

---

## 4. 「用户从零到可用」链路结论

1. `pip install -e ".[dev]"` + `Seed()` 兼容路径：**可用**（唯一开箱即用路径）；但本机安装会因 packages.find 扫大目录而挂起（P2-11）。
2. README「Load the current v4 backbone」：**卡在缺产物**（`data/` 被 gitignore）；本机有 `best.pt` 才通过，且其数字与 README/manifest 不符（P2-1）。
3. 后端 `uvicorn api.app:app`：能启动；健康/会话/设置/认证/MCP 状态读可用；**Workbench/MCP/工具执行面首调 503**（P0-2/P0-3）。
4. N36/N37 CLI：全命令可走通；**重复 build 即 IndexError**（P1-5）；RAG/agent 需 `SEED_ENABLE_LEGACY=1`。
5. 安全：默认本地无认证符合桌面模型；**共享/远程暴露前必须修** P0-4、P1-1、P1-2。

---

## 5. 修复状态与建议顺序

**已修复并提交（分支 `fix-qa-p0-20261210`，commit `ef7280611` → rebase 后 `16bf3aae2`，已 ff 合入 `main`，见 §8）**：P0-1（R2 读取回退）、P0-2（恢复后 dynamics 归整）、P0-3（中间件不再吞路由异常）、P0-4（session id 校验）、P1-5（N36 build 一次性）。修复后回归 **128 passed / 18 skipped / 0 failed**，新增 14 条回归测试全绿；ruff/black/mypy core 全绿。收束总账见 [CONSOLIDATION_20261211](../plans/reference/CONSOLIDATION_20261211.md)。

**仍未修复（建议顺序）**：

1. **P0-6**（训练写端 retry/PermissionError、resume 缺失报错、ps1 锁）——属你的**未跟踪在飞文件**（`scripts/training/distill_v5_to_v6_stage1.py`、`run_local_v6_stage1.ps1`），需在你的 v6 分支上改；它直接关系正在进行的训练安全。
2. **P0-5 + P1-1..P1-4**（反序列化白名单、认证默认策略、首启策略、SSRF、路径护栏）——安全面，改动面较大，建议单独 PR。
3. **P1-2**（首启管理员抢占 + 未启用期签发 token 在启用后仍有效）——要与 auth 设计一起定，建议先出方案。
4. **P1-6**（在飞 v6 的 8 个文件 black 未格式化）——只影响“提交时 CI 红”，提交前跑一次 `black` 即可。
5. **P1-7**（AST 审计准二次）、**P1-9**（v6 语义漂移确认）、P2/P3 按登记处理。

---

## 6. 未覆盖 / 未验证（如实声明）

- `verify_taiji_bundle_rebuild_determinism.py`（CI ~20 分钟、两次 77MB 重建）未跑：与训练争 I/O。
- coverage 门禁（`pytest tests/ -q --cov`，CI 全量 ~2h）未跑；分片已覆盖失败面，覆盖率读数需空载整轮。
- Docker / compose / 启动健康检查门禁未跑（本机无 Docker）。
- `equivalence-deep.yml`（≈3.15h）未跑。
- pip-audit / 联网 CVE 核实未做（无网络），依赖风险为人工版本核对。
- taiji-harness（TypeScript fork）自身测试未跑（另有 13k 文件工作区，本仓 CI 不含）。
- Ubuntu-leg / Windows-CRLF-leg 的 CI 行为未复现（仅本机 Windows + autocrlf=true 环境）。

---

## 7. 证据索引（均在 `.seed_test_tmp/qa_20261210/`）

| 类别 | 路径 |
|---|---|
| 分片日志 | `logs/root.log`、`logs/platform_rerun.log`、`logs/native_a_rerun.log`、`logs/native_b_fast.log`、`logs/native_b_heavy.log`、`logs/native_c_rerun.log`、`logs/fixprobe.log` |
| junit | `junit/{root,platform,native_a,native_b_fast,native_b_heavy,native_c,fixprobe}.xml` |
| 失败归因（与 CI deselect 交叉表） | `lead/triage_*.json`、`lead/triage_*.log`、`lead/find_harness_artifacts.py` |
| 静态门禁 | `logs/{ruff,black,mypy_core,frozen_marker,deselect_guard,report_conditions}.log` |
| 原生验证门 | `logs/verify/*.log`、`reports/ci_verify/*.json` |
| 模块导入冒烟 | `lead/import_smoke.json`、`logs/lead/import_smoke.log` |
| R2 归档归因 | `native_c_r2_archive_attribution.md`、`lead/collect_after_restore.log`、`lead/collect_recheck.log`、`lead/archive_reference_scan_v2.json`、`lead/moved_report_literal_refs.json` |
| P0 独立复现 | `lead/verify_p0_claims.json`、`lead/verify_p0_claims_b.json`、`logs/lead/verify_p0b.log` |
| 安全专项 | `security/SECURITY_AUDIT_20261210.md` + `security/repro_*.py` / `log_*.txt` |
| v6 专项 | `v6/`（`pytest_v6.txt`、`ruff.txt`、`black.txt`、`mypy.txt`、`smoke_v6.py`、`replace_probe/`） |
| E2E 全流程 | `e2e/REPORT.md` + `e2e/e2e_*.json/.log` + `e2e/test_0*.py` |
| AST 成本证据 | `partial/ast_audit_evidence.md`、`partial/ast_cost_model.txt`、`partial/real_repo_sites.txt` |
| 分片明细报告 | `partial/native_b_final_report.md`、`native_a_failures_dump.txt` |
| 复跑入口 | `run_shard.py`、`make_shards.py`、`shards/*.txt` |
| 修复验证 | `fix/`（修复前后日志、验证脚本输出） |

---

## 8. 修复落地记录（2026-12-10）

**分支**：`fix-qa-p0-20261210`（独立 worktree，从 `64d692624` 拉出，未触碰主工作树的在飞 v6 改动与 `data/`；2026-12-11 已 rebase 到 `615bac231` 后 ff 合入 `main`，见文末合入状态）
**提交**：`ef7280611`（rebase 后 `16bf3aae2`）— `fix(qa): surface real route errors, harden session ids, normalize restored dynamics`（12 文件，+411/−40；pre-commit 本地门禁通过）

| 修复项 | 文件 | 改动 | 验证 |
|---|---|---|---|
| P0-3 中间件吞异常 | `api/app.py` | 应用分发移出 `try`；认证链路异常保留 fail-closed 503，但 `logger.exception` | 必抛路由 → **500**（原 503）；正常路由 200 |
| P0-2 Workbench 503 | `taiji/model.py`、`api/seed_runtime.py` | 新增 `ensure_action_readout_ready()`（只归整“非 action 且未收尾”的态）；`SeedRuntime.load()` 与 `execute_workbench_intent` 各调用一次 | 出厂档加载后 3/3 workbench 端点 **200**（原 503）；action 档恢复语义不变 |
| P0-4 会话穿越写 | `api/routes_chat.py` | 创建会话复用 `_safe_session_id`；缺省 id 仍回落时间戳 | 穿越 id → **400** 且不落盘；合法 id → 200 |
| P1-5 N36 build 非幂等 | `taiji/bounded_delivery_runtime.py`、`scripts/taiji_n36_takeover.py` | 已有 `manifest.json` 时拒绝重建（`FileExistsError`）；CLI 输出 JSON 错误并 rc=1 | 二次 build 立即拒绝且 bundle 字节未变；N36/N37 既有 8 项测试全绿 |
| P0-1 R2 归档读取 | `scripts/training/taiji_r2_dialogue_continuation_extension.py` | `_read_json`/`_sha256_file` 读不到活路径时回退 `reports/archive/**`（写入路径不变） | 模拟“修订件在 + contract 已归档” → 导入成功、本机 `6301 collected, 0 errors`（原 6068/19 errors）；R2 37 模块 385 passed |

**新增回归测试（14 条）**：`tests/test_api_auth_middleware_exception_passthrough.py`（2）、`tests/test_chat_session_id_validation.py`（4）、`tests/taiji_native/test_model_ensure_action_readout_ready.py`（3）、`tests/taiji_native/test_r2_archived_report_resolution.py`（3）、`tests/test_n36_build_is_one_shot_20261210.py`（2）。

**回归口径**：`pytest`（上述 5 个新文件 + workbench 契约 + API 路由 + 默认检查点隔离 + runtime artifact store + structural lineage + shipped base + recovery portfolio + runtime attachment + N36/N37）→ **128 passed / 18 skipped / 0 failed**；`ruff` / `black --check` / `mypy --follow-imports=silent seed taiji` 全绿。

**分支与合入状态（2026-12-11 更新）**：
- 开发分支 `fix-qa-p0-20261210`（独立 worktree，从 `64d692624` 拉出，未触碰主工作树的在飞 v6 改动与 `data/`）；
- 原始提交 `ef7280611`；**2026-12-11 已 rebase 到主线 `615bac231`（v6 落地后）并 ff 合入 `main`，合入后 HEAD 为 `16bf3aae2`**；rebase 后修复面回归重跑仍为 **127 passed / 1 artifact-only / 18 skipped**（唯一失败为 worktree 缺本地 `checkpoints/seed_a31self_with_circuit.pt`，补回后单测通过）；
- worktree 已清理（分支与提交保留在 git 中），主线工作树的 v6/v7 在飞改动未被触碰。

**仍未修复**：P0-5/P0-6/P1-1..P1-4、P1-6..P1-9（见 §5）。其中 P0-6 与 P1-6 位于**未跟踪的在飞 v6/v7 文件**（v7 训练器 `distill_v6_to_v7_stage1.py:52-55/59` 为同构风险），需在对应分支上处理。
