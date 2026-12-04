"""工作区清理工具（目录结构规范 S5 的执行器，见 docs/FOLDER_STRUCTURE_RULES.md）。

默认 **dry-run**：只列出将删项，不动任何文件。`--apply` 才实际删除。

安全带（与 2026-09-21 手工清理一致，勿删）：
1. 只删「C 运行时产物 / D 构建产物 / E 工具缓存 / F 实验草稿」四类（见规范 S1/S2）；
2. 豁免清单硬编码：.m0-checkpoint-*（保守保留）、direct-*（tracked，须人工逐个确认）；
3. 每个目标先断言 `git check-ignore`，不满足即跳过并报告；
4. **2026-12-04 追加**：`JUNK_GLOBS` 登记的一次性实验副本 / 构建产物 / 工具状态，
   逐条再断言 `git ls-files -- <path>` 为空（被跟踪即拒删），显式清单展开、不做全树扫描；
5. 全树 `__pycache__/` 单独一趟清除（纯字节码缓存，解释器重建）；
6. 本机批量删除大目录可能很慢（间歇性 I/O），属正常，勿中途中断。
"""

from __future__ import annotations

import argparse
import contextlib
import os
import stat
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP_FOREVER = {".git", ".workbuddy", "node_modules"}

# F 类豁免：即使匹配删除清单也不删（理由见 docs/FOLDER_STRUCTURE_RULES.md S2/S7）
EXEMPT = {
    ".m0-checkpoint-a4x_ye4_",
}
# 特殊：tracked 的实验工作区，删除须人工逐个 git ls-files 确认（S2「特殊」节）
HUMAN_ONLY_PREFIXES = ("direct-",)

# C/D/E/F 类中「整目录可删」的项（相对 ROOT；目录本身可由构建/运行重建）。
#
# 刻意**不在**此清单里的（交由 OWNER_DECISION 报告，永不自动删除）：
# - data/            dev 模式的运行数据根（S6；dry-run 曾量出 63.5 GB，内含训练数据）
# - .codex/          含 git worktree 副本（plans/tests/scripts/frontend 的镜像），
#                    删它等于销毁 worktree（.gitignore 注释有言在先）
# - taiji_data/      PyInstaller datas 的来源（seed*.spec 引用 taiji_data/final）
# - .local/          opencode/copilot 的会话状态
# - checkpoints/ security/  S2 标注「谨慎/不删」
#
DELETABLE_DIRS = [
    "build",
    "dist",
    "_pytest_m2aa_full",
    "_pytest_m2aa_runtime",
    "_pytest_m2aa_runtime_2",
    ".black_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".npm-cache",
    "__pycache__",
    "neuroplex.egg-info",
    "update_frontend",
]
# 前缀族：.tmp-<主题>/（S3 命名约定）和历史 pytest basetemp 残留；
# .m0-checkpoint-*/ 在 EXEMPT 中保守保留
DELETABLE_PREFIXES = (".tmp-", ".pytest-tmp-", ".pytest-final-")

# 子树内的本机运行产物（2026-09-30，H19）。上一版只扫仓库根，而按 R2「目录规则不覆盖子目录」，
# `.gitignore` 的 `/.dsh-sbx*/` 锚在根、对 `taiji-harness/.dsh-sbx2/` 不生效——于是 fork 子目录里的
# 沙盒既进了 git status，也进了 ruff 度量面（实测伪造了 130 个 lint error）。
# 这些是**相对仓库根**的路径，逐个仍要过 git_ignored() 才判「删除」，保持 fail-closed。
NESTED_DELETABLE = (
    "taiji-harness/.dsh-sbx",
    "taiji-harness/undefined",
)

# 只报告、永不删除：体积大或语义特殊，删不删由所有者决定
OWNER_DECISION = [
    "data",
    ".codex",
    "taiji_data",
    ".local",
    "checkpoints",
    "security",
    ".seed_test_tmp",  # May also contain source overlays needed by live training.
    "_libs",
    "logs",
    "rag_data",
    "user_data",
    "agent_workspace",
]
PRESERVE_EMPTY_ROOTS = frozenset(OWNER_DECISION) | {"output", "outputs", "artifacts"}

# 2026-12-04 整理批次（owner 认可 A 档「垃圾清理」）：一次性实验副本、构建产物与工具状态。
# 这些路径仍属 S2 的 C/D/E/F 类，只是此前没有逐个登记，于是 2026-10-26 的一次性 CI 镜像副本
# 累计到 13.4 GB / 17.9 万文件。登记进本清单后，下一次同类残留按**命名族**自动命中（R1）。
# 三条硬断言（不满足即拒删）：
#   1. `git ls-files -- <path>` 必须为空 —— 绝不删任何被跟踪文件/目录；
#   2. 不得落在 SKIP_FOREVER / EXEMPT / HUMAN_ONLY_PREFIXES 里；
#   3. 只删本清单显式展开出的路径，不做全树扫描（fail-closed）。
JUNK_GLOBS = (
    ".workbuddy/tmp",  # 2026-10-26 一次性 CI 镜像副本（cimirror-*）与 CRLF 探针
    ".mimosa",  # Mimosa 工具的 hook 遥测与会话基线（可再生成）
    "output/ci_verify",  # .gitignore:200 明示运行产物
    "output/a_pixel_*",  # A-pixel 并行/分段/生长探针落点，零读数引用
    "output/a_parent_package_*",
    "output/a_readout_repair_*",
    "output/a_gate_*",
    "output/s2_*",
    "output/taiji_selection_routing_18_1_smoke",
    "output/taiji_selection_routing_17_2r_price",
    "outputs/project-audit-20260914",  # 零引用旧审计快照
    "artifacts/diag_ckpt",  # 零引用诊断探针
    "artifacts/verify",  # 已迁 reports/legacy 的空壳
    "tests/.anchor_reference_*.pt",  # pytest 运行残渣
    "taiji-harness/apps/desktop/.desktop-build",  # 6.5 GB 打包产物，含 3 份重复安装包
    "taiji-harness/.mimosa",
    "taiji-harness/.artifacts",
    "taiji-harness/.dsh-build",
    "taiji-harness/.doc-typecheck-*",
    "taiji-harness/.node-next-types-*",
    "taiji-harness/*.tsbuildinfo",
    "taiji-harness/.coverage-times.json",
)


def git_ignored(rel: str) -> bool:
    return (
        subprocess.run(
            ["git", "check-ignore", "-q", rel], cwd=ROOT, capture_output=True, text=True
        ).returncode
        == 0
    )


def tree_count(path: str) -> tuple[int, float]:
    n, total = 0, 0
    for dp, _, fs in os.walk(path):
        for f in fs:
            n += 1
            with contextlib.suppress(OSError):
                total += os.path.getsize(os.path.join(dp, f))
    return n, total / 1e6


def exempt(rel: str) -> bool:
    normalized = rel.replace("\\", "/")
    if normalized in {e.replace("\\", "/") for e in EXEMPT}:
        return True
    return bool(normalized.startswith(HUMAN_ONLY_PREFIXES))


def tracked_under(rel: str) -> int:
    """该路径下被 git 跟踪的文件数；>0 即拒删（合并进清理清单前的最后一道闩）。"""
    out = subprocess.run(
        ["git", "ls-files", "--", rel], cwd=ROOT, capture_output=True, text=True
    ).stdout
    return len([line for line in out.splitlines() if line.strip()])


def plan_junk() -> list[tuple[str, int, float, str]]:
    """展开 JUNK_GLOBS，逐条过跟踪断言与豁免清单。显式清单 ⇒ 不做全树扫描。"""
    import glob as globmod

    rows: list[tuple[str, int, float, str]] = []
    seen: set[str] = set()
    for pattern in JUNK_GLOBS:
        for full in sorted(globmod.glob(os.path.join(ROOT, pattern))):
            rel = os.path.relpath(full, ROOT).replace("\\", "/")
            if rel in seen:
                continue
            seen.add(rel)
            if exempt(rel):
                rows.append((rel, 0, 0.0, "豁免，跳过"))
                continue
            if tracked_under(rel):
                rows.append((rel, 0, 0.0, "含被跟踪文件，跳过"))
                continue
            if os.path.isdir(full):
                n, mb = tree_count(full)
            else:
                n, mb = 1, os.path.getsize(full) / 1e6
            rows.append((rel, n, mb, "删除"))
    return rows


def plan_pycache() -> list[tuple[str, int, float]]:
    """全树 `__pycache__/`：纯字节码缓存，git 不跟踪、删后由解释器重建。"""
    hits: list[tuple[str, int, float]] = []
    for dirpath, dirnames, _files in os.walk(ROOT, topdown=True):
        dirnames[:] = [d for d in dirnames if d not in SKIP_FOREVER]
        if os.path.basename(dirpath) != "__pycache__":
            continue
        rel = os.path.relpath(dirpath, ROOT).replace("\\", "/")
        if tracked_under(rel):
            continue
        n, mb = tree_count(dirpath)
        hits.append((rel + "/", n, mb))
        dirnames[:] = []
    return hits


def plan_dirs() -> list[tuple[str, int, float, str]]:
    plan: list[tuple[str, int, float, str]] = []
    for rel in DELETABLE_DIRS:
        full = os.path.join(ROOT, rel)
        if not os.path.isdir(full):
            continue
        if exempt(rel):
            plan.append((rel, *tree_count(full), "豁免，跳过"))
            continue
        if not git_ignored(rel):
            plan.append((rel, *tree_count(full), "非 git-ignored，跳过"))
            continue
        plan.append((rel, *tree_count(full), "删除"))
    for entry in sorted(os.listdir(ROOT)):
        if not entry.startswith(DELETABLE_PREFIXES):
            continue
        full = os.path.join(ROOT, entry)
        if not os.path.isdir(full) or exempt(entry):
            continue
        if not git_ignored(entry):
            plan.append((entry, *tree_count(full), "非 git-ignored，跳过"))
            continue
        plan.append((entry, *tree_count(full), "删除"))
    # 子树内的沙盒目录（按前缀匹配，故 .dsh-sbx2/.dsh-sbx3 都被覆盖）
    for parent, prefix in (("taiji-harness", ".dsh-sbx"), ("taiji-harness", "undefined")):
        parent_full = os.path.join(ROOT, parent)
        if not os.path.isdir(parent_full):
            continue
        for entry in sorted(os.listdir(parent_full)):
            if entry != prefix and not entry.startswith(prefix):
                continue
            rel = f"{parent}/{entry}"
            full = os.path.join(parent_full, entry)
            if not os.path.isdir(full) or exempt(rel):
                continue
            if not git_ignored(rel):
                plan.append((rel, *tree_count(full), "非 git-ignored，跳过"))
                continue
            plan.append((rel, *tree_count(full), "删除"))
    return plan


def plan_empty_dirs(apply: bool) -> list[str]:
    """空目录：git 不跟踪，零数据损失（S5）。apply=False 时也会把上一轮删空后
    留下的父目录一并列出，故 dry-run 的清单可能略多于实际可删数。"""
    empty: list[str] = []
    for dp, dn, fn in os.walk(ROOT, topdown=True):
        rel = os.path.relpath(dp, ROOT)
        if rel == ".":
            dn[:] = [d for d in dn if d not in SKIP_FOREVER and d not in PRESERVE_EMPTY_ROOTS]
        else:
            dn[:] = [d for d in dn if d not in SKIP_FOREVER]
        if fn or dn:
            continue
        if exempt(rel):
            continue
        empty.append(rel)
    return sorted(empty, key=len, reverse=True)


def remove_dir(rel: str) -> bool:
    import shutil

    full = os.path.join(ROOT, rel)
    if not os.path.isdir(full):
        return False

    def _retry_readonly(func, path, _exc_info):
        os.chmod(path, stat.S_IWRITE)
        func(path)

    shutil.rmtree(full, onerror=_retry_readonly)
    return not os.path.isdir(full)


def main() -> None:
    parser = argparse.ArgumentParser(description="清理工作区：构建产物/运行残留/空目录")
    parser.add_argument("--apply", action="store_true", help="实际删除（默认 dry-run）")
    args = parser.parse_args()

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"=== 工作区清理（{mode}）===\n")

    total_files = 0
    total_mb = 0.0

    def show(rows: list[tuple[str, int, float, str]]) -> None:
        nonlocal total_files, total_mb
        for rel, n, mb, verdict in rows:
            mark = "x" if verdict == "删除" else " "
            print(f"  [{mark}] {rel:52s} {n:6d} files {mb:9.1f} MB  {verdict}")
            if verdict == "删除":
                total_files += n
                total_mb += mb

    show(plan_dirs())
    show(plan_junk())
    for rel, n, mb in plan_pycache():
        print(f"  [x] {rel:52s} {n:6d} files {mb:9.1f} MB  删除")
        total_files += n
        total_mb += mb

    empties = plan_empty_dirs(args.apply)
    print(f"  [x] <空目录>                          {len(empties):6d} 个            删除")

    print("\n=== 需所有者裁定（只报告，永不自动删除）===")
    for rel in OWNER_DECISION:
        full = os.path.join(ROOT, rel)
        if not os.path.isdir(full):
            continue
        print(f"  {rel:26s} 保留（不递归统计）")

    print(f"\n合计将删文件（不含空目录）: {total_files}，约 {total_mb / 1000:.2f} GB")
    if not args.apply:
        print("\ndry-run 结束。确认无误后加 --apply 执行。")
        return

    import shutil  # noqa: F401  （remove_dir 内使用）

    done = 0
    failed: list[str] = []

    def try_remove(rel: str) -> None:
        """删一个目标；单个目标失败不中断整轮（ACL 锁死的子树留待提权后重跑）。"""
        nonlocal done
        full = os.path.join(ROOT, rel)
        try:
            if os.path.isdir(full):
                removed = remove_dir(rel)
            else:
                os.remove(full)
                removed = not os.path.exists(full)
        except OSError as exc:
            failed.append(f"{rel}: {exc}")
            print(f"  失败: {rel}  ({exc})", flush=True)
            return
        if removed:
            done += 1
            print(f"  已删: {rel}", flush=True)

    for rel, _n, _mb, verdict in plan_dirs():
        if verdict == "删除":
            try_remove(rel)
    for rel, _n, _mb, verdict in plan_junk():
        if verdict == "删除":
            try_remove(rel)
    for rel, _n, _mb in plan_pycache():
        try_remove(rel)

    removed_empty = 0
    for rel in empties:
        full = os.path.join(ROOT, rel)
        try:
            os.rmdir(full)
            removed_empty += 1
        except OSError:
            pass
    print(
        f"\n完成：删除目录 {done} 个、空目录 {removed_empty} 个、失败 {len(failed)} 个。",
        flush=True,
    )
    for line in failed:
        print(f"  未删: {line}", flush=True)


if __name__ == "__main__":
    main()
