/* Seed 产品官网交互层：语言切换、内核六步、22 条合同渲染、复制代码。
 *
 * 文案全部来自 content.js（window.SITE_CONTENT）。本文件不持有任何中英文案，
 * 改了内容只改 content.js；改了 index.html 里的中文而 content.js 的 zh 未同步时，
 * 启动会在控制台报 `stale translation`。
 */
(function () {
  const content = window.SITE_CONTENT;
  if (!content) return;

  const GITHUB_REPOSITORY = "https://github.com/liulang5945-netizen/Seed";
  const STORAGE_KEY = "seed-site-lang";

  const LABELS = {
    zh: {
      menuOpen: "打开导航",
      menuClose: "关闭导航",
      copied: "已复制",
      copyFailed: "请选择代码复制",
      copy: "复制代码",
      rulesCount: (n) => `${n} 条`,
      toggle: "EN",
    },
    en: {
      menuOpen: "Open navigation",
      menuClose: "Close navigation",
      copied: "Copied",
      copyFailed: "Select the code to copy",
      copy: "Copy code",
      rulesCount: (n) => `${n} rules`,
      toggle: "中文",
    },
  };

  /* ---------- 原文快照：切回中文时逐字还原，保证中文侧零漂移 ---------- */
  const originals = new Map();

  function captureOriginals() {
    document.querySelectorAll("[data-i18n],[data-i18n-html]").forEach((element) => {
      const key = element.getAttribute("data-i18n") || element.getAttribute("data-i18n-html");
      if (originals.has(key)) return;
      const isHtml = element.getAttribute("data-i18n-html") !== null;
      originals.set(key, isHtml ? element.innerHTML : element.textContent);
    });
  }

  function normalize(text) {
    return text.replace(/\s+/g, " ").trim();
  }

  /* ---------- 语言判定：?lang= 优先，其次 localStorage，默认中文 ---------- */
  function resolveLang() {
    const fromQuery = new URLSearchParams(window.location.search).get("lang");
    if (fromQuery === "en" || fromQuery === "zh") return fromQuery;
    try {
      const stored = window.localStorage.getItem(STORAGE_KEY);
      if (stored === "en" || stored === "zh") return stored;
    } catch (error) {
      /* 隐私模式下 localStorage 可能不可用 */
    }
    return "zh";
  }

  let lang = resolveLang();

  function applyStrings() {
    const dict = content.strings;
    document.documentElement.lang = lang === "en" ? "en" : "zh-CN";
    document.title = content.meta[lang].title;
    const description = document.querySelector('meta[name="description"]');
    if (description) description.setAttribute("content", content.meta[lang].description);

    document.querySelectorAll("[data-i18n],[data-i18n-html]").forEach((element) => {
      const isHtml = element.getAttribute("data-i18n-html") !== null;
      const key = element.getAttribute("data-i18n") || element.getAttribute("data-i18n-html");
      const value = lang === "zh" ? originals.get(key) : dict[key].en;
      if (isHtml) {
        element.innerHTML = value;
      } else {
        element.textContent = value;
      }
    });

    document.querySelectorAll("[data-i18n-aria]").forEach((element) => {
      const key = element.getAttribute("data-i18n-aria");
      element.setAttribute("aria-label", content.aria[lang][key]);
    });

    window.SITE_LABELS = LABELS[lang];
    const menuButton = document.querySelector(".menu-toggle");
    if (menuButton) menuButton.setAttribute("aria-label", LABELS[lang].menuOpen);
    const toggle = document.getElementById("lang-toggle");
    if (toggle) toggle.textContent = LABELS[lang].toggle;

    const year = document.getElementById("year");
    if (year) year.textContent = String(new Date().getFullYear());
  }

  /* ---------- 漂移检测：HTML 中文与词典 zh 不一致时报错 ---------- */
  function verifySourceText() {
    const dict = content.strings;
    document.querySelectorAll("[data-i18n],[data-i18n-html]").forEach((element) => {
      const key = element.getAttribute("data-i18n") || element.getAttribute("data-i18n-html");
      if (key.startsWith("manual.")) return;
      const entry = dict[key];
      if (!entry) {
        console.warn(`[i18n] unknown key: ${key}`);
        return;
      }
      const current = normalize(element.textContent);
      if (current !== normalize(entry.zh)) {
        console.warn(`[i18n] stale translation for ${key}\n  html: ${current}\n  dict: ${normalize(entry.zh)}`);
      }
    });
  }

  /* ---------- 内核六步 ---------- */
  const kernelButtons = Array.from(document.querySelectorAll(".kernel-step"));
  const kernelMethod = document.getElementById("kernel-method");
  const kernelStage = document.getElementById("kernel-stage");
  const kernelTitle = document.getElementById("kernel-title");
  const kernelDescription = document.getElementById("kernel-description");
  const kernelCode = document.getElementById("kernel-code");
  const kernelFacts = document.getElementById("kernel-facts");
  const kernelSource = document.getElementById("kernel-source");
  let kernelIndex = 0;

  function activateKernelStep(index) {
    const step = content.kernel[lang][index];
    if (!step) return;
    kernelIndex = index;
    kernelButtons.forEach((button, buttonIndex) => {
      const selected = buttonIndex === index;
      button.setAttribute("aria-selected", String(selected));
      button.tabIndex = selected ? 0 : -1;
    });
    kernelMethod.textContent = step.method;
    kernelStage.textContent = step.stage;
    kernelTitle.textContent = step.title;
    kernelDescription.textContent = step.description;
    kernelCode.textContent = step.code;
    kernelFacts.replaceChildren(...step.facts.map((fact) => {
      const item = document.createElement("li");
      item.textContent = fact;
      return item;
    }));
    kernelSource.href = `${GITHUB_REPOSITORY}/blob/main/${step.source}`;
    document.getElementById("kernel-detail").setAttribute("aria-labelledby", `kernel-step-${index}`);
  }

  kernelButtons.forEach((button, index) => {
    button.addEventListener("click", () => activateKernelStep(index));
    button.addEventListener("keydown", (event) => {
      if (!["ArrowDown", "ArrowUp", "ArrowRight", "ArrowLeft", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      let nextIndex = index;
      if (event.key === "Home") nextIndex = 0;
      else if (event.key === "End") nextIndex = kernelButtons.length - 1;
      else if (["ArrowDown", "ArrowRight"].includes(event.key)) nextIndex = (index + 1) % kernelButtons.length;
      else nextIndex = (index - 1 + kernelButtons.length) % kernelButtons.length;
      activateKernelStep(nextIndex);
      kernelButtons[nextIndex].focus();
    });
  });

  /* ---------- 22 条合同 ---------- */
  const ruleContainer = document.getElementById("rule-clusters");

  function createRuleItem(rule) {
    const item = document.createElement("li");
    const number = document.createElement("span");
    number.className = rule.redline ? "rule-no is-redline" : "rule-no";
    number.textContent = `#${rule.no}`;
    const body = document.createElement("div");
    const name = document.createElement("strong");
    name.textContent = rule.name;
    const gist = document.createElement("p");
    gist.textContent = rule.gist;
    body.append(name, gist);
    item.append(number, body);
    return item;
  }

  function createRuleCluster(cluster) {
    const section = document.createElement("section");
    section.className = "rule-cluster";
    const heading = document.createElement("h3");
    heading.textContent = cluster.title;
    const count = document.createElement("span");
    count.textContent = LABELS[lang].rulesCount(cluster.rules.length);
    heading.append(count);
    const list = document.createElement("ol");
    list.className = "rule-list";
    list.append(...cluster.rules.map(createRuleItem));
    section.append(heading, list);
    return section;
  }

  function renderRules() {
    if (!ruleContainer) return;
    ruleContainer.replaceChildren(...content.rules[lang].map(createRuleCluster));
  }

  /* ---------- 复制代码 ---------- */
  const copyButton = document.getElementById("copy-code");
  if (copyButton) {
    copyButton.addEventListener("click", async () => {
      const labels = LABELS[lang];
      try {
        await navigator.clipboard.writeText(document.getElementById("code-sample").innerText);
        copyButton.textContent = labels.copied;
      } catch (error) {
        copyButton.textContent = labels.copyFailed;
      }
      window.setTimeout(() => {
        copyButton.textContent = LABELS[lang].copy;
      }, 2200);
    });
  }

  /* ---------- 语言切换 ---------- */
  function setLang(next) {
    lang = next;
    try {
      window.localStorage.setItem(STORAGE_KEY, lang);
    } catch (error) {
      /* 忽略存储失败 */
    }
    applyStrings();
    activateKernelStep(kernelIndex);
    renderRules();
  }

  const toggle = document.getElementById("lang-toggle");
  if (toggle) {
    toggle.addEventListener("click", () => setLang(lang === "zh" ? "en" : "zh"));
  }

  /* ---------- 启动 ---------- */
  captureOriginals();
  verifySourceText();
  applyStrings();
  if (kernelButtons.length === content.kernel[lang].length && kernelButtons.length > 0) {
    activateKernelStep(0);
  }
  renderRules();
})();
