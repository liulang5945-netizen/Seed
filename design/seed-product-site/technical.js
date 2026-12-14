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
      const value = lang === "zh" ? originals.get(key) ?? dict[key].zh : dict[key].en;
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

  /* ---------- 原理图视图：3D 交互视图 / 结构图 ---------- */
  const viewTabs = Array.from(document.querySelectorAll(".schematic-tab"));
  const viewLens = document.getElementById("view-lens");
  const viewMap = document.getElementById("view-map");
  const lensCanvas = document.getElementById("lens-canvas");
  const lensLabels = Array.from(document.querySelectorAll("#lens-labels .lens-label"));
  const railButtons = Array.from(document.querySelectorAll(".lens-step"));
  const stageText = document.getElementById("lens-text");
  const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches ?? false;

  const leaderLines = new Map();
  const leaderDots = new Map();

  let lens = null;
  let lensRunning = false;
  let lensFrame = 0;
  let lensOnScreen = true;

  function placeLabels() {
    if (!lens) return;
    const anchors = lens.anchors();
    const stage = lensCanvas.parentElement;
    const stageWidth = stage.clientWidth;
    const items = lensLabels
      .map((label) => {
        const anchor = anchors.find((item) => item.id === label.dataset.anchor);
        if (!anchor) return null;
        const width = label.offsetWidth;
        const height = label.offsetHeight;
        const left = label.dataset.side !== "right";
        return {
          label,
          anchor,
          left,
          x: left ? 22 : stageWidth - 22 - width,
          y: anchor.y - height / 2,
          width,
          height,
        };
      })
      .filter(Boolean);

    // 同侧标签纵向去重叠
    [true, false].forEach((side) => {
      const column = items.filter((item) => item.left === side).sort((a, b) => a.y - b.y);
      for (let index = 1; index < column.length; index += 1) {
        const previous = column[index - 1];
        const current = column[index];
        if (current.y < previous.y + previous.height + 10) {
          current.y = previous.y + previous.height + 10;
        }
      }
    });

    lensLabels.forEach((label) => {
      label.style.opacity = "0";
    });
    items.forEach((item) => {
      item.label.style.opacity = "1";
      item.label.style.transform = `translate(${item.x.toFixed(1)}px, ${item.y.toFixed(1)}px)`;
      const line = leaderLines.get(item.label.dataset.anchor);
      if (line) {
        const fromX = item.left ? item.x + item.width : item.x;
        const fromY = item.y + item.height / 2;
        line.setAttribute("x1", fromX.toFixed(1));
        line.setAttribute("y1", fromY.toFixed(1));
        line.setAttribute("x2", item.anchor.x.toFixed(1));
        line.setAttribute("y2", item.anchor.y.toFixed(1));
        const dot = leaderDots.get(item.label.dataset.anchor);
        if (dot) {
          dot.setAttribute("cx", item.anchor.x.toFixed(1));
          dot.setAttribute("cy", item.anchor.y.toFixed(1));
        }
      }
    });
  }

  function renderLensOnce() {
    if (!lens) return;
    lens.update(0.6);
    lens.render();
    placeLabels();
  }

  function startLens() {
    if (!lens || lensRunning || reduceMotion || !lensOnScreen) return;
    lensRunning = true;
    let last = performance.now();
    const tick = (now) => {
      if (!lensRunning) return;
      const delta = Math.min(0.05, Math.max(0, (now - last) / 1000));
      last = now;
      lens.update(delta);
      lens.render();
      placeLabels();
      lensFrame = window.requestAnimationFrame(tick);
    };
    lensFrame = window.requestAnimationFrame(tick);
  }

  function stopLens() {
    lensRunning = false;
    window.cancelAnimationFrame(lensFrame);
  }

  function resizeLens() {
    if (!lens || !lensCanvas) return;
    const stage = lensCanvas.parentElement;
    const rect = stage.getBoundingClientRect();
    const ratio = Math.min(2, window.devicePixelRatio || 1);
    lens.resize(Math.max(320, rect.width), lensCanvas.clientHeight || 520, ratio);
    renderLensOnce();
  }

  function activateView(name) {
    viewTabs.forEach((tab) => {
      const selected = tab.dataset.view === name;
      tab.setAttribute("aria-selected", String(selected));
      tab.tabIndex = selected ? 0 : -1;
    });
    const showLens = name === "lens" && Boolean(lens);
    if (viewLens) viewLens.hidden = !showLens;
    if (viewMap) viewMap.hidden = showLens;
    if (showLens) {
      resizeLens();
      startLens();
    } else {
      stopLens();
    }
  }

  viewTabs.forEach((tab, index) => {
    tab.addEventListener("click", () => activateView(tab.dataset.view));
    tab.addEventListener("keydown", (event) => {
      if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
      event.preventDefault();
      let nextIndex = index;
      if (event.key === "Home") nextIndex = 0;
      else if (event.key === "End") nextIndex = viewTabs.length - 1;
      else nextIndex = (index + (event.key === "ArrowRight" ? 1 : viewTabs.length - 1)) % viewTabs.length;
      activateView(viewTabs[nextIndex].dataset.view);
      viewTabs[nextIndex].focus();
    });
  });

  railButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const focus = button.dataset.focus;
      railButtons.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
      if (lens) lens.setFocus(focus);
      if (stageText) {
        stageText.setAttribute("data-i18n", `lens.text.${focus}`);
        applyStrings();
      }
      renderLensOnce();
    });
  });

  function mountLens() {
    if (!lensCanvas || !window.SiteLens) return false;
    try {
      lens = window.SiteLens.create(lensCanvas);
    } catch (error) {
      console.warn("[lens] WebGL 初始化失败", error);
      lens = null;
    }
    if (!lens) {
      const fallback = document.getElementById("lens-fallback");
      if (fallback) fallback.hidden = false;
      return false;
    }
    const svgNS = "http://www.w3.org/2000/svg";
    const overlay = document.createElementNS(svgNS, "svg");
    overlay.setAttribute("class", "lens-leaders");
    overlay.setAttribute("aria-hidden", "true");
    lensLabels.forEach((label) => {
      const id = label.dataset.anchor;
      const line = document.createElementNS(svgNS, "line");
      const dot = document.createElementNS(svgNS, "circle");
      dot.setAttribute("r", "2.6");
      overlay.append(line, dot);
      leaderLines.set(id, line);
      leaderDots.set(id, dot);
    });
    lensCanvas.parentElement.append(overlay);

    window.addEventListener("resize", resizeLens);
    if (typeof IntersectionObserver === "function") {
      const observer = new IntersectionObserver((entries) => {
        lensOnScreen = entries.some((entry) => entry.isIntersecting);
        if (lensOnScreen) startLens();
        else stopLens();
      }, { threshold: 0.05 });
      observer.observe(viewLens);
    }
    return true;
  }

  /* ---------- 启动 ---------- */
  captureOriginals();
  verifySourceText();
  applyStrings();
  if (kernelButtons.length === content.kernel[lang].length && kernelButtons.length > 0) {
    activateKernelStep(0);
  }
  renderRules();
  if (mountLens()) {
    activateView("lens");
  }
})();
