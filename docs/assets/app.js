/* ==========================================================================
   AI Agent Builder — Interactive Capstone Learning Portal
   Shared interactivity: theme toggle, chapter progress, copy buttons,
   interactive quiz engine, checklist persistence, and mobile sidebar.
   ========================================================================== */

(function () {
  "use strict";

  const THEME_KEY = "agent-portal-theme";
  const COMPLETED_KEY = "agent-portal-completed";
  const CHECKLIST_KEY = "agent-portal-checklist";
  const TOTAL_CHAPTERS = 11;

  /* ------------------------------------------------------------------
     Safe localStorage helpers (handles restricted file:// contexts)
     ------------------------------------------------------------------ */
  function readStorage(key, fallback) {
    try {
      const raw = window.localStorage.getItem(key);
      return raw ? JSON.parse(raw) : fallback;
    } catch {
      return fallback;
    }
  }

  function writeStorage(key, value) {
    try {
      window.localStorage.setItem(key, JSON.stringify(value));
    } catch {
      // Ignore quota / privacy errors
    }
  }

  function readTheme() {
    try {
      return window.localStorage.getItem(THEME_KEY);
    } catch {
      return null;
    }
  }

  function writeTheme(theme) {
    try {
      window.localStorage.setItem(THEME_KEY, theme);
    } catch {
      // Ignore
    }
  }

  /* ------------------------------------------------------------------
     Theme Toggle (Light / Dark)
     ------------------------------------------------------------------ */
  function applyTheme(theme) {
    document.documentElement.setAttribute("data-theme", theme);
    const buttons = document.querySelectorAll("[data-theme-toggle]");
    buttons.forEach((btn) => {
      const isDark = theme === "dark";
      btn.setAttribute("aria-label", isDark ? "Switch to light mode" : "Switch to dark mode");
      btn.setAttribute("title", isDark ? "Switch to light mode" : "Switch to dark mode");
      const labelEl = btn.querySelector(".theme-label");
      const iconEl = btn.querySelector(".theme-icon");
      if (labelEl) labelEl.textContent = isDark ? "Light" : "Dark";
      if (iconEl) iconEl.textContent = isDark ? "☀" : "☾";
    });
  }

  function initTheme() {
    const saved = readTheme();
    const preferred =
      saved ||
      (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
        ? "dark"
        : "light");
    applyTheme(preferred);

    document.querySelectorAll("[data-theme-toggle]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme") || "light";
        const next = current === "dark" ? "light" : "dark";
        writeTheme(next);
        applyTheme(next);
      });
    });
  }

  /* ------------------------------------------------------------------
     Chapter Completion & Progress Bar
     ------------------------------------------------------------------ */
  function getCompletedChapters() {
    const list = readStorage(COMPLETED_KEY, []);
    return Array.isArray(list) ? list : [];
  }

  function setChapterCompleted(chapterId, completed) {
    const set = new Set(getCompletedChapters());
    if (completed) {
      set.add(chapterId);
    } else {
      set.delete(chapterId);
    }
    writeStorage(COMPLETED_KEY, Array.from(set).sort());
    syncProgressUI();
  }

  function syncProgressUI() {
    const completed = new Set(getCompletedChapters());
    const count = completed.size;
    const pct = Math.min(100, Math.round((count / TOTAL_CHAPTERS) * 100));

    // Sidebar progress bar & count
    document.querySelectorAll("[data-progress-fill]").forEach((el) => {
      el.style.width = `${pct}%`;
    });
    document.querySelectorAll("[data-progress-count]").forEach((el) => {
      el.textContent = `${count} / ${TOTAL_CHAPTERS}`;
    });

    // Sidebar nav items
    document.querySelectorAll(".nav-link[data-chapter]").forEach((link) => {
      const id = link.getAttribute("data-chapter");
      const numEl = link.querySelector(".nav-num");
      if (completed.has(id)) {
        link.classList.add("is-completed");
        if (numEl && !numEl.dataset.orig) numEl.dataset.orig = numEl.textContent;
        if (numEl) numEl.textContent = "✓";
      } else {
        link.classList.remove("is-completed");
        if (numEl && numEl.dataset.orig) numEl.textContent = numEl.dataset.orig;
      }
    });

    // Index roadmap cards
    document.querySelectorAll(".roadmap-card[data-chapter]").forEach((card) => {
      const id = card.getAttribute("data-chapter");
      const status = card.querySelector(".roadmap-status");
      const cta = card.querySelector(".roadmap-cta");
      if (completed.has(id)) {
        card.classList.add("is-completed");
        if (status) status.textContent = "✓ Completed";
        if (cta) cta.textContent = "Review chapter →";
      } else {
        card.classList.remove("is-completed");
        if (status && status.dataset.default) status.textContent = status.dataset.default;
        if (cta && cta.dataset.default) cta.textContent = cta.dataset.default;
      }
    });

    // Chapter page completion checkbox
    const checkbox = document.querySelector("[data-complete-chapter]");
    if (checkbox) {
      const id = checkbox.getAttribute("data-complete-chapter");
      const isDone = completed.has(id);
      checkbox.checked = isDone;
      const bar = checkbox.closest(".completion-bar");
      if (bar) bar.classList.toggle("is-completed", isDone);
    }
  }

  function initProgress() {
    document.querySelectorAll(".roadmap-status").forEach((el) => {
      el.dataset.default = el.textContent;
    });
    document.querySelectorAll(".roadmap-cta").forEach((el) => {
      el.dataset.default = el.textContent;
    });

    const checkbox = document.querySelector("[data-complete-chapter]");
    if (checkbox) {
      checkbox.addEventListener("change", () => {
        const id = checkbox.getAttribute("data-complete-chapter");
        setChapterCompleted(id, checkbox.checked);
      });
    }

    syncProgressUI();
  }

  /* ------------------------------------------------------------------
     Capstone Checklist Persistence (Chapter 6)
     ------------------------------------------------------------------ */
  function initChecklists() {
    const boxes = document.querySelectorAll("[data-checklist-id]");
    if (!boxes.length) return;

    const saved = readStorage(CHECKLIST_KEY, {});
    boxes.forEach((box) => {
      const id = box.getAttribute("data-checklist-id");
      if (saved[id]) box.checked = true;
      box.addEventListener("change", () => {
        const next = readStorage(CHECKLIST_KEY, {});
        next[id] = box.checked;
        writeStorage(CHECKLIST_KEY, next);
      });
    });
  }

  /* ------------------------------------------------------------------
     Copy-to-Clipboard Buttons on all <pre><code> blocks
     ------------------------------------------------------------------ */
  async function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {
        // Fallback below
      }
    }
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try {
      ok = document.execCommand("copy");
    } catch {
      ok = false;
    }
    document.body.removeChild(ta);
    return ok;
  }

  function initCopyButtons() {
    document.querySelectorAll("pre").forEach((pre) => {
      const code = pre.querySelector("code");
      if (!code) return;

      // Avoid duplicating buttons
      const block = pre.closest(".code-block");
      const existing = block ? block.querySelector(".copy-btn") : pre.querySelector(".copy-btn");
      if (existing) return;

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "copy-btn";
      btn.textContent = "Copy";
      btn.setAttribute("aria-label", "Copy code to clipboard");

      btn.addEventListener("click", async () => {
        const ok = await copyText(code.textContent);
        if (ok) {
          btn.textContent = "Copied!";
          btn.classList.add("copied");
          setTimeout(() => {
            btn.textContent = "Copy";
            btn.classList.remove("copied");
          }, 1800);
        } else {
          btn.textContent = "Failed";
          setTimeout(() => {
            btn.textContent = "Copy";
          }, 1500);
        }
      });

      const header = block ? block.querySelector(".code-header") : null;
      if (header) {
        header.appendChild(btn);
      } else {
        pre.classList.add("standalone");
        pre.appendChild(btn);
      }
    });
  }

  /* ------------------------------------------------------------------
     Generic Interactive Quiz Engine
     Driven by data-quiz, data-answer, data-explanation attributes.
     ------------------------------------------------------------------ */
  function initQuizzes() {
    document.querySelectorAll(".quiz-section").forEach((section) => {
      const cards = section.querySelectorAll(".quiz-card[data-quiz]");
      const scoreEl = section.querySelector(".quiz-score");
      const state = new Map();

      function updateScore() {
        if (!scoreEl) return;
        let correctCount = 0;
        state.forEach((v) => {
          if (v) correctCount += 1;
        });
        scoreEl.textContent = `Score: ${correctCount} / ${cards.length}`;
      }

      cards.forEach((card) => {
        const answer = (card.getAttribute("data-answer") || "").trim().toLowerCase();
        const explanation = card.getAttribute("data-explanation") || "";
        const options = card.querySelectorAll(".quiz-option[data-option]");
        const feedback = card.querySelector(".quiz-feedback");
        const quizId = card.getAttribute("data-quiz");

        function resetCard() {
          options.forEach((opt) => {
            opt.disabled = false;
            opt.classList.remove("correct", "incorrect");
          });
          if (feedback) {
            feedback.classList.remove("show", "correct", "incorrect");
            feedback.innerHTML = "";
          }
          state.delete(quizId);
          updateScore();
        }

        options.forEach((opt) => {
          opt.addEventListener("click", () => {
            const chosen = (opt.getAttribute("data-option") || "").trim().toLowerCase();
            const isCorrect = chosen === answer;

            options.forEach((btn) => {
              btn.disabled = true;
              const optKey = (btn.getAttribute("data-option") || "").trim().toLowerCase();
              if (optKey === answer) {
                btn.classList.add("correct");
              } else if (btn === opt && !isCorrect) {
                btn.classList.add("incorrect");
              }
            });

            if (feedback) {
              feedback.className = `quiz-feedback show ${isCorrect ? "correct" : "incorrect"}`;
              const statusLabel = isCorrect ? "Correct!" : "Not quite.";
              feedback.innerHTML = `<strong>${statusLabel}</strong> ${explanation}`;

              const resetBtn = document.createElement("button");
              resetBtn.type = "button";
              resetBtn.className = "quiz-reset";
              resetBtn.textContent = "Try again";
              resetBtn.addEventListener("click", resetCard);
              feedback.appendChild(document.createElement("br"));
              feedback.appendChild(resetBtn);
            }

            state.set(quizId, isCorrect);
            updateScore();
          });
        });
      });

      updateScore();
    });
  }

  /* ------------------------------------------------------------------
     Mobile Sidebar Drawer
     ------------------------------------------------------------------ */
  function initMobileSidebar() {
    const sidebar = document.querySelector(".sidebar");
    const backdrop = document.querySelector(".sidebar-backdrop");
    const toggleBtn = document.querySelector("[data-sidebar-toggle]");

    if (!sidebar || !toggleBtn) return;

    function openSidebar() {
      sidebar.classList.add("open");
      if (backdrop) backdrop.classList.add("open");
      toggleBtn.setAttribute("aria-expanded", "true");
    }

    function closeSidebar() {
      sidebar.classList.remove("open");
      if (backdrop) backdrop.classList.remove("open");
      toggleBtn.setAttribute("aria-expanded", "false");
    }

    toggleBtn.addEventListener("click", () => {
      if (sidebar.classList.contains("open")) {
        closeSidebar();
      } else {
        openSidebar();
      }
    });

    if (backdrop) {
      backdrop.addEventListener("click", closeSidebar);
    }

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") closeSidebar();
    });
  }

  /* ------------------------------------------------------------------
     Boot
     ------------------------------------------------------------------ */
  document.addEventListener("DOMContentLoaded", () => {
    initTheme();
    initProgress();
    initChecklists();
    initCopyButtons();
    initQuizzes();
    initMobileSidebar();
  });
})();
