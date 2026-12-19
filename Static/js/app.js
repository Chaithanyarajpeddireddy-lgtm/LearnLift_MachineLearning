/* ==========================================================================
   LearnLift Core Client Runtime
   - apiPost() with error extraction & AbortSignal support
   - Toast & inline error banner helpers (replacing alert())
   - Button loading states & AbortController request tracking
   - Safe icon rendering (Lucide stroke SVG), mobile drawer, popover & Ctrl+K
   ========================================================================== */

(function (window, document) {
  'use strict';

  const ICON_PATHS = {
    'sun': '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/><path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/><path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/><path d="m19.07 4.93-1.41 1.41"/>',
    'moon': '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    'x': '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
    'alert-circle': '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
    'alert-triangle': '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    'check-circle': '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>',
    'info': '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    'arrow-right': '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>'
  };

  function createIconSvg(name, size) {
    const svgNS = 'http://www.w3.org/2000/svg';
    const svg = document.createElementNS(svgNS, 'svg');
    const px = size || 16;
    svg.setAttribute('viewBox', '0 0 24 24');
    svg.setAttribute('width', String(px));
    svg.setAttribute('height', String(px));
    svg.setAttribute('class', 'll-icon' + (px <= 16 ? ' ll-icon-sm' : ''));
    svg.setAttribute('aria-hidden', 'true');
    svg.innerHTML = ICON_PATHS[name] || ICON_PATHS['info'];
    return svg;
  }

  async function apiPost(url, body, options) {
    const opts = options || {};
    const response = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {}),
      signal: opts.signal
    });

    let data = null;
    try {
      data = await response.json();
    } catch (_err) {
      throw new Error('Server returned an unreadable response (' + response.status + ')');
    }

    if (!response.ok || (data && data.status === 'error')) {
      throw new Error((data && data.message) || ('Request failed with status ' + response.status));
    }

    return data;
  }

  function toast(message, variant) {
    const region = document.getElementById('llToastRegion');
    if (!region) return;

    const kind = variant || 'info';
    const item = document.createElement('div');
    item.className = 'll-toast ' + kind;
    item.setAttribute('role', kind === 'error' ? 'alert' : 'status');

    const iconName = kind === 'error'
      ? 'alert-circle'
      : kind === 'warning'
        ? 'alert-triangle'
        : kind === 'success'
          ? 'check-circle'
          : 'info';

    item.appendChild(createIconSvg(iconName, 16));

    const msgEl = document.createElement('div');
    msgEl.className = 'll-toast-msg';
    msgEl.textContent = String(message || 'Unexpected event');
    item.appendChild(msgEl);

    const closeBtn = document.createElement('button');
    closeBtn.type = 'button';
    closeBtn.className = 'll-toast-close';
    closeBtn.setAttribute('aria-label', 'Dismiss notification');
    closeBtn.appendChild(createIconSvg('x', 16));
    closeBtn.addEventListener('click', function () {
      item.remove();
    });
    item.appendChild(closeBtn);

    region.appendChild(item);
    window.setTimeout(function () {
      if (item.parentNode) item.remove();
    }, 6000);
  }

  function showErrorBanner(targetOrId, message) {
    const host = typeof targetOrId === 'string'
      ? document.getElementById(targetOrId)
      : targetOrId;

    if (!host) {
      toast(message, 'error');
      return;
    }

    let banner = host.querySelector(':scope > .ll-error-banner');
    if (!banner) {
      banner = document.createElement('div');
      banner.className = 'll-error-banner';
      banner.setAttribute('role', 'alert');

      const main = document.createElement('div');
      main.className = 'll-error-banner-main';
      main.appendChild(createIconSvg('alert-circle', 16));

      const textSpan = document.createElement('span');
      textSpan.className = 'll-error-banner-text';
      main.appendChild(textSpan);

      const dismissBtn = document.createElement('button');
      dismissBtn.type = 'button';
      dismissBtn.className = 'll-toast-close';
      dismissBtn.setAttribute('aria-label', 'Dismiss error');
      dismissBtn.appendChild(createIconSvg('x', 16));
      dismissBtn.addEventListener('click', function () {
        banner.hidden = true;
      });

      banner.appendChild(main);
      banner.appendChild(dismissBtn);
      host.prepend(banner);
    }

    const txt = banner.querySelector('.ll-error-banner-text');
    if (txt) txt.textContent = String(message || 'Request failed');
    banner.hidden = false;
  }

  function formatFitTime(ms) {
    const num = Number(ms);
    if (Number.isNaN(num)) return '--';
    if (num >= 1000) return (num / 1000).toFixed(1) + ' s';
    return Math.round(num) + ' ms';
  }

  function setPanelState(containerOrId, state) {
    const el = typeof containerOrId === 'string'
      ? document.getElementById(containerOrId)
      : containerOrId;
    if (!el) return null;
    el.setAttribute('data-state', state);
    el.setAttribute('aria-busy', state === 'loading' ? 'true' : 'false');
    if (!el.hasAttribute('aria-live')) {
      el.setAttribute('aria-live', 'polite');
    }
    return el;
  }

  function clearErrorBanner(targetOrId) {
    const host = typeof targetOrId === 'string'
      ? document.getElementById(targetOrId)
      : targetOrId;
    if (!host) return;
    const banner = host.querySelector(':scope > .ll-error-banner');
    if (banner) banner.hidden = true;
  }

  function setButtonLoading(btn, isLoading) {
    if (!btn) return;
    btn.disabled = Boolean(isLoading);
    btn.classList.toggle('is-loading', Boolean(isLoading));
    btn.setAttribute('aria-busy', isLoading ? 'true' : 'false');

    if (isLoading && !btn.querySelector('.ll-btn-spinner')) {
      const spinner = document.createElement('span');
      spinner.className = 'll-btn-spinner';
      spinner.setAttribute('aria-hidden', 'true');
      btn.prepend(spinner);
    }
  }

  function createRequestTracker() {
    let controller = null;
    let counter = 0;

    return {
      next: function () {
        if (controller) controller.abort();
        controller = new AbortController();
        counter += 1;
        return { id: counter, signal: controller.signal };
      },
      isLatest: function (id) {
        return id === counter;
      },
      abort: function () {
        if (controller) controller.abort();
        controller = null;
      }
    };
  }

  function mapRiskDisplayLabel(tierClass, fallbackText) {
    if (tierClass === 'success') return 'On track';
    if (tierClass === 'warning') return 'Borderline';
    if (tierClass === 'danger') return 'Needs support';
    return fallbackText || 'Pending';
  }

  function initTabs(tablistEl) {
    if (!tablistEl) return;
    const tabs = Array.from(tablistEl.querySelectorAll('[role="tab"]'));
    if (!tabs.length) return;

    tablistEl.addEventListener('keydown', function (event) {
      const idx = tabs.indexOf(document.activeElement);
      if (idx === -1) return;

      let nextIdx = idx;
      if (event.key === 'ArrowRight') nextIdx = (idx + 1) % tabs.length;
      else if (event.key === 'ArrowLeft') nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (event.key === 'Home') nextIdx = 0;
      else if (event.key === 'End') nextIdx = tabs.length - 1;
      else return;

      event.preventDefault();
      tabs[nextIdx].focus();
      tabs[nextIdx].click();
    });
  }

  function updateThemeToggleUI(theme) {
    const btn = document.getElementById('themeToggle');
    if (!btn) return;

    const isDark = theme === 'dark';
    btn.setAttribute('aria-pressed', String(isDark));
    btn.setAttribute('aria-label', isDark ? 'Switch to light theme' : 'Switch to dark theme');

    const label = btn.querySelector('.ll-theme-label');
    if (label) label.textContent = isDark ? 'Light' : 'Dark';

    const iconSlot = btn.querySelector('.ll-theme-icon');
    if (iconSlot) {
      iconSlot.textContent = '';
      iconSlot.appendChild(createIconSvg(isDark ? 'sun' : 'moon', 16));
    }
  }

  function applyTheme(nextTheme) {
    const root = document.documentElement;
    root.setAttribute('data-theme', nextTheme);
    root.classList.toggle('dark', nextTheme === 'dark');
    try {
      localStorage.setItem('theme', nextTheme);
    } catch (_err) {
      /* ignore storage access errors */
    }
    updateThemeToggleUI(nextTheme);
    window.dispatchEvent(new CustomEvent('learnlift:themechange', { detail: { theme: nextTheme } }));
  }

  function initThemeToggle() {
    const current = document.documentElement.getAttribute('data-theme') || 'light';
    updateThemeToggleUI(current);

    const btn = document.getElementById('themeToggle');
    if (!btn) return;
    btn.addEventListener('click', function () {
      const cur = document.documentElement.getAttribute('data-theme') || 'light';
      applyTheme(cur === 'dark' ? 'light' : 'dark');
    });
  }

  function getFocusable(container) {
    return Array.from(
      container.querySelectorAll('a[href], button:not([disabled]), input:not([disabled]), select:not([disabled]), [tabindex]:not([tabindex="-1"])')
    );
  }

  function initMobileSidebar() {
    const sidebar = document.getElementById('llSidebar');
    const openBtn = document.getElementById('llMenuToggle');
    const closeBtn = document.getElementById('llDrawerClose');
    const backdrop = document.getElementById('llBackdrop');
    if (!sidebar || !openBtn || !backdrop) return;

    let lastFocused = null;

    function closeMenu() {
      sidebar.classList.remove('is-open');
      backdrop.hidden = true;
      openBtn.setAttribute('aria-expanded', 'false');
      if (lastFocused && typeof lastFocused.focus === 'function') {
        lastFocused.focus();
      }
    }

    function openMenu() {
      lastFocused = document.activeElement;
      sidebar.classList.add('is-open');
      backdrop.hidden = false;
      openBtn.setAttribute('aria-expanded', 'true');
      if (closeBtn) closeBtn.focus();
    }

    openBtn.addEventListener('click', openMenu);
    if (closeBtn) closeBtn.addEventListener('click', closeMenu);
    backdrop.addEventListener('click', closeMenu);

    document.addEventListener('keydown', function (event) {
      if (!sidebar.classList.contains('is-open')) return;
      if (event.key === 'Escape') {
        event.preventDefault();
        closeMenu();
        return;
      }
      if (event.key === 'Tab') {
        const focusables = getFocusable(sidebar);
        if (!focusables.length) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (event.shiftKey && document.activeElement === first) {
          event.preventDefault();
          last.focus();
        } else if (!event.shiftKey && document.activeElement === last) {
          event.preventDefault();
          first.focus();
        }
      }
    });
  }

  function initDataSourcePopover() {
    const trigger = document.getElementById('llSourceChip');
    const popover = document.getElementById('llSourcePopover');
    if (!trigger || !popover) return;

    function setOpen(open) {
      popover.hidden = !open;
      trigger.setAttribute('aria-expanded', String(open));
    }

    trigger.addEventListener('click', function (event) {
      event.stopPropagation();
      setOpen(popover.hidden);
    });

    document.addEventListener('click', function (event) {
      if (!popover.hidden && !popover.contains(event.target) && event.target !== trigger) {
        setOpen(false);
      }
    });

    document.addEventListener('keydown', function (event) {
      if (event.key === 'Escape' && !popover.hidden) {
        setOpen(false);
        trigger.focus();
      }
    });
  }

  function initCommandPalette() {
    const overlay = document.getElementById('llCmdOverlay');
    const input = document.getElementById('llCmdInput');
    const list = document.getElementById('llCmdList');
    const openBtn = document.getElementById('llCmdTrigger');
    if (!overlay || !input || !list) return;

    const moduleParam = window.LEARNLIFT_MODULE && window.LEARNLIFT_MODULE !== 'ALL'
      ? '?module=' + encodeURIComponent(window.LEARNLIFT_MODULE)
      : '';

    const items = [
      { label: 'Overview dashboard', group: 'Data pipeline', href: '/' + moduleParam },
      { label: 'Dataset explorer', group: 'Data pipeline', href: '/dataset' + moduleParam },
      { label: 'Pre-processing', group: 'Data pipeline', href: '/preprocessing' + moduleParam },
      { label: 'EDA analytics', group: 'Data pipeline', href: '/eda' + moduleParam },
      { label: 'Visualizations', group: 'Data pipeline', href: '/visualization' + moduleParam },
      { label: 'How it works', group: 'Data pipeline', href: '/how-it-works' + moduleParam },
      { label: 'Supervised models', group: 'Models', href: '/supervised' + moduleParam },
      { label: 'Supervised classification', group: 'Models', href: '/supervised?type=classification' },
      { label: 'Supervised regression', group: 'Models', href: '/supervised?type=regression' },
      { label: 'Unsupervised clustering & manifolds', group: 'Models', href: '/unsupervised' + moduleParam },
      { label: 'Hyperparameter tuning playground', group: 'Models', href: '/playground' + moduleParam },
      { label: 'Analytics leaderboard', group: 'Models', href: '/analytics' + moduleParam },
      { label: 'What-if study simulator', group: 'Student tools', href: '/simulator' },
      { label: 'Single student predictor', group: 'Student tools', href: '/predict' },
      { label: 'Cohort roster analyzer', group: 'Student tools', href: '/batch' + moduleParam }
    ];

    let selectedIndex = 0;
    let lastActive = null;

    function renderList(query) {
      const q = (query || '').trim().toLowerCase();
      const filtered = items.filter(function (it) {
        return !q || it.label.toLowerCase().includes(q) || it.group.toLowerCase().includes(q);
      });
      if (selectedIndex >= filtered.length) selectedIndex = 0;

      list.textContent = '';
      if (!filtered.length) {
        const empty = document.createElement('div');
        empty.className = 'll-cmd-group';
        empty.style.padding = '12px';
        empty.textContent = 'No matching view';
        list.appendChild(empty);
        return filtered;
      }

      filtered.forEach(function (item, idx) {
        const btn = document.createElement('button');
        btn.type = 'button';
        btn.className = 'll-cmd-item' + (idx === selectedIndex ? ' is-selected' : '');

        const left = document.createElement('span');
        left.textContent = item.label;
        const right = document.createElement('span');
        right.className = 'll-cmd-group';
        right.textContent = item.group;

        btn.appendChild(left);
        btn.appendChild(right);
        btn.addEventListener('click', function () {
          window.location.href = item.href;
        });
        list.appendChild(btn);
      });
      return filtered;
    }

    function openPalette() {
      lastActive = document.activeElement;
      overlay.hidden = false;
      input.value = '';
      selectedIndex = 0;
      renderList('');
      input.focus();
    }

    function closePalette() {
      overlay.hidden = true;
      if (lastActive && typeof lastActive.focus === 'function') lastActive.focus();
    }

    if (openBtn) openBtn.addEventListener('click', openPalette);

    overlay.addEventListener('click', function (event) {
      if (event.target === overlay) closePalette();
    });

    input.addEventListener('input', function () {
      selectedIndex = 0;
      renderList(input.value);
    });

    input.addEventListener('keydown', function (event) {
      const buttons = list.querySelectorAll('.ll-cmd-item');
      if (event.key === 'ArrowDown') {
        event.preventDefault();
        if (buttons.length) {
          selectedIndex = (selectedIndex + 1) % buttons.length;
          renderList(input.value);
        }
      } else if (event.key === 'ArrowUp') {
        event.preventDefault();
        if (buttons.length) {
          selectedIndex = (selectedIndex - 1 + buttons.length) % buttons.length;
          renderList(input.value);
        }
      } else if (event.key === 'Enter' && buttons[selectedIndex]) {
        event.preventDefault();
        buttons[selectedIndex].click();
      } else if (event.key === 'Escape') {
        event.preventDefault();
        closePalette();
      }
    });

    document.addEventListener('keydown', function (event) {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        if (overlay.hidden) openPalette();
        else closePalette();
      }
    });
  }

  function readGlobalModule() {
    const el = document.getElementById('globalContextJson');
    if (el) {
      try {
        const data = JSON.parse(el.textContent || '{}');
        if (data && data.module) return String(data.module);
      } catch (_err) {}
    }
    return window.LEARNLIFT_MODULE || 'ALL';
  }

  window.LEARNLIFT_MODULE = readGlobalModule();

  function changeGlobalModule(moduleId) {
    const url = new URL(window.location.href);
    url.searchParams.set('module', moduleId);
    window.location.href = url.toString();
  }

  document.addEventListener('DOMContentLoaded', function () {
    window.LEARNLIFT_MODULE = readGlobalModule();
    const modSelect = document.getElementById('globalModuleSelect');
    if (modSelect) {
      modSelect.addEventListener('change', function () {
        changeGlobalModule(modSelect.value);
      });
    }
    initThemeToggle();
    initMobileSidebar();
    initDataSourcePopover();
    initCommandPalette();
  });

  window.changeGlobalModule = changeGlobalModule;
  window.LearnLift = {
    apiPost: apiPost,
    toast: toast,
    showErrorBanner: showErrorBanner,
    clearErrorBanner: clearErrorBanner,
    setPanelState: setPanelState,
    formatFitTime: formatFitTime,
    setButtonLoading: setButtonLoading,
    createRequestTracker: createRequestTracker,
    createIconSvg: createIconSvg,
    mapRiskDisplayLabel: mapRiskDisplayLabel,
    initTabs: initTabs
  };
})(window, document);
