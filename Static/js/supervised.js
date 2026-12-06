/* ==========================================================================
   Supervised Studio Controller (/supervised)
   - Two-pane client paradigm switching with URL sync (history.replaceState + popstate)
   - Model search, family grouping, keyboard navigation (ArrowUp/Down)
   - Single data-state panel (idle | loading | success | error), AbortController + stale guard
   - Session run cache with "Last run" chip, live elapsed seconds counter
   - Labeled 2x2 Confusion Matrix (counts + %) & session comparison pinning
   ========================================================================== */

(function (window, document) {
  'use strict';

  function init() {
    const root = document.getElementById('supervisedRoot');
    if (!root) return;

    const REQUIRED_IDS = [
      'clsRegistryJson', 'regRegistryJson', 'initialResultJson',
      'modelSearchInput', 'modelGroupList', 'activeModelType',
      'activeModelName', 'activeModelDesc', 'runSupervisedBtn',
      'pinCompareBtn', 'earlyWarningToggle', 'testSplitSelect',
      'resultsCard', 'loadingModelName', 'loadingElapsed',
      'supervisedErrorMsg', 'resFitTime', 'resSplit',
      'classificationResults', 'regressionResults'
    ];
    const missingIds = REQUIRED_IDS.filter(id => !document.getElementById(id));
    if (missingIds.length) {
      const msg = 'Supervised UI initialization failed — missing DOM elements: ' + missingIds.join(', ');
      console.error('[LearnLift/supervised]', msg);
      const errTarget = document.getElementById('resultsCard') || root;
      if (window.LearnLift && window.LearnLift.showErrorBanner) {
        window.LearnLift.showErrorBanner(errTarget, msg);
      }
      const fallbackMsg = document.getElementById('supervisedErrorMsg');
      if (fallbackMsg) fallbackMsg.textContent = msg;
      const card = document.getElementById('resultsCard');
      if (card && window.LearnLift && window.LearnLift.setPanelState) {
        window.LearnLift.setPanelState(card, 'error');
      }
      return;
    }

    const clsRegistry = JSON.parse(document.getElementById('clsRegistryJson').textContent || '{}');
    const regRegistry = JSON.parse(document.getElementById('regRegistryJson').textContent || '{}');
    const initialResult = JSON.parse(document.getElementById('initialResultJson').textContent || 'null');

    let modelType = root.getAttribute('data-model-type') || 'classification';
    let selectedModel = root.getAttribute('data-selected-model') || 'lr';
    const selectedModule = window.LEARNLIFT_MODULE || 'ALL';
    let lastResult = null;
    const pinnedRuns = [];
    const runCache = new Map();
    const tracker = window.LearnLift.createRequestTracker();
    let elapsedTimer = null;

    const searchInput = document.getElementById('modelSearchInput');
    const listHost = document.getElementById('modelGroupList');
    const activeBadge = document.getElementById('activeModelType');
    const activeName = document.getElementById('activeModelName');
    const activeDesc = document.getElementById('activeModelDesc');
    const runBtn = document.getElementById('runSupervisedBtn');
    const retryBtn = document.getElementById('retrySupervisedBtn');
    const pinBtn = document.getElementById('pinCompareBtn');
    const earlyToggle = document.getElementById('earlyWarningToggle');
    const splitSelect = document.getElementById('testSplitSelect');

    const resultsCard = document.getElementById('resultsCard');
    const loadingName = document.getElementById('loadingModelName');
    const loadingElapsed = document.getElementById('loadingElapsed');
    const errorMsgEl = document.getElementById('supervisedErrorMsg');
    const cachedBadge = document.getElementById('resCachedBadge');
    const ewBadge = document.getElementById('resEwBadge');

    const pinnedPanel = document.getElementById('pinnedComparePanel');
    const pinnedBody = document.getElementById('pinnedCompareBody');

    function currentRegistry() {
      return modelType === 'classification' ? clsRegistry : regRegistry;
    }

    function makeCacheKey(paradigm, model, split, ew) {
      return [
        paradigm || modelType,
        model || selectedModel,
        String(split !== undefined ? split : splitSelect.value),
        (ew !== undefined ? Boolean(ew) : Boolean(earlyToggle.checked)) ? '1' : '0',
        selectedModule
      ].join('|');
    }

    function stopElapsedTimer() {
      if (elapsedTimer) {
        window.clearInterval(elapsedTimer);
        elapsedTimer = null;
      }
    }

    function startElapsedTimer() {
      stopElapsedTimer();
      const startTs = Date.now();
      if (loadingElapsed) loadingElapsed.textContent = '0 s';
      elapsedTimer = window.setInterval(() => {
        const secs = Math.max(0, Math.floor((Date.now() - startTs) / 1000));
        if (loadingElapsed) loadingElapsed.textContent = secs + ' s';
      }, 1000);
    }

    function syncUrl(push) {
      const url = new URL(window.location.href);
      url.searchParams.set('type', modelType);
      url.searchParams.set('model', selectedModel);
      if (earlyToggle.checked) url.searchParams.set('early_warning', '1');
      else url.searchParams.delete('early_warning');
      if (push) {
        window.history.pushState({ type: modelType, model: selectedModel }, '', url.toString());
      } else {
        window.history.replaceState({ type: modelType, model: selectedModel }, '', url.toString());
      }
    }

    function updateActiveHeader() {
      const reg = currentRegistry();
      const info = reg[selectedModel];
      if (!info) return;
      activeBadge.textContent = info.type;
      activeName.textContent = info.name;
      activeDesc.textContent = info.desc;
    }

    function updatePinAvailability() {
      if (!pinBtn) return;
      const matchesCurrent = Boolean(
        lastResult &&
        lastResult.cacheKey === makeCacheKey() &&
        resultsCard.getAttribute('data-state') === 'success'
      );
      pinBtn.disabled = !matchesCurrent;
    }

    function syncSelectionState() {
      tracker.abort();
      stopElapsedTimer();
      window.LearnLift.setButtonLoading(runBtn, false);
      window.LearnLift.clearErrorBanner('resultsCard');

      const key = makeCacheKey();
      const cached = runCache.get(key);
      if (cached) {
        populateResults(cached.result, modelType, { fromCache: true, cacheKey: key });
        window.LearnLift.setPanelState(resultsCard, 'success');
      } else {
        lastResult = null;
        window.LearnLift.setPanelState(resultsCard, 'idle');
        updatePinAvailability();
      }
    }

    function renderModelList() {
      const reg = currentRegistry();
      const q = (searchInput.value || '').trim().toLowerCase();
      const byFamily = new Map();

      Object.keys(reg).forEach(key => {
        const m = reg[key];
        const hay = (m.name + ' ' + m.type + ' ' + m.desc).toLowerCase();
        if (q && !hay.includes(q)) return;
        if (!byFamily.has(m.type)) byFamily.set(m.type, []);
        byFamily.get(m.type).push({ key: key, name: m.name, type: m.type, desc: m.desc });
      });

      listHost.textContent = '';
      if (!byFamily.size) {
        const empty = document.createElement('p');
        empty.className = 'll-supporting-text';
        empty.textContent = 'No models match "' + searchInput.value + '".';
        listHost.appendChild(empty);
        return;
      }

      byFamily.forEach((items, family) => {
        const group = document.createElement('div');
        const label = document.createElement('div');
        label.className = 'll-family-title';
        label.textContent = family;
        group.appendChild(label);

        items.forEach(item => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.setAttribute('role', 'radio');
          const isActive = item.key === selectedModel;
          btn.setAttribute('aria-checked', String(isActive));
          btn.className = 'll-model-option' + (isActive ? ' active' : '');
          btn.textContent = item.name;
          btn.addEventListener('click', () => {
            if (selectedModel === item.key) return;
            selectedModel = item.key;
            renderModelList();
            updateActiveHeader();
            syncUrl(false);
            syncSelectionState();
          });
          group.appendChild(btn);
        });

        listHost.appendChild(group);
      });
    }

    listHost.addEventListener('keydown', event => {
      const opts = Array.from(listHost.querySelectorAll('.ll-model-option'));
      const idx = opts.indexOf(document.activeElement);
      if (idx === -1) return;
      if (event.key === 'ArrowDown') {
        event.preventDefault();
        const next = opts[(idx + 1) % opts.length];
        next.focus();
        next.click();
      } else if (event.key === 'ArrowUp') {
        event.preventDefault();
        const prev = opts[(idx - 1 + opts.length) % opts.length];
        prev.focus();
        prev.click();
      }
    });

    function populateResults(m, paradigm, opts) {
      const meta = opts || {};
      const cacheKey = meta.cacheKey || makeCacheKey(paradigm, m.key || selectedModel, splitSelect.value, m.early_warning);
      lastResult = Object.assign({}, m, { paradigm: paradigm, split: splitSelect.value, cacheKey: cacheKey });

      if (cachedBadge) cachedBadge.hidden = !meta.fromCache;
      if (ewBadge) ewBadge.hidden = !m.early_warning;

      document.getElementById('resFitTime').textContent = window.LearnLift.formatFitTime(m.fit_time_ms);
      const trNum = Number(m.train_samples || 0).toLocaleString();
      const teNum = Number(m.test_samples || 0).toLocaleString();
      document.getElementById('resSplit').textContent = 'Train ' + trNum + ' / Test ' + teNum;

      const clsSec = document.getElementById('classificationResults');
      const regSec = document.getElementById('regressionResults');

      if (paradigm === 'classification') {
        clsSec.hidden = false;
        regSec.hidden = true;

        const aucText = (m.auc === '--' || m.auc === null || Number.isNaN(Number(m.auc))) ? '--' : m.auc + '%';
        document.getElementById('resAucHero').textContent = aucText;
        document.getElementById('resAcc').textContent = m.acc + '%';
        document.getElementById('resF1').textContent = m.f1 + '%';
        document.getElementById('resPrec').textContent = m.prec + '%';
        document.getElementById('resRec').textContent = m.rec + '%';
        document.getElementById('resSpec').textContent = m.spec + '%';

        const tn = Number(m.tn || 0);
        const fp = Number(m.fp || 0);
        const fn = Number(m.fn || 0);
        const tp = Number(m.tp || 0);
        const total = Math.max(1, tn + fp + fn + tp);
        const pct = v => ((v / total) * 100).toFixed(1) + '%';

        document.getElementById('resCmTotal').textContent = String(total);
        document.getElementById('resTn').textContent = tn.toLocaleString();
        document.getElementById('resTnPct').textContent = pct(tn);
        document.getElementById('resFp').textContent = fp.toLocaleString();
        document.getElementById('resFpPct').textContent = pct(fp);
        document.getElementById('resFn').textContent = fn.toLocaleString();
        document.getElementById('resFnPct').textContent = pct(fn);
        document.getElementById('resTp').textContent = tp.toLocaleString();
        document.getElementById('resTpPct').textContent = pct(tp);

        const treeSec = document.getElementById('treeRulesSection');
        if (m.tree_rules) {
          treeSec.hidden = false;
          document.getElementById('resTreeRules').textContent = m.tree_rules;
        } else {
          treeSec.hidden = true;
        }
      } else {
        clsSec.hidden = true;
        regSec.hidden = false;

        document.getElementById('resR2Hero').textContent = String(m.r2);
        document.getElementById('resRmse').textContent = m.rmse + '%';
        document.getElementById('resMae').textContent = m.mae + '%';
        document.getElementById('resMse').textContent = String(m.mse);

        const coeffSec = document.getElementById('coefficientsSection');
        const coeffGrid = document.getElementById('resCoeffGrid');
        coeffGrid.textContent = '';

        if (m.top_coefficients && m.top_coefficients.length > 0) {
          coeffSec.hidden = false;
          m.top_coefficients.forEach(c => {
            const card = document.createElement('div');
            card.className = 'feature-card';
            const n = document.createElement('span');
            n.textContent = c.feature;
            const v = document.createElement('span');
            v.className = c.impact >= 0 ? 'text-success' : 'text-danger';
            v.textContent = (c.impact >= 0 ? '+' : '') + Number(c.impact).toFixed(2) + '%';
            card.appendChild(n);
            card.appendChild(v);
            coeffGrid.appendChild(card);
          });
        } else {
          coeffSec.hidden = true;
        }
      }
      updatePinAvailability();
    }

    function scrollResultsIfNeeded() {
      const rect = resultsCard.getBoundingClientRect();
      if (rect.top < 0 || rect.top > window.innerHeight - 80) {
        resultsCard.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }

    async function executeModel() {
      const req = tracker.next();
      const capturedType = modelType;
      const capturedModel = selectedModel;
      const capturedSplit = splitSelect.value;
      const capturedEw = earlyToggle.checked;
      const capturedKey = makeCacheKey(capturedType, capturedModel, capturedSplit, capturedEw);

      const reg = currentRegistry();
      const info = reg[capturedModel];
      loadingName.textContent = info ? info.name : capturedModel;
      window.LearnLift.clearErrorBanner('resultsCard');
      if (pinBtn) pinBtn.disabled = true;

      window.LearnLift.setPanelState(resultsCard, 'loading');
      window.LearnLift.setButtonLoading(runBtn, true);
      startElapsedTimer();

      try {
        const resData = await window.LearnLift.apiPost('/api/run-supervised', {
          type: capturedType,
          model: capturedModel,
          test_size: parseFloat(capturedSplit),
          early_warning: capturedEw,
          module: selectedModule
        }, { signal: req.signal });

        if (!tracker.isLatest(req.id) || capturedKey !== makeCacheKey()) return;

        runCache.set(capturedKey, { result: resData.result, paradigm: capturedType });
        populateResults(resData.result, capturedType, { fromCache: false, cacheKey: capturedKey });
        window.LearnLift.setPanelState(resultsCard, 'success');
        syncUrl(false);
        scrollResultsIfNeeded();
      } catch (err) {
        if (err && err.name === 'AbortError') return;
        if (!tracker.isLatest(req.id) || capturedKey !== makeCacheKey()) return;
        if (errorMsgEl) errorMsgEl.textContent = (err && err.message) || 'Model execution failed.';
        window.LearnLift.setPanelState(resultsCard, 'error');
        updatePinAvailability();
      } finally {
        if (tracker.isLatest(req.id)) {
          stopElapsedTimer();
          window.LearnLift.setButtonLoading(runBtn, false);
        }
      }
    }

    function renderPinnedRuns() {
      if (!pinnedRuns.length) {
        pinnedPanel.hidden = true;
        return;
      }
      pinnedPanel.hidden = false;
      pinnedBody.textContent = '';

      pinnedRuns.forEach(run => {
        const tr = document.createElement('tr');
        const cells = run.paradigm === 'classification'
          ? [
              run.name,
              'Classification',
              run.early_warning ? 'Day 60' : 'Full',
              Math.round(parseFloat(run.split) * 100) + '%',
              run.acc + '%',
              run.f1 + '%',
              run.auc === '--' ? '--' : run.auc + '%',
              window.LearnLift.formatFitTime(run.fit_time_ms)
            ]
          : [
              run.name,
              'Regression',
              run.early_warning ? 'Day 60' : 'Full',
              Math.round(parseFloat(run.split) * 100) + '%',
              'R² ' + run.r2,
              'RMSE ' + run.rmse + '%',
              'MAE ' + run.mae + '%',
              window.LearnLift.formatFitTime(run.fit_time_ms)
            ];
        cells.forEach(txt => {
          const td = document.createElement('td');
          td.textContent = txt;
          tr.appendChild(td);
        });
        pinnedBody.appendChild(tr);
      });
    }

    document.querySelectorAll('[data-paradigm]').forEach(btn => {
      btn.addEventListener('click', () => {
        const nextType = btn.getAttribute('data-paradigm');
        if (nextType === modelType) return;
        modelType = nextType;
        document.querySelectorAll('[data-paradigm]').forEach(b => {
          b.setAttribute('aria-selected', b === btn ? 'true' : 'false');
        });
        const reg = currentRegistry();
        if (!reg[selectedModel]) {
          selectedModel = Object.keys(reg)[0];
        }
        renderModelList();
        updateActiveHeader();
        syncUrl(false);
        syncSelectionState();
      });
    });

    searchInput.addEventListener('input', renderModelList);
    earlyToggle.addEventListener('change', () => {
      syncUrl(false);
      syncSelectionState();
    });
    splitSelect.addEventListener('change', syncSelectionState);
    runBtn.addEventListener('click', executeModel);
    if (retryBtn) retryBtn.addEventListener('click', executeModel);

    if (pinBtn) {
      pinBtn.addEventListener('click', () => {
        if (!lastResult || lastResult.cacheKey !== makeCacheKey()) return;
        pinnedRuns.unshift(lastResult);
        renderPinnedRuns();
        window.LearnLift.toast('Pinned ' + lastResult.name + ' to comparison table.', 'success');
      });
    }

    window.addEventListener('popstate', () => {
      const sp = new URLSearchParams(window.location.search);
      const qType = sp.get('type') === 'regression' ? 'regression' : 'classification';
      const reg = qType === 'classification' ? clsRegistry : regRegistry;
      const qModel = sp.get('model');
      modelType = qType;
      selectedModel = (qModel && reg[qModel]) ? qModel : Object.keys(reg)[0];
      earlyToggle.checked = sp.get('early_warning') === '1';

      document.querySelectorAll('[data-paradigm]').forEach(b => {
        b.setAttribute('aria-selected', b.getAttribute('data-paradigm') === modelType ? 'true' : 'false');
      });
      renderModelList();
      updateActiveHeader();
      syncSelectionState();
    });

    renderModelList();
    updateActiveHeader();
    if (initialResult) {
      const initKey = makeCacheKey(modelType, initialResult.key || selectedModel, splitSelect.value, initialResult.early_warning);
      runCache.set(initKey, { result: initialResult, paradigm: modelType });
      populateResults(initialResult, modelType, { fromCache: false, cacheKey: initKey });
      window.LearnLift.setPanelState(resultsCard, 'success');
    } else {
      window.LearnLift.setPanelState(resultsCard, 'idle');
      updatePinAvailability();
    }
  }

  document.addEventListener('DOMContentLoaded', init);
})(window, document);
