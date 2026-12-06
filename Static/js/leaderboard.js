/* ==========================================================================
   Leaderboard Controller (/analytics)
   - Reads initial benchmark or live rows cleanly
   - Client-side search, family filter, column sorting, best-value highlighting
   - On-demand POST /api/analytics-live without blocking initial page load
   ========================================================================== */

(function (window, document) {
  'use strict';

  function init() {
    const root = document.getElementById('leaderboardRoot');
    if (!root) return;

    const moduleId = window.LEARNLIFT_MODULE || 'ALL';
    let earlyWarning = root.getAttribute('data-early-warning') === 'true';
    let sourceMode = root.getAttribute('data-source') || 'benchmark';
    const liveTracker = window.LearnLift.createRequestTracker();

    let clsRows = JSON.parse(document.getElementById('clsInitialData').textContent || '[]');
    let regRows = JSON.parse(document.getElementById('regInitialData').textContent || '[]');
    let clsSort = { key: 'auc', dir: 'desc' };
    let regSort = { key: 'r2', dir: 'desc' };

    const searchEl = document.getElementById('lbSearch');
    const familyEl = document.getElementById('lbFamilyFilter');
    const clsTbody = document.getElementById('clsTableBody');
    const regTbody = document.getElementById('regTableBody');
    const liveControls = document.getElementById('liveEvalBar');
    const runLiveBtn = document.getElementById('runLiveAnalyticsBtn');
    const statusText = document.getElementById('lbSourceNote');

    function populateFamilyFilter() {
      const families = new Set();
      clsRows.concat(regRows).forEach(r => { if (r.type) families.add(r.type); });
      const current = familyEl.value;
      familyEl.textContent = '';
      const allOpt = document.createElement('option');
      allOpt.value = 'ALL';
      allOpt.textContent = 'All families';
      familyEl.appendChild(allOpt);
      Array.from(families).sort().forEach(f => {
        const opt = document.createElement('option');
        opt.value = f;
        opt.textContent = f;
        familyEl.appendChild(opt);
      });
      if (Array.from(families).includes(current)) familyEl.value = current;
    }

    function filterAndSort(rows, sortState) {
      const q = (searchEl.value || '').trim().toLowerCase();
      const fam = familyEl.value;
      const filtered = rows.filter(r => {
        const matchQ = !q || (r.name || '').toLowerCase().includes(q) || (r.type || '').toLowerCase().includes(q);
        const matchF = fam === 'ALL' || r.type === fam;
        return matchQ && matchF;
      });
      return filtered.slice().sort((a, b) => {
        const av = a[sortState.key];
        const bv = b[sortState.key];
        const an = typeof av === 'number' ? av : parseFloat(av);
        const bn = typeof bv === 'number' ? bv : parseFloat(bv);
        if (!Number.isNaN(an) && !Number.isNaN(bn)) {
          return sortState.dir === 'asc' ? an - bn : bn - an;
        }
        return sortState.dir === 'asc'
          ? String(av || '').localeCompare(String(bv || ''))
          : String(bv || '').localeCompare(String(av || ''));
      });
    }

    function bestMap(rows, specs) {
      const best = {};
      Object.keys(specs).forEach(key => {
        const vals = rows.map(r => Number(r[key])).filter(v => !Number.isNaN(v));
        if (!vals.length) return;
        best[key] = specs[key] === 'max' ? Math.max(...vals) : Math.min(...vals);
      });
      return best;
    }

    function makeBarCell(value, maxVal, isBest) {
      const td = document.createElement('td');
      const wrap = document.createElement('div');
      wrap.className = 'll-inline-bar';

      const num = document.createElement('span');
      if (isBest) num.className = 'll-best-val';
      num.textContent = Number.isNaN(Number(value)) ? '--' : value + '%';

      const track = document.createElement('div');
      track.className = 'll-inline-track';
      const fill = document.createElement('div');
      fill.className = 'll-inline-fill';
      const pct = Number.isNaN(Number(value)) ? 0 : Math.max(0, Math.min(100, (Number(value) / maxVal) * 100));
      fill.style.width = pct + '%';
      track.appendChild(fill);

      wrap.appendChild(track);
      wrap.appendChild(num);
      td.appendChild(wrap);
      return td;
    }

    function makeValCell(text, isBest) {
      const td = document.createElement('td');
      if (isBest) td.className = 'll-best-val';
      td.textContent = text;
      return td;
    }

    function makeModelLinkCell(row, paradigm) {
      const td = document.createElement('td');
      const a = document.createElement('a');
      let href = '/supervised?type=' + encodeURIComponent(paradigm) + '&model=' + encodeURIComponent(row.key);
      if (moduleId !== 'ALL') href += '&module=' + encodeURIComponent(moduleId);
      if (earlyWarning) href += '&early_warning=1';
      a.href = href;
      a.textContent = row.name;
      td.appendChild(a);
      return td;
    }

    function renderClassification() {
      const rows = filterAndSort(clsRows, clsSort);
      const best = bestMap(rows, { acc: 'max', prec: 'max', rec: 'max', f1: 'max', spec: 'max', auc: 'max', fit_time_ms: 'min' });
      clsTbody.textContent = '';

      if (!rows.length) {
        const tr = document.createElement('tr');
        const td = document.createElement('td');
        td.colSpan = 10;
        td.className = 'll-muted';
        td.textContent = 'No matching classification models.';
        tr.appendChild(td);
        clsTbody.appendChild(tr);
        return;
      }

      rows.forEach((m, idx) => {
        const tr = document.createElement('tr');
        tr.appendChild(makeValCell(String(idx + 1), false));
        tr.appendChild(makeModelLinkCell(m, 'classification'));

        const tdType = document.createElement('td');
        const chip = document.createElement('span');
        chip.className = 'll-badge ll-badge-meta';
        chip.textContent = m.type;
        tdType.appendChild(chip);
        tr.appendChild(tdType);

        tr.appendChild(makeBarCell(m.acc, 100, Number(m.acc) === best.acc));
        tr.appendChild(makeValCell(m.prec + '%', Number(m.prec) === best.prec));
        tr.appendChild(makeValCell(m.rec + '%', Number(m.rec) === best.rec));
        tr.appendChild(makeValCell(m.f1 + '%', Number(m.f1) === best.f1));
        tr.appendChild(makeValCell(m.spec + '%', Number(m.spec) === best.spec));
        tr.appendChild(makeBarCell(m.auc, 100, Number(m.auc) === best.auc));
        tr.appendChild(makeValCell(window.LearnLift.formatFitTime(m.fit_time_ms), Number(m.fit_time_ms) === best.fit_time_ms));
        clsTbody.appendChild(tr);
      });
    }

    function renderRegression() {
      const rows = filterAndSort(regRows, regSort);
      const best = bestMap(rows, { r2: 'max', mse: 'min', rmse: 'min', mae: 'min', fit_time_ms: 'min' });
      regTbody.textContent = '';

      if (!rows.length) {
        const tr = document.createElement('tr');
        const td = document.createElement('td');
        td.colSpan = 8;
        td.className = 'll-muted';
        td.textContent = 'No matching regression models.';
        tr.appendChild(td);
        regTbody.appendChild(tr);
        return;
      }

      rows.forEach((m, idx) => {
        const tr = document.createElement('tr');
        tr.appendChild(makeValCell(String(idx + 1), false));
        tr.appendChild(makeModelLinkCell(m, 'regression'));

        const tdType = document.createElement('td');
        const chip = document.createElement('span');
        chip.className = 'll-badge ll-badge-meta';
        chip.textContent = m.type;
        tdType.appendChild(chip);
        tr.appendChild(tdType);

        const r2Bar = document.createElement('td');
        const wrap = document.createElement('div');
        wrap.className = 'll-inline-bar';
        const track = document.createElement('div');
        track.className = 'll-inline-track';
        const fill = document.createElement('div');
        fill.className = 'll-inline-fill';
        fill.style.width = Math.max(0, Math.min(100, Number(m.r2) * 100)) + '%';
        track.appendChild(fill);
        const val = document.createElement('span');
        if (Number(m.r2) === best.r2) val.className = 'll-best-val';
        val.textContent = Number(m.r2).toFixed(4);
        wrap.appendChild(track);
        wrap.appendChild(val);
        r2Bar.appendChild(wrap);
        tr.appendChild(r2Bar);

        tr.appendChild(makeValCell(String(m.mse), Number(m.mse) === best.mse));
        tr.appendChild(makeValCell(m.rmse + '%', Number(m.rmse) === best.rmse));
        tr.appendChild(makeValCell(m.mae + '%', Number(m.mae) === best.mae));
        tr.appendChild(makeValCell(window.LearnLift.formatFitTime(m.fit_time_ms), Number(m.fit_time_ms) === best.fit_time_ms));
        regTbody.appendChild(tr);
      });
    }

    function renderAll() {
      renderClassification();
      renderRegression();
    }

    function bindSorting(tableId, stateObj, renderFn) {
      const tbl = document.getElementById(tableId);
      if (!tbl) return;
      tbl.querySelectorAll('.ll-sort-btn').forEach(btn => {
        btn.addEventListener('click', () => {
          const key = btn.getAttribute('data-sort-key');
          if (stateObj.key === key) {
            stateObj.dir = stateObj.dir === 'desc' ? 'asc' : 'desc';
          } else {
            stateObj.key = key;
            stateObj.dir = (key === 'name' || key === 'type' || key === 'mse' || key === 'rmse' || key === 'mae' || key === 'fit_time_ms') ? 'asc' : 'desc';
          }
          renderFn();
        });
      });
    }

    document.querySelectorAll('[data-source-btn]').forEach(btn => {
      btn.addEventListener('click', () => {
        sourceMode = btn.getAttribute('data-source-btn');
        liveTracker.abort();
        window.LearnLift.setButtonLoading(runLiveBtn, false);
        window.LearnLift.clearErrorBanner('leaderboardRoot');
        document.querySelectorAll('[data-source-btn]').forEach(b => {
          b.setAttribute('aria-selected', b === btn ? 'true' : 'false');
        });
        liveControls.hidden = sourceMode !== 'live';
        if (sourceMode === 'benchmark') {
          statusText.textContent = 'Showing precomputed full OULAD benchmark results from artifacts/metrics.json.';
          const url = new URL(window.location.href);
          url.searchParams.delete('source');
          window.history.replaceState({}, '', url.toString());
        } else {
          statusText.textContent = 'Live evaluation trains all models on the active dataset when you select Run evaluation.';
        }
      });
    });

    if (runLiveBtn) {
      runLiveBtn.addEventListener('click', async () => {
        const req = liveTracker.next();
        window.LearnLift.clearErrorBanner('leaderboardRoot');
        window.LearnLift.setButtonLoading(runLiveBtn, true);
        try {
          const data = await window.LearnLift.apiPost('/api/analytics-live', {
            module: moduleId,
            early_warning: earlyWarning
          }, { signal: req.signal });
          if (!liveTracker.isLatest(req.id) || sourceMode !== 'live') return;
          clsRows = data.cls_summary || [];
          regRows = data.reg_summary || [];
          populateFamilyFilter();
          renderAll();
          statusText.textContent = 'Showing live evaluation on active dataset (' + (earlyWarning ? 'Day-60' : 'Full-course') + ', ' + moduleId + ').';
          window.LearnLift.toast('Completed live evaluation across ' + (clsRows.length + regRows.length) + ' models.', 'success');
        } catch (err) {
          if (err && err.name === 'AbortError') return;
          if (!liveTracker.isLatest(req.id)) return;
          window.LearnLift.showErrorBanner('leaderboardRoot', err.message || 'Live evaluation failed');
        } finally {
          if (liveTracker.isLatest(req.id)) {
            window.LearnLift.setButtonLoading(runLiveBtn, false);
          }
        }
      });
    }

    searchEl.addEventListener('input', renderAll);
    familyEl.addEventListener('change', renderAll);
    bindSorting('clsLeaderboardTable', clsSort, renderClassification);
    bindSorting('regLeaderboardTable', regSort, renderRegression);

    populateFamilyFilter();
    renderAll();
  }

  document.addEventListener('DOMContentLoaded', init);
})(window, document);
