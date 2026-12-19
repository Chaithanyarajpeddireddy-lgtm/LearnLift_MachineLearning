/* ==========================================================================
   Simulator v2 Client Controller (/simulator)
   - Unified lever rows (custom track, highlighted base-to-sim segment, base tick)
   - Clamped baseline & simulated exact numeric inputs + aria-valuetext updates
   - Scenario presets, batched POST /api/simulate-impact (with /api/simulate fallback)
   - Diverging lever attribution list, Save scenario (A/B/C comparison), Copy summary
   - Optional ECharts Response Curve tab (POST /api/simulate-curve)
   - Responsive <=1080px bottom summary bar + accessible drawer sheet
   ========================================================================== */

(function (window, document) {
  'use strict';

  const LEVERS = [
    { key: 'submitted', unit: 'assessments', shortUnit: '', min: 0, max: 12, step: 1, defaultBase: 3, defaultSim: 6 },
    { key: 'credits', unit: 'credits', shortUnit: ' cr', min: 30, max: 240, step: 30, defaultBase: 120, defaultSim: 60 },
    { key: 'lead_time', unit: 'lead days', shortUnit: ' days', min: 0, max: 180, step: 5, defaultBase: 10, defaultSim: 60 }
  ];

  function clamp(val, min, max) {
    return Math.max(min, Math.min(max, val));
  }

  function formatSigned(val, suffix) {
    const n = Number(val || 0);
    return (n > 0 ? '+' : '') + n.toFixed(1) + (suffix || '');
  }

  function init() {
    const root = document.getElementById('simulatorRoot');
    if (!root) return;

    const tracker = window.LearnLift.createRequestTracker();
    const curveTracker = window.LearnLift.createRequestTracker();
    let debounceTimer = null;
    let activeTab = 'summary';
    let lastResponse = null;
    let curveChart = null;
    const savedScenarios = [];

    const asideEl = document.getElementById('simResultsAside');
    const sheetBackdrop = document.getElementById('simSheetBackdrop');
    const viewDetailsBtn = document.getElementById('viewDetailsBtn');
    const sheetCloseBtn = document.getElementById('simSheetCloseBtn');
    const tablist = document.getElementById('simResultTabs');
    const modSelect = document.getElementById('code_module');

    if (tablist) window.LearnLift.initTabs(tablist);

    async function hydrateModuleList() {
      if (!modSelect) return;
      try {
        const resp = await fetch('/api/modules');
        const mods = await resp.json();
        if (!Array.isArray(mods)) return;
        const current = modSelect.value || 'BBB';
        modSelect.textContent = '';
        mods.forEach(m => {
          if (m.id === 'ALL') return;
          const opt = document.createElement('option');
          opt.value = m.id;
          opt.textContent = m.name || ('Module ' + m.id);
          modSelect.appendChild(opt);
        });
        if (Array.from(modSelect.options).some(o => o.value === current)) {
          modSelect.value = current;
        }
      } catch (_err) {
        /* keep server-rendered module codes */
      }
    }

    function readLeverState(cfg) {
      const baseEl = document.getElementById('base_' + cfg.key);
      const simEl = document.getElementById('sim_' + cfg.key);
      const bRaw = parseFloat(baseEl.value);
      const sRaw = parseFloat(simEl.value);
      return {
        base: clamp(Number.isNaN(bRaw) ? cfg.defaultBase : bRaw, cfg.min, cfg.max),
        sim: clamp(Number.isNaN(sRaw) ? cfg.defaultSim : sRaw, cfg.min, cfg.max)
      };
    }

    function clearPresetHighlight() {
      document.querySelectorAll('#presetChips .ll-preset-chip').forEach(btn => {
        btn.classList.remove('active');
        btn.setAttribute('aria-pressed', 'false');
      });
    }

    function syncSliderGeometry() {
      LEVERS.forEach(cfg => {
        const { base, sim } = readLeverState(cfg);
        const simRange = document.getElementById('sim_' + cfg.key);
        const simNum = document.getElementById('num_sim_' + cfg.key);
        const segEl = document.getElementById('seg_' + cfg.key);
        const tickEl = document.getElementById('tick_' + cfg.key);
        const readoutEl = document.getElementById('readout_' + cfg.key);

        if (simRange && Number(simRange.value) !== sim) simRange.value = String(sim);
        if (simNum && document.activeElement !== simNum) simNum.value = String(sim);

        const span = cfg.max - cfg.min;
        const bPct = ((base - cfg.min) / span) * 100;
        const sPct = ((sim - cfg.min) / span) * 100;
        const leftPct = Math.min(bPct, sPct);
        const widthPct = Math.abs(sPct - bPct);

        if (tickEl) tickEl.style.left = bPct.toFixed(2) + '%';
        if (segEl) {
          segEl.style.left = leftPct.toFixed(2) + '%';
          segEl.style.width = widthPct.toFixed(2) + '%';
        }
        if (readoutEl) {
          readoutEl.textContent = base + ' to ' + sim + cfg.shortUnit;
        }

        if (simRange) {
          const diff = sim - base;
          const diffWord = diff === 0 ? 'unchanged' : (diff > 0 ? 'plus ' + diff : 'minus ' + Math.abs(diff));
          simRange.setAttribute('aria-valuetext', sim + ' ' + cfg.unit + ', baseline ' + base + ', ' + diffWord);
        }
      });
    }

    function buildPayload() {
      const attemptsVal = parseFloat(document.getElementById('ctx_attempts').value || '0');
      const sub = readLeverState(LEVERS[0]);
      const cr = readLeverState(LEVERS[1]);
      const ld = readLeverState(LEVERS[2]);
      return {
        code_module: document.getElementById('code_module').value,
        highest_education: document.getElementById('highest_education').value,
        imd_band: document.getElementById('imd_band').value,
        age_band: document.getElementById('age_band').value,
        disability: document.getElementById('disability').value,
        gender: 'M',
        base_attempts: attemptsVal,
        sim_attempts: attemptsVal,
        base_submitted: sub.base,
        sim_submitted: sub.sim,
        base_credits: cr.base,
        sim_credits: cr.sim,
        base_lead_time: ld.base,
        sim_lead_time: ld.sim
      };
    }

    function setDeltaCard(cardId, valId, subId, deltaVal, baseText, simText, goodWhenPositive) {
      const card = document.getElementById(cardId);
      const valEl = document.getElementById(valId);
      const subEl = document.getElementById(subId);
      const n = Number(deltaVal || 0);

      if (valEl) valEl.textContent = formatSigned(n, '%');
      if (subEl) subEl.textContent = baseText + ' to ' + simText;
      if (!card) return;
      card.classList.remove('is-good', 'is-bad');
      if (Math.abs(n) < 0.05) return;
      const isGood = goodWhenPositive ? n > 0 : n < 0;
      card.classList.add(isGood ? 'is-good' : 'is-bad');
    }

    function renderLeverPillsAndImpacts(levers, bestKey) {
      const listHost = document.getElementById('impactByLeverList');
      listHost.textContent = '';

      const maxAbs = Math.max(1, ...levers.map(lv => Math.abs(Number(lv.pass_delta || 0))));

      levers.forEach(lv => {
        const pill = document.getElementById('pill_' + lv.key);
        const rawDiff = lv.sim - lv.base;
        if (pill) {
          pill.textContent = (rawDiff > 0 ? '+' : '') + rawDiff;
          pill.classList.remove('is-good', 'is-bad');
          if (lv.pass_delta > 0.05) pill.classList.add('is-good');
          else if (lv.pass_delta < -0.05) pill.classList.add('is-bad');
        }

        const row = document.createElement('div');
        row.className = 'll-impact-row';

        const nameWrap = document.createElement('div');
        nameWrap.textContent = lv.label + (lv.key === bestKey && lv.pass_delta > 0 ? ' (top)' : '');

        const mid = document.createElement('div');
        mid.className = 'll-shap-mid';
        const center = document.createElement('div');
        center.className = 'll-shap-center';
        const bar = document.createElement('div');
        bar.className = 'll-shap-bar ' + (lv.pass_delta >= 0 ? 'pos' : 'neg');
        const halfPct = Math.min(50, Math.round((Math.abs(lv.pass_delta) / maxAbs) * 50));
        bar.style.width = halfPct + '%';
        mid.appendChild(center);
        mid.appendChild(bar);

        const val = document.createElement('strong');
        val.style.textAlign = 'right';
        if (lv.pass_delta > 0.05) val.className = 'text-success';
        else if (lv.pass_delta < -0.05) val.className = 'text-danger';
        else val.className = 'll-muted';
        val.textContent = formatSigned(lv.pass_delta, '%');

        row.appendChild(nameWrap);
        row.appendChild(mid);
        row.appendChild(val);
        listHost.appendChild(row);
      });
    }

    function renderRiskBadge(el, tierClass, fallbackText) {
      el.textContent = '';
      el.className = 'll-risk-chip ' + tierClass;
      const iconName = tierClass === 'success' ? 'check-circle' : (tierClass === 'warning' ? 'alert-triangle' : 'alert-circle');
      el.appendChild(window.LearnLift.createIconSvg(iconName, 14));
      const span = document.createElement('span');
      span.textContent = window.LearnLift.mapRiskDisplayLabel(tierClass, fallbackText);
      el.appendChild(span);
    }

    function renderInsights(insights, simulatedAction) {
      const host = document.getElementById('simInsightsList');
      host.textContent = '';
      const list = Array.isArray(insights) && insights.length ? insights : [simulatedAction];
      list.forEach(text => {
        if (!text) return;
        const li = document.createElement('li');
        li.className = 'll-insight-item';
        li.appendChild(window.LearnLift.createIconSvg('info', 16));
        const span = document.createElement('span');
        span.textContent = text;
        li.appendChild(span);
        host.appendChild(li);
      });
    }

    function renderResponse(data) {
      lastResponse = data;
      const base = data.base;
      const sim = data.simulated;
      const dGrade = Number(data.delta_grade || 0);
      const dPass = Number(data.delta_pass_prob || 0);
      const dDropout = data.delta_dropout != null
        ? Number(data.delta_dropout)
        : Number((sim.dropout_risk_probability - base.dropout_risk_probability).toFixed(1));

      setDeltaCard('deltaGradeChip', 'deltaGradeText', 'deltaGradeSub', dGrade, base.predicted_grade_formatted, sim.predicted_grade_formatted, true);
      setDeltaCard('deltaPassChip', 'deltaPassText', 'deltaPassSub', dPass, base.pass_probability + '%', sim.pass_probability + '%', true);
      setDeltaCard('deltaDropoutChip', 'deltaDropoutText', 'deltaDropoutSub', dDropout, base.dropout_risk_probability + '%', sim.dropout_risk_probability + '%', false);

      document.getElementById('barGradeDelta').textContent = formatSigned(dGrade, '%');
      document.getElementById('barPassDelta').textContent = formatSigned(dPass, '%');
      document.getElementById('barDropoutDelta').textContent = formatSigned(dDropout, '%');

      const baseTag = document.getElementById('baseRiskTag');
      const simTag = document.getElementById('simRiskTag');
      const arrowEl = document.getElementById('tierArrowIcon');
      const unchangedEl = document.getElementById('tierUnchangedNote');

      renderRiskBadge(baseTag, base.tier_class, base.risk_level);
      if (base.tier_class === sim.tier_class) {
        simTag.hidden = true;
        arrowEl.hidden = true;
        unchangedEl.hidden = false;
      } else {
        simTag.hidden = false;
        arrowEl.hidden = false;
        unchangedEl.hidden = true;
        renderRiskBadge(simTag, sim.tier_class, sim.risk_level);
      }

      if (Array.isArray(data.levers)) {
        renderLeverPillsAndImpacts(data.levers, data.best_single_lever);
      }
      renderInsights(data.insights, sim.recommended_action);
    }

    async function runSimulation() {
      const req = tracker.next();
      const payload = buildPayload();
      window.LearnLift.clearErrorBanner('simCard');

      try {
        let data;
        try {
          data = await window.LearnLift.apiPost('/api/simulate-impact', payload, { signal: req.signal });
        } catch (primaryErr) {
          if (primaryErr.name === 'AbortError') throw primaryErr;
          data = await window.LearnLift.apiPost('/api/simulate', payload, { signal: req.signal });
        }
        if (!tracker.isLatest(req.id)) return;
        renderResponse(data);
        if (activeTab === 'curve') loadResponseCurve();
      } catch (err) {
        if (err.name === 'AbortError') return;
        window.LearnLift.showErrorBanner('simCard', err.message || 'Simulation request failed');
      }
    }

    async function loadResponseCurve() {
      const chartEl = document.getElementById('simCurveChart');
      if (!chartEl || typeof window.echarts === 'undefined') return;

      const leverKey = document.getElementById('curveLeverSelect').value;
      const req = curveTracker.next();
      const payload = Object.assign(buildPayload(), { lever: leverKey });

      try {
        const data = await window.LearnLift.apiPost('/api/simulate-curve', payload, { signal: req.signal });
        if (!curveTracker.isLatest(req.id)) return;

        const cs = window.getComputedStyle(document.documentElement);
        const fg = cs.getPropertyValue('--foreground').trim();
        const muted = cs.getPropertyValue('--muted-text').trim();
        const border = cs.getPropertyValue('--border').trim();
        const primary = cs.getPropertyValue('--primary').trim();
        const chart2 = cs.getPropertyValue('--chart-2').trim();

        const pts = data.points || [];
        const cfg = LEVERS.find(c => c.key === leverKey);
        const state = readLeverState(cfg);

        if (!curveChart) curveChart = window.echarts.init(chartEl);
        curveChart.setOption({
          animationDuration: 180,
          tooltip: { trigger: 'axis', valueFormatter: v => v + '%' },
          grid: { left: 48, right: 16, top: 24, bottom: 32 },
          xAxis: {
            type: 'value',
            min: cfg.min,
            max: cfg.max,
            axisLine: { lineStyle: { color: border } },
            axisLabel: { color: muted, fontSize: 12 }
          },
          yAxis: {
            type: 'value',
            min: 0,
            max: 100,
            splitLine: { lineStyle: { color: border, type: 'dashed' } },
            axisLabel: { color: muted, fontSize: 12, formatter: '{value}%' }
          },
          series: [{
            name: 'Pass probability',
            type: 'line',
            smooth: true,
            showSymbol: false,
            data: pts.map(p => [p.value, p.pass_probability]),
            lineStyle: { color: primary, width: 2.5 },
            markLine: {
              symbol: 'none',
              label: { color: fg, fontSize: 11 },
              data: [
                { xAxis: state.base, lineStyle: { color: muted, type: 'dashed' }, name: 'Base' },
                { xAxis: state.sim, lineStyle: { color: chart2, type: 'solid' }, name: 'Sim' }
              ]
            }
          }]
        }, true);
      } catch (err) {
        if (err.name !== 'AbortError') {
          window.LearnLift.toast(err.message || 'Could not load response curve', 'error');
        }
      }
    }

    function renderSavedScenarios() {
      const panel = document.getElementById('savedScenariosPanel');
      const tbody = document.getElementById('savedScenariosBody');
      if (savedScenarios.length < 2) {
        panel.hidden = true;
        return;
      }
      panel.hidden = false;
      tbody.textContent = '';

      const bestGrade = Math.max(...savedScenarios.map(s => s.deltaGrade));
      const bestPass = Math.max(...savedScenarios.map(s => s.deltaPass));
      const bestDropout = Math.min(...savedScenarios.map(s => s.deltaDropout));

      savedScenarios.forEach((s, idx) => {
        const label = ['A', 'B', 'C'][idx] || String(idx + 1);
        const tr = document.createElement('tr');

        const tdLbl = document.createElement('td');
        const strong = document.createElement('strong');
        strong.textContent = 'Scenario ' + label;
        tdLbl.appendChild(strong);

        const tdLev = document.createElement('td');
        tdLev.textContent = s.submitted + ' / ' + s.credits + 'cr / ' + s.leadTime + 'd';

        const tdG = document.createElement('td');
        if (s.deltaGrade === bestGrade) tdG.className = 'll-best-val';
        tdG.textContent = formatSigned(s.deltaGrade, '%');

        const tdP = document.createElement('td');
        if (s.deltaPass === bestPass) tdP.className = 'll-best-val';
        tdP.textContent = formatSigned(s.deltaPass, '%');

        const tdD = document.createElement('td');
        if (s.deltaDropout === bestDropout) tdD.className = 'll-best-val';
        tdD.textContent = formatSigned(s.deltaDropout, '%');

        tr.appendChild(tdLbl);
        tr.appendChild(tdLev);
        tr.appendChild(tdG);
        tr.appendChild(tdP);
        tr.appendChild(tdD);
        tbody.appendChild(tr);
      });
    }

    function scheduleSim(isManualChange) {
      if (isManualChange) clearPresetHighlight();
      syncSliderGeometry();
      window.clearTimeout(debounceTimer);
      debounceTimer = window.setTimeout(runSimulation, 150);
    }

    LEVERS.forEach(cfg => {
      const rangeEl = document.getElementById('sim_' + cfg.key);
      const numSimEl = document.getElementById('num_sim_' + cfg.key);
      const baseEl = document.getElementById('base_' + cfg.key);

      if (rangeEl) {
        rangeEl.addEventListener('input', () => {
          if (numSimEl) numSimEl.value = rangeEl.value;
          scheduleSim(true);
        });
      }

      if (numSimEl) {
        numSimEl.addEventListener('change', () => {
          const val = parseFloat(numSimEl.value);
          const clamped = clamp(Number.isNaN(val) ? cfg.defaultSim : val, cfg.min, cfg.max);
          numSimEl.value = String(clamped);
          if (rangeEl) rangeEl.value = String(clamped);
          scheduleSim(true);
        });
      }

      if (baseEl) {
        baseEl.addEventListener('change', () => {
          const val = parseFloat(baseEl.value);
          const clamped = clamp(Number.isNaN(val) ? cfg.defaultBase : val, cfg.min, cfg.max);
          baseEl.value = String(clamped);
          scheduleSim(true);
        });
      }
    });

    document.querySelectorAll('#presetChips .ll-preset-chip').forEach(btn => {
      btn.addEventListener('click', () => {
        const preset = btn.getAttribute('data-preset');
        const subB = readLeverState(LEVERS[0]).base;
        const crB = readLeverState(LEVERS[1]).base;
        const ldB = readLeverState(LEVERS[2]).base;

        let nextSub = subB;
        let nextCr = crB;
        let nextLd = ldB;

        if (preset === 'coursework') {
          nextSub = clamp(subB + 4, LEVERS[0].min, LEVERS[0].max);
        } else if (preset === 'credits') {
          nextCr = clamp(Math.min(60, crB - 30), LEVERS[1].min, LEVERS[1].max);
        } else if (preset === 'onboarding') {
          nextLd = clamp(Math.max(60, ldB + 45), LEVERS[2].min, LEVERS[2].max);
        } else if (preset === 'combined') {
          nextSub = clamp(subB + 4, LEVERS[0].min, LEVERS[0].max);
          nextCr = clamp(Math.min(60, crB - 30), LEVERS[1].min, LEVERS[1].max);
          nextLd = clamp(Math.max(60, ldB + 45), LEVERS[2].min, LEVERS[2].max);
        }

        document.getElementById('sim_submitted').value = String(nextSub);
        document.getElementById('num_sim_submitted').value = String(nextSub);
        document.getElementById('sim_credits').value = String(nextCr);
        document.getElementById('num_sim_credits').value = String(nextCr);
        document.getElementById('sim_lead_time').value = String(nextLd);
        document.getElementById('num_sim_lead_time').value = String(nextLd);

        clearPresetHighlight();
        btn.classList.add('active');
        btn.setAttribute('aria-pressed', 'true');
        scheduleSim(false);
      });
    });

    ['code_module', 'highest_education', 'imd_band', 'age_band', 'disability', 'ctx_attempts'].forEach(id => {
      const el = document.getElementById(id);
      if (el) el.addEventListener('change', () => scheduleSim(false));
    });

    document.getElementById('resetSimBtn').addEventListener('click', () => {
      LEVERS.forEach(cfg => {
        document.getElementById('base_' + cfg.key).value = String(cfg.defaultBase);
        document.getElementById('sim_' + cfg.key).value = String(cfg.defaultSim);
        document.getElementById('num_sim_' + cfg.key).value = String(cfg.defaultSim);
      });
      document.getElementById('ctx_attempts').value = '0';
      clearPresetHighlight();
      scheduleSim(false);
    });

    document.querySelectorAll('#simResultTabs [role="tab"]').forEach(btn => {
      btn.addEventListener('click', () => {
        activeTab = btn.getAttribute('data-sim-tab');
        document.querySelectorAll('#simResultTabs [role="tab"]').forEach(b => {
          b.setAttribute('aria-selected', String(b === btn));
        });
        document.getElementById('simTabSummary').hidden = activeTab !== 'summary';
        document.getElementById('simTabCurve').hidden = activeTab !== 'curve';
        if (activeTab === 'curve') {
          window.setTimeout(() => {
            if (curveChart) curveChart.resize();
            loadResponseCurve();
          }, 20);
        }
      });
    });

    document.getElementById('curveLeverSelect').addEventListener('change', loadResponseCurve);

    document.getElementById('saveScenarioBtn').addEventListener('click', () => {
      if (!lastResponse) return;
      const sub = readLeverState(LEVERS[0]).sim;
      const cr = readLeverState(LEVERS[1]).sim;
      const ld = readLeverState(LEVERS[2]).sim;
      const dDrop = lastResponse.delta_dropout != null
        ? Number(lastResponse.delta_dropout)
        : Number((lastResponse.simulated.dropout_risk_probability - lastResponse.base.dropout_risk_probability).toFixed(1));

      if (savedScenarios.length >= 3) savedScenarios.shift();
      savedScenarios.push({
        submitted: sub,
        credits: cr,
        leadTime: ld,
        deltaGrade: Number(lastResponse.delta_grade || 0),
        deltaPass: Number(lastResponse.delta_pass_prob || 0),
        deltaDropout: dDrop
      });
      renderSavedScenarios();
      window.LearnLift.toast('Saved scenario (' + savedScenarios.length + '/3).', 'success');
    });

    document.getElementById('clearScenariosBtn').addEventListener('click', () => {
      savedScenarios.length = 0;
      renderSavedScenarios();
    });

    document.getElementById('copySummaryBtn').addEventListener('click', async () => {
      if (!lastResponse) return;
      const p = buildPayload();
      const b = lastResponse.base;
      const s = lastResponse.simulated;
      const lines = [
        'LearnLift Study Simulation Summary (' + p.code_module + ')',
        'Baseline -> Simulated:',
        '- Assessments: ' + p.base_submitted + ' -> ' + p.sim_submitted,
        '- Credits: ' + p.base_credits + ' -> ' + p.sim_credits,
        '- Lead time: ' + p.base_lead_time + ' -> ' + p.sim_lead_time + ' days',
        '- Predicted Grade: ' + b.predicted_grade_formatted + ' -> ' + s.predicted_grade_formatted + ' (' + formatSigned(lastResponse.delta_grade, '%') + ')',
        '- Pass Probability: ' + b.pass_probability + '% -> ' + s.pass_probability + '% (' + formatSigned(lastResponse.delta_pass_prob, '%') + ')',
        '- Risk of Not Passing (100% - pass): ' + b.dropout_risk_probability + '% -> ' + s.dropout_risk_probability + '% (' + formatSigned(dDrop, '%') + ')',
        '- Risk Tier: ' + window.LearnLift.mapRiskDisplayLabel(b.tier_class, b.risk_level) + ' -> ' + window.LearnLift.mapRiskDisplayLabel(s.tier_class, s.risk_level)
      ];
      try {
        await navigator.clipboard.writeText(lines.join('\n'));
        window.LearnLift.toast('Copied simulation summary to clipboard.', 'success');
      } catch (_err) {
        window.LearnLift.toast('Clipboard unavailable in this browser context.', 'warning');
      }
    });

    function openMobileSheet() {
      asideEl.classList.add('is-sheet-open');
      sheetBackdrop.hidden = false;
      if (sheetCloseBtn) sheetCloseBtn.focus();
    }

    function closeMobileSheet() {
      asideEl.classList.remove('is-sheet-open');
      sheetBackdrop.hidden = true;
      if (viewDetailsBtn) viewDetailsBtn.focus();
    }

    if (viewDetailsBtn) viewDetailsBtn.addEventListener('click', openMobileSheet);
    if (sheetCloseBtn) sheetCloseBtn.addEventListener('click', closeMobileSheet);
    if (sheetBackdrop) sheetBackdrop.addEventListener('click', closeMobileSheet);
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && asideEl.classList.contains('is-sheet-open')) closeMobileSheet();
    });
    window.addEventListener('learnlift:themechange', () => {
      if (activeTab === 'curve') loadResponseCurve();
    });

    hydrateModuleList();
    syncSliderGeometry();
    runSimulation();
  }

  document.addEventListener('DOMContentLoaded', init);
})(window, document);
