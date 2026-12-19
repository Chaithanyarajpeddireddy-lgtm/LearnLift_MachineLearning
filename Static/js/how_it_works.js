/* ==========================================================================
   Interactive "How It Works" Pipeline Controller (/how-it-works)
   - Reads runtime-computed stage & benchmark payload from #hiwPipelineJson
   - Hash-synced (#stage-1..#stage-10) tablist with arrow keys & progress bar
   - Verified leakage-guard highlight toggle
   - Stage 8 Apache ECharts benchmark chart (artifacts/metrics.json)
   - Read-only "Follow one student" walkthrough via GET /api/pipeline/student
   - Mobile <= 768px accessible bottom sheet with focus trap and Esc support
   ========================================================================== */

(function (window, document) {
  'use strict';

  function init() {
    const root = document.getElementById('hiwRoot');
    const jsonEl = document.getElementById('hiwPipelineJson');
    if (!root || !jsonEl) return;

    let payload = {};
    try {
      payload = JSON.parse(jsonEl.textContent || '{}');
    } catch (_err) {
      return;
    }

    const stages = Array.isArray(payload.stages) ? payload.stages : [];
    if (!stages.length) return;

    const stageList = document.getElementById('hiwStageList');
    const progressFill = document.getElementById('hiwProgressFill');
    const leakageToggle = document.getElementById('hiwLeakageToggle');
    const studentToggleBtn = document.getElementById('hiwStudentToggleBtn');
    const studentPanel = document.getElementById('hiwStudentPanel');
    const showAnotherBtn = document.getElementById('hiwShowAnotherBtn');
    const studentRetryBtn = document.getElementById('hiwStudentRetryBtn');
    const studentSampleLabel = document.getElementById('hiwStudentSampleLabel');
    const studentErrorMsg = document.getElementById('hiwStudentErrorMsg');
    const studentContent = document.getElementById('hiwStudentContent');

    const detailWrap = document.getElementById('hiwDetailWrap');
    const detailCard = document.getElementById('hiwDetailCard');
    const sheetBackdrop = document.getElementById('hiwSheetBackdrop');
    const sheetCloseBtn = document.getElementById('hiwSheetCloseBtn');

    const numBadge = document.getElementById('hiwStageNumBadge');
    const statusBadge = document.getElementById('hiwStageStatusBadge');
    const guardBadge = document.getElementById('hiwGuardBadge');
    const prevBtn = document.getElementById('hiwPrevBtn');
    const nextBtn = document.getElementById('hiwNextBtn');
    const headingEl = document.getElementById('hiwStageHeading');
    const whatEl = document.getElementById('hiwWhatHappens');
    const inLearnLiftEl = document.getElementById('hiwInLearnLift');
    const factsGrid = document.getElementById('hiwFactsGrid');
    const guardsSection = document.getElementById('hiwGuardsSection');
    const guardsList = document.getElementById('hiwGuardsList');
    const chartWrap = document.getElementById('hiwBenchmarkChartWrap');
    const chartBox = document.getElementById('hiwBenchmarkChart');
    const appLinksEl = document.getElementById('hiwAppLinks');
    const codeLinksEl = document.getElementById('hiwCodeLinks');

    const tracker = window.LearnLift.createRequestTracker();
    let activeStageId = 1;
    let studentSeed = 0;
    let studentOpen = false;
    let studentData = null;
    let benchChart = null;
    let lastTriggerEl = null;

    function isMobileViewport() {
      return window.matchMedia('(max-width: 768px)').matches;
    }

    function stageById(id) {
      return stages.find(s => Number(s.id) === Number(id)) || stages[0];
    }

    function parseHashStageId() {
      const m = /^#stage-(\d+)$/i.exec(window.location.hash || '');
      if (!m) return null;
      const num = Number(m[1]);
      if (stages.some(s => Number(s.id) === num)) return num;
      return null;
    }

    function readChartColors() {
      const cs = window.getComputedStyle(document.documentElement);
      const get = (name, fb) => (cs.getPropertyValue(name) || '').trim() || fb;
      return {
        fg: get('--foreground', '#0f1419'),
        muted: get('--muted-text', '#536471'),
        border: get('--border', '#e1eaef'),
        popover: get('--popover', '#ffffff'),
        popoverFg: get('--popover-foreground', '#0f1419'),
        chart1: get('--chart-1', '#1e9df1'),
        chart2: get('--chart-2', '#00b87a'),
        chart3: get('--chart-3', '#f7b928')
      };
    }

    function renderStage8Chart() {
      if (!chartBox || typeof window.echarts === 'undefined') return;
      const chartSpec = payload.chart || {};
      const labels = Array.isArray(chartSpec.labels) ? chartSpec.labels : [];
      const values = Array.isArray(chartSpec.values) ? chartSpec.values : [];
      if (!labels.length) return;

      if (!benchChart || benchChart.isDisposed()) {
        benchChart = window.echarts.init(chartBox);
      }
      const c = readChartColors();
      const palette = [c.muted, c.chart2, c.chart1, c.chart3];

      benchChart.setOption({
        animationDuration: 180,
        tooltip: {
          trigger: 'axis',
          axisPointer: { type: 'shadow' },
          backgroundColor: c.popover,
          borderColor: c.border,
          textStyle: { color: c.popoverFg, fontSize: 12 },
          valueFormatter: v => v + '%'
        },
        grid: { left: 48, right: 20, top: 20, bottom: 44 },
        xAxis: {
          type: 'category',
          data: labels,
          axisLine: { lineStyle: { color: c.border } },
          axisLabel: { color: c.fg, fontSize: 12, interval: 0 }
        },
        yAxis: {
          type: 'value',
          min: 70,
          max: 100,
          splitLine: { lineStyle: { color: c.border, type: 'dashed' } },
          axisLabel: { color: c.muted, fontSize: 12, formatter: '{value}%' }
        },
        series: [{
          name: 'Full OULAD 5-fold CV',
          type: 'bar',
          barMaxWidth: 42,
          data: values.map((val, idx) => ({
            value: Number(val || 0),
            itemStyle: { color: palette[idx % palette.length], borderRadius: [6, 6, 0, 0] }
          })),
          label: {
            show: true,
            position: 'top',
            formatter: '{c}%',
            color: c.fg,
            fontSize: 12,
            fontWeight: 600
          }
        }]
      });
    }

    function openMobileSheet() {
      if (!isMobileViewport() || !detailWrap) return;
      detailWrap.classList.add('is-sheet-open');
      if (sheetBackdrop) sheetBackdrop.hidden = false;
      if (sheetCloseBtn) sheetCloseBtn.focus();
    }

    function closeMobileSheet() {
      if (!detailWrap) return;
      detailWrap.classList.remove('is-sheet-open');
      if (sheetBackdrop) sheetBackdrop.hidden = true;
      if (lastTriggerEl && typeof lastTriggerEl.focus === 'function') {
        lastTriggerEl.focus();
      }
    }

    function renderStudentSnapshot() {
      if (!studentOpen || !studentData || !studentContent) return;
      const stage = stageById(activeStageId);
      const focus = stage.student_focus || 'raw';
      const raw = studentData.raw_profile || {};
      const eng = studentData.engineered_features || {};
      const sp = studentData.split || {};
      const pr = studentData.prediction || {};

      studentSampleLabel.textContent = studentData.sample_label || 'Sample student';
      studentContent.textContent = '';

      const grid = document.createElement('div');
      grid.className = 'll-hiw-student-grid';

      const makeKv = (label, value, sub) => {
        const box = document.createElement('div');
        box.className = 'll-card-inner ll-stat';
        const l = document.createElement('span');
        l.className = 'll-stat-label';
        l.textContent = label;
        const v = document.createElement('strong');
        v.className = 'll-hiw-fact-val';
        v.textContent = value == null ? '--' : String(value);
        box.appendChild(l);
        box.appendChild(v);
        if (sub) {
          const s = document.createElement('span');
          s.className = 'll-stat-sub';
          s.textContent = sub;
          box.appendChild(s);
        }
        return box;
      };

      if (focus === 'features') {
        grid.appendChild(makeKv('Full-course assessments', eng.assessments_submitted, 'Weighted end-of-course count'));
        grid.appendChild(makeKv('VLE clicks (full / Day 60)', (eng.vle_total_clicks ?? 0) + ' / ' + (eng.vle_clicks_d60 ?? 0), 'Strict date <= 60 cutoff for early warning'));
        grid.appendChild(makeKv('Day-60 submissions & score', (eng.assessments_submitted_d60 ?? 0) + ' sub', eng.avg_score_d60 != null ? 'Avg score: ' + Number(eng.avg_score_d60).toFixed(1) + '%' : 'No graded Day-60 submission'));
      } else if (focus === 'split') {
        grid.appendChild(makeKv('Default 80/20 holdout', sp.split_role || '--', 'Grouped on id_student (seed ' + (sp.random_state ?? 42) + ')'));
        grid.appendChild(makeKv('Partition sizes', (sp.train_rows || 0).toLocaleString() + ' train / ' + (sp.test_rows || 0).toLocaleString() + ' test', 'Zero shared student IDs across folds'));
        grid.appendChild(makeKv('Module enrollment', 'Module ' + (raw.code_module || '--'), 'Presentation ' + (raw.code_presentation || '--')));
      } else if (focus === 'prediction') {
        grid.appendChild(makeKv('Predicted grade', pr.predicted_grade_formatted || '--', 'XGBoost regressor'));
        grid.appendChild(makeKv('Pass probability', (pr.pass_probability ?? '--') + '%', window.LearnLift.mapRiskDisplayLabel(pr.tier_class, pr.risk_level)));
        const drivers = Array.isArray(pr.explanations) ? pr.explanations : [];
        const topText = drivers.length
          ? drivers.map(d => d.feature + ' (' + (d.impact >= 0 ? '+' : '') + Number(d.impact).toFixed(2) + ')').join('; ')
          : 'No active non-zero TreeSHAP drivers';
        grid.appendChild(makeKv('Top 3 TreeSHAP drivers', drivers.length ? drivers.length + ' active factors' : '--', topText));
      } else {
        grid.appendChild(makeKv('Module & presentation', 'Module ' + (raw.code_module || '--'), 'Presentation ' + (raw.code_presentation || '--')));
        grid.appendChild(makeKv('Student background', raw.highest_education || '--', 'Age ' + (raw.age_band || '--') + ' · IMD ' + (raw.imd_band || '--')));
        grid.appendChild(makeKv('Enrollment outcome', raw.actual_result || '--', (raw.studied_credits ?? '--') + ' credits · Lead ' + (raw.registration_lead_time ?? '--') + ' days'));
      }

      studentContent.appendChild(grid);
    }

    async function loadStudentTrace(seedVal) {
      if (!studentPanel) return;
      const req = tracker.next();
      window.LearnLift.setPanelState(studentPanel, 'loading');
      try {
        const mod = window.LEARNLIFT_MODULE || 'ALL';
        const url = '/api/pipeline/student?seed=' + encodeURIComponent(seedVal) + '&module=' + encodeURIComponent(mod);
        const resp = await fetch(url, { signal: req.signal });
        const data = await resp.json();
        if (!tracker.isLatest(req.id)) return;
        if (!resp.ok || data.status === 'error') {
          throw new Error(data.message || 'Could not load student trace');
        }
        studentData = data;
        studentSeed = Number(data.seed || 0);
        window.LearnLift.setPanelState(studentPanel, 'success');
        renderStudentSnapshot();
      } catch (err) {
        if (err && err.name === 'AbortError') return;
        if (!tracker.isLatest(req.id)) return;
        if (studentErrorMsg) studentErrorMsg.textContent = (err && err.message) || 'Failed to load sample student trace.';
        window.LearnLift.setPanelState(studentPanel, 'error');
      }
    }

    function renderStage(stageId, options) {
      const opts = options || {};
      const st = stageById(stageId);
      activeStageId = Number(st.id);

      const total = stages.length;
      const pct = total > 1 ? Math.round((activeStageId / total) * 100) : 100;
      if (progressFill) progressFill.style.width = pct + '%';

      stageList.querySelectorAll('[role="tab"]').forEach(btn => {
        const btnId = Number(btn.getAttribute('data-stage-id'));
        const selected = btnId === activeStageId;
        btn.classList.toggle('is-active', selected);
        btn.setAttribute('aria-selected', String(selected));
        btn.setAttribute('tabindex', selected ? '0' : '-1');
      });

      if (detailCard) {
        detailCard.classList.toggle('is-planned', st.status === 'planned');
        detailCard.setAttribute('aria-labelledby', 'hiwStageHeading');
      }

      numBadge.textContent = 'Stage ' + String(st.id).padStart(2, '0') + ' of ' + total;
      statusBadge.textContent = st.status_label || 'Implemented';
      guardBadge.hidden = !(Array.isArray(st.leakage_guards) && st.leakage_guards.length > 0);
      headingEl.textContent = st.title || '';
      whatEl.textContent = st.what_happens || '';
      inLearnLiftEl.textContent = st.in_learnlift || '';

      factsGrid.textContent = '';
      (st.facts || []).forEach(fact => {
        const card = document.createElement('div');
        card.className = 'll-card-inner ll-stat';
        const lbl = document.createElement('span');
        lbl.className = 'll-stat-label';
        lbl.textContent = fact.label;
        const val = document.createElement('strong');
        val.className = 'll-hiw-fact-val';
        val.textContent = fact.value;
        const sub = document.createElement('span');
        sub.className = 'll-stat-sub';
        sub.textContent = fact.note;
        card.appendChild(lbl);
        card.appendChild(val);
        card.appendChild(sub);
        factsGrid.appendChild(card);
      });

      guardsList.textContent = '';
      if (Array.isArray(st.leakage_guards) && st.leakage_guards.length) {
        st.leakage_guards.forEach(g => {
          const item = document.createElement('div');
          item.className = 'll-hiw-guard-item';
          const title = document.createElement('strong');
          title.textContent = g.label;
          const desc = document.createElement('p');
          desc.className = 'll-supporting-text';
          desc.textContent = g.detail;
          item.appendChild(title);
          item.appendChild(desc);
          guardsList.appendChild(item);
        });
        guardsSection.hidden = false;
      } else {
        guardsSection.hidden = true;
      }

      if (st.has_chart) {
        chartWrap.hidden = false;
        window.setTimeout(() => {
          renderStage8Chart();
          if (benchChart) benchChart.resize();
        }, 20);
      } else {
        chartWrap.hidden = true;
      }

      appLinksEl.textContent = '';
      (st.app_links || []).forEach(linkSpec => {
        const a = document.createElement('a');
        a.className = 'll-btn ll-btn-secondary ll-btn-sm';
        a.href = linkSpec.href;
        a.textContent = linkSpec.label;
        appLinksEl.appendChild(a);
      });

      codeLinksEl.textContent = '';
      (st.code_links || []).forEach(codeSpec => {
        const a = document.createElement('a');
        a.className = 'll-btn ll-btn-secondary ll-btn-sm';
        a.href = codeSpec.url;
        a.target = '_blank';
        a.rel = 'noopener noreferrer';
        a.textContent = codeSpec.label;
        codeLinksEl.appendChild(a);
      });

      prevBtn.disabled = activeStageId <= 1;
      nextBtn.disabled = activeStageId >= total;

      if (!opts.skipHash && window.history && typeof window.history.replaceState === 'function') {
        const targetHash = '#' + st.anchor;
        if (window.location.hash !== targetHash) {
          window.history.replaceState(null, '', targetHash);
        }
      }

      renderStudentSnapshot();
    }

    stageList.querySelectorAll('[role="tab"]').forEach(btn => {
      btn.addEventListener('click', () => {
        lastTriggerEl = btn;
        const id = Number(btn.getAttribute('data-stage-id'));
        renderStage(id);
        if (isMobileViewport()) openMobileSheet();
      });

      btn.addEventListener('keydown', e => {
        const id = Number(btn.getAttribute('data-stage-id'));
        let targetId = null;
        if (e.key === 'ArrowRight' || e.key === 'ArrowDown') targetId = id >= stages.length ? 1 : id + 1;
        else if (e.key === 'ArrowLeft' || e.key === 'ArrowUp') targetId = id <= 1 ? stages.length : id - 1;
        else if (e.key === 'Home') targetId = 1;
        else if (e.key === 'End') targetId = stages.length;

        if (targetId !== null) {
          e.preventDefault();
          const nextTab = document.getElementById('hiwStageBtn_' + targetId);
          renderStage(targetId);
          if (nextTab) nextTab.focus();
        }
      });
    });

    prevBtn.addEventListener('click', () => {
      if (activeStageId > 1) renderStage(activeStageId - 1);
    });
    nextBtn.addEventListener('click', () => {
      if (activeStageId < stages.length) renderStage(activeStageId + 1);
    });

    leakageToggle.addEventListener('click', () => {
      const pressed = leakageToggle.getAttribute('aria-pressed') === 'true';
      const next = !pressed;
      leakageToggle.setAttribute('aria-pressed', String(next));
      root.classList.toggle('is-highlight-guards', next);
    });

    studentToggleBtn.addEventListener('click', () => {
      studentOpen = !studentOpen;
      studentToggleBtn.setAttribute('aria-pressed', String(studentOpen));
      studentPanel.hidden = !studentOpen;
      if (studentOpen && !studentData) {
        loadStudentTrace(studentSeed);
      } else if (studentOpen) {
        renderStudentSnapshot();
      }
    });

    showAnotherBtn.addEventListener('click', () => {
      const nextSeed = studentData && studentData.next_seed != null ? studentData.next_seed : studentSeed + 1;
      loadStudentTrace(nextSeed);
    });

    if (studentRetryBtn) {
      studentRetryBtn.addEventListener('click', () => loadStudentTrace(studentSeed));
    }

    if (sheetCloseBtn) sheetCloseBtn.addEventListener('click', closeMobileSheet);
    if (sheetBackdrop) sheetBackdrop.addEventListener('click', closeMobileSheet);

    document.addEventListener('keydown', e => {
      if (!detailWrap || !detailWrap.classList.contains('is-sheet-open')) return;
      if (e.key === 'Escape') {
        e.preventDefault();
        closeMobileSheet();
        return;
      }
      if (e.key === 'Tab') {
        const focusable = detailWrap.querySelectorAll('a[href], button:not([disabled]), [tabindex]:not([tabindex="-1"])');
        if (!focusable.length) return;
        const first = focusable[0];
        const last = focusable[focusable.length - 1];
        if (e.shiftKey && document.activeElement === first) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && document.activeElement === last) {
          e.preventDefault();
          first.focus();
        }
      }
    });

    window.addEventListener('hashchange', () => {
      const hashId = parseHashStageId();
      if (hashId) renderStage(hashId, { skipHash: true });
    });

    window.addEventListener('resize', () => {
      if (benchChart && !benchChart.isDisposed()) benchChart.resize();
      if (!isMobileViewport() && detailWrap && detailWrap.classList.contains('is-sheet-open')) {
        detailWrap.classList.remove('is-sheet-open');
        if (sheetBackdrop) sheetBackdrop.hidden = true;
      }
    });

    window.addEventListener('learnlift:themechange', () => {
      if (!chartWrap.hidden) renderStage8Chart();
    });

    const initialStage = parseHashStageId() || 1;
    renderStage(initialStage, { skipHash: !window.location.hash });
  }

  document.addEventListener('DOMContentLoaded', init);
})(window, document);
