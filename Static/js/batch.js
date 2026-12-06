/* ==========================================================================
   Batch Cohort Roster Analyzer Controller (/batch)
   - Zero innerHTML: all table rows and drawer details built via textContent
   - Papa Parse CSV parsing with header validation & template CSV download
   - Carries full student attributes per row, maps API results by student_id
   - Sortable, searchable, paginated table (>50 rows/page) + row detail drawer
   ========================================================================== */

(function (window, document) {
  'use strict';

  function init() {
    const root = document.getElementById('batchRoot');
    if (!root) return;

    const moduleFilter = window.LEARNLIFT_MODULE || 'ALL';
    const initialSamples = JSON.parse(document.getElementById('batchInitialJson').textContent || '[]');

    const PAGE_SIZE = 50;
    let currentPage = 1;
    let tierFilter = 'all';
    let sortState = { key: 'pass_prob_num', dir: 'asc' };

    const rosterMap = new Map();
    let evaluatedOrder = [];
    const batchTracker = window.LearnLift.createRequestTracker();

    const evalBtn = document.getElementById('evaluateCohortBtn');
    const searchEl = document.getElementById('batchSearchInput');
    const tbody = document.getElementById('rosterTbody');
    const pager = document.getElementById('batchPager');
    const pageInfo = document.getElementById('batchPageInfo');
    const prevBtn = document.getElementById('batchPrevBtn');
    const nextBtn = document.getElementById('batchNextBtn');
    const drawer = document.getElementById('studentDetailDrawer');
    const drawerBackdrop = document.getElementById('drawerBackdrop');
    const drawerClose = document.getElementById('drawerCloseBtn');
    const drawerBody = document.getElementById('studentDrawerBody');
    const modSelect = document.getElementById('new_module');

    function normalizeRecord(raw, idx) {
      const idVal = String(raw.id_student || raw.student_id || ('STD-' + (1000 + idx))).trim();
      return {
        id_student: idVal,
        code_module: String(raw.code_module || raw.module || 'BBB').trim(),
        highest_education: String(raw.highest_education || raw.education || 'A Level or Equivalent').trim(),
        imd_band: String(raw.imd_band || '50-60%').trim(),
        age_band: String(raw.age_band || '0-35').trim(),
        gender: String(raw.gender || 'M').trim(),
        disability: String(raw.disability || 'N').trim(),
        studied_credits: Number(raw.studied_credits != null && raw.studied_credits !== '' ? raw.studied_credits : (raw.credits || 60)),
        num_of_prev_attempts: Number(raw.num_of_prev_attempts != null && raw.num_of_prev_attempts !== '' ? raw.num_of_prev_attempts : 0),
        assessments_submitted: Number(raw.assessments_submitted != null && raw.assessments_submitted !== '' ? raw.assessments_submitted : (raw.submitted || 4)),
        registration_lead_time: Number(raw.registration_lead_time != null && raw.registration_lead_time !== '' ? raw.registration_lead_time : 30),
        result: null
      };
    }

    initialSamples.forEach((raw, idx) => {
      const rec = normalizeRecord(raw, idx);
      rosterMap.set(rec.id_student, rec);
    });

    async function loadModuleOptions() {
      try {
        const resp = await fetch('/api/modules');
        const mods = await resp.json();
        if (!Array.isArray(mods) || !modSelect) return;
        const cur = modSelect.value || 'BBB';
        modSelect.textContent = '';
        mods.forEach(m => {
          if (m.id === 'ALL') return;
          const opt = document.createElement('option');
          opt.value = m.id;
          opt.textContent = m.name || ('Module ' + m.id);
          modSelect.appendChild(opt);
        });
        if (Array.from(modSelect.options).some(o => o.value === cur)) {
          modSelect.value = cur;
        }
      } catch (_err) {
        /* fallback to server-rendered options */
      }
    }

    function updateSummaryKPIs(records) {
      let low = 0;
      let mod = 0;
      let high = 0;
      records.forEach(r => {
        if (!r.result) return;
        if (r.result.badge === 'success') low += 1;
        else if (r.result.badge === 'warning') mod += 1;
        else high += 1;
      });
      const total = records.length;
      const denom = Math.max(1, total);

      document.getElementById('kpiTotal').textContent = total.toLocaleString();
      document.getElementById('kpiLowRisk').textContent = low + ' (' + Math.round((low / denom) * 100) + '%)';
      document.getElementById('kpiModRisk').textContent = mod + ' (' + Math.round((mod / denom) * 100) + '%)';
      document.getElementById('kpiHighRisk').textContent = high + ' (' + Math.round((high / denom) * 100) + '%)';

      document.getElementById('cntAll').textContent = String(total);
      document.getElementById('cntSuccess').textContent = String(low);
      document.getElementById('cntWarning').textContent = String(mod);
      document.getElementById('cntDanger').textContent = String(high);
    }

    function getDisplayRecords() {
      const q = (searchEl.value || '').trim().toLowerCase();
      const all = Array.from(rosterMap.values());
      const filtered = all.filter(rec => {
        const tierOk = tierFilter === 'all' || (rec.result && rec.result.badge === tierFilter);
        if (!tierOk) return false;
        if (!q) return true;
        const hay = (rec.id_student + ' ' + rec.code_module + ' ' + rec.highest_education).toLowerCase();
        return hay.includes(q);
      });

      return filtered.slice().sort((a, b) => {
        const val = (rec, key) => {
          if (key === 'id_student') return rec.id_student;
          if (key === 'code_module') return rec.code_module;
          if (key === 'highest_education') return rec.highest_education;
          if (key === 'studied_credits') return rec.studied_credits;
          if (key === 'assessments_submitted') return rec.assessments_submitted;
          if (key === 'grade_num') return rec.result ? parseFloat(rec.result.predicted_grade) : -1;
          if (key === 'pass_prob_num') return rec.result ? parseFloat(rec.result.pass_prob) : -1;
          if (key === 'tier') return rec.result ? rec.result.badge : '';
          return '';
        };
        const av = val(a, sortState.key);
        const bv = val(b, sortState.key);
        if (typeof av === 'number' && typeof bv === 'number') {
          return sortState.dir === 'asc' ? av - bv : bv - av;
        }
        return sortState.dir === 'asc'
          ? String(av).localeCompare(String(bv))
          : String(bv).localeCompare(String(av));
      });
    }

    function openStudentDrawer(rec) {
      if (!drawer || !drawerBody) return;
      drawerBody.textContent = '';

      const items = [
        ['Student ID', '#' + rec.id_student],
        ['Module', rec.code_module],
        ['Prior education', rec.highest_education],
        ['IMD band', rec.imd_band],
        ['Age bracket', rec.age_band],
        ['Gender / Disability', rec.gender + ' / ' + rec.disability],
        ['Enrolled credits', rec.studied_credits + ' cr'],
        ['Previous attempts', String(rec.num_of_prev_attempts)],
        ['Assessments done', String(rec.assessments_submitted)],
        ['Registration lead time', rec.registration_lead_time + ' days']
      ];

      if (rec.result) {
        items.push(['Expected grade', rec.result.predicted_grade]);
        items.push(['Pass probability', rec.result.pass_prob]);
        items.push(['Academic tier', window.LearnLift.mapRiskDisplayLabel(rec.result.badge, rec.result.tier)]);
      }

      const dl = document.createElement('dl');
      dl.className = 'stat-list';
      items.forEach(pair => {
        const row = document.createElement('div');
        const dt = document.createElement('dt');
        dt.textContent = pair[0];
        const dd = document.createElement('dd');
        const strong = document.createElement('strong');
        strong.textContent = pair[1];
        dd.appendChild(strong);
        row.appendChild(dt);
        row.appendChild(dd);
        dl.appendChild(row);
      });
      drawerBody.appendChild(dl);

      drawer.hidden = false;
      drawer.classList.add('is-open');
      if (drawerBackdrop) drawerBackdrop.hidden = false;
      if (drawerClose) drawerClose.focus();
    }

    function closeStudentDrawer() {
      if (!drawer) return;
      drawer.classList.remove('is-open');
      drawer.hidden = true;
      if (drawerBackdrop) drawerBackdrop.hidden = true;
    }

    function renderTable() {
      const list = getDisplayRecords();
      const totalPages = Math.max(1, Math.ceil(list.length / PAGE_SIZE));
      if (currentPage > totalPages) currentPage = totalPages;

      const start = (currentPage - 1) * PAGE_SIZE;
      const slice = list.slice(start, start + PAGE_SIZE);

      tbody.textContent = '';
      if (!slice.length) {
        const tr = document.createElement('tr');
        const td = document.createElement('td');
        td.colSpan = 8;
        td.className = 'll-muted';
        td.textContent = 'No student records match the active filter.';
        tr.appendChild(td);
        tbody.appendChild(tr);
      } else {
        slice.forEach(rec => {
          const tr = document.createElement('tr');
          tr.style.cursor = 'pointer';
          tr.tabIndex = 0;
          tr.addEventListener('click', () => openStudentDrawer(rec));
          tr.addEventListener('keydown', e => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              openStudentDrawer(rec);
            }
          });

          const tdId = document.createElement('td');
          const idStrong = document.createElement('strong');
          idStrong.textContent = '#' + rec.id_student;
          tdId.appendChild(idStrong);

          const tdMod = document.createElement('td');
          const modChip = document.createElement('span');
          modChip.className = 'll-badge ll-badge-meta';
          modChip.textContent = rec.code_module;
          tdMod.appendChild(modChip);

          const tdEdu = document.createElement('td');
          tdEdu.textContent = rec.highest_education;

          const tdCred = document.createElement('td');
          tdCred.textContent = rec.studied_credits + ' cr';

          const tdSub = document.createElement('td');
          tdSub.textContent = String(rec.assessments_submitted);

          const tdGrade = document.createElement('td');
          tdGrade.textContent = rec.result ? rec.result.predicted_grade : 'Pending';

          const tdProb = document.createElement('td');
          tdProb.textContent = rec.result ? rec.result.pass_prob : '--';

          const tdTier = document.createElement('td');
          if (rec.result) {
            const chip = document.createElement('span');
            chip.className = 'll-risk-chip ' + rec.result.badge;
            const iconName = rec.result.badge === 'success' ? 'check-circle' : (rec.result.badge === 'warning' ? 'alert-triangle' : 'alert-circle');
            chip.appendChild(window.LearnLift.createIconSvg(iconName, 14));
            const lbl = document.createElement('span');
            lbl.textContent = window.LearnLift.mapRiskDisplayLabel(rec.result.badge, rec.result.tier);
            chip.appendChild(lbl);
            tdTier.appendChild(chip);
          } else {
            const pending = document.createElement('span');
            pending.className = 'll-badge ll-badge-meta';
            pending.textContent = 'Pending';
            tdTier.appendChild(pending);
          }

          tr.appendChild(tdId);
          tr.appendChild(tdMod);
          tr.appendChild(tdEdu);
          tr.appendChild(tdCred);
          tr.appendChild(tdSub);
          tr.appendChild(tdGrade);
          tr.appendChild(tdProb);
          tr.appendChild(tdTier);
          tbody.appendChild(tr);
        });
      }

      if (list.length > PAGE_SIZE) {
        pager.hidden = false;
        pageInfo.textContent = 'Page ' + currentPage + ' of ' + totalPages + ' (' + list.length + ' rows)';
        prevBtn.disabled = currentPage <= 1;
        nextBtn.disabled = currentPage >= totalPages;
      } else {
        pager.hidden = true;
      }
    }

    async function runBatchPrediction() {
      const req = batchTracker.next();
      const students = Array.from(rosterMap.values()).map(r => ({
        id_student: r.id_student,
        code_module: r.code_module,
        highest_education: r.highest_education,
        imd_band: r.imd_band,
        age_band: r.age_band,
        gender: r.gender,
        disability: r.disability,
        studied_credits: r.studied_credits,
        num_of_prev_attempts: r.num_of_prev_attempts,
        assessments_submitted: r.assessments_submitted,
        registration_lead_time: r.registration_lead_time
      }));

      window.LearnLift.clearErrorBanner('rosterPanel');
      window.LearnLift.setButtonLoading(evalBtn, true);

      try {
        const data = await window.LearnLift.apiPost('/api/batch-predict', {
          students: students,
          module: moduleFilter
        }, { signal: req.signal });
        if (!batchTracker.isLatest(req.id)) return;
        evaluatedOrder = data.results || [];
        evaluatedOrder.forEach(res => {
          const sid = String(res.student_id);
          if (rosterMap.has(sid)) {
            rosterMap.get(sid).result = res;
          }
        });
        updateSummaryKPIs(Array.from(rosterMap.values()));
        renderTable();
      } catch (err) {
        if (err && err.name === 'AbortError') return;
        if (!batchTracker.isLatest(req.id)) return;
        window.LearnLift.showErrorBanner('rosterPanel', err.message || 'Batch prediction failed');
      } finally {
        if (batchTracker.isLatest(req.id)) {
          window.LearnLift.setButtonLoading(evalBtn, false);
        }
      }
    }

    function handleCsvUpload(event) {
      const file = event.target.files[0];
      if (!file) return;
      window.LearnLift.clearErrorBanner('rosterPanel');

      if (typeof window.Papa === 'undefined') {
        window.LearnLift.showErrorBanner('rosterPanel', 'CSV parser failed to load.');
        return;
      }

      window.Papa.parse(file, {
        header: true,
        skipEmptyLines: 'greedy',
        transformHeader: h => String(h || '').trim().toLowerCase(),
        complete: function (results) {
          if (results.errors && results.errors.length > 0) {
            const firstErr = results.errors[0];
            window.LearnLift.showErrorBanner('rosterPanel', 'CSV parse error near row ' + ((firstErr.row || 0) + 1) + ': ' + firstErr.message);
            return;
          }

          const fields = (results.meta && results.meta.fields) || [];
          const hasModuleOrCredits = fields.includes('code_module') || fields.includes('module') || fields.includes('studied_credits') || fields.includes('credits');
          if (!hasModuleOrCredits) {
            window.LearnLift.showErrorBanner('rosterPanel', 'Invalid CSV header. Expected columns such as id_student, code_module, studied_credits, assessments_submitted.');
            return;
          }

          const validRows = (results.data || []).filter(row => Object.values(row).some(v => String(v || '').trim() !== ''));
          if (!validRows.length) {
            window.LearnLift.showErrorBanner('rosterPanel', 'Uploaded CSV has no student rows.');
            return;
          }

          const rowErrors = [];
          const parsedRecords = [];
          validRows.forEach((raw, idx) => {
            const rec = normalizeRecord(raw, idx);
            if (Number.isNaN(rec.studied_credits) || rec.studied_credits < 0 || Number.isNaN(rec.assessments_submitted) || rec.assessments_submitted < 0) {
              rowErrors.push('Row ' + (idx + 2) + ': invalid numeric credits or assessments');
            } else {
              parsedRecords.push(rec);
            }
          });

          if (rowErrors.length) {
            window.LearnLift.showErrorBanner('rosterPanel', rowErrors.slice(0, 3).join('; '));
          }
          if (!parsedRecords.length) return;

          rosterMap.clear();
          parsedRecords.forEach(r => rosterMap.set(r.id_student, r));
          currentPage = 1;
          renderTable();
          runBatchPrediction();
          window.LearnLift.toast('Loaded ' + parsedRecords.length + ' student records.', 'success');
        }
      });
    }

    function downloadTemplateCsv() {
      const rows = [
        'id_student,code_module,highest_education,imd_band,age_band,gender,disability,studied_credits,num_of_prev_attempts,assessments_submitted,registration_lead_time',
        'STD-9001,BBB,"A Level or Equivalent",50-60%,0-35,M,N,60,0,5,35',
        'STD-9002,EEE,"Lower Than A Level",10-20%,35-55,F,N,120,1,1,5'
      ];
      const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8;' });
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'learnlift_roster_template.csv';
      a.click();
      window.URL.revokeObjectURL(url);
    }

    function exportCsv() {
      const all = Array.from(rosterMap.values());
      if (!all.length) return;
      const headers = ['id_student', 'code_module', 'highest_education', 'imd_band', 'age_band', 'gender', 'disability', 'studied_credits', 'num_of_prev_attempts', 'assessments_submitted', 'registration_lead_time', 'predicted_grade', 'pass_prob', 'tier'];
      const esc = v => '"' + String(v == null ? '' : v).replace(/"/g, '""') + '"';
      const lines = [headers.join(',')];
      all.forEach(r => {
        lines.push([
          esc(r.id_student), esc(r.code_module), esc(r.highest_education),
          esc(r.imd_band), esc(r.age_band), esc(r.gender), esc(r.disability),
          esc(r.studied_credits), esc(r.num_of_prev_attempts), esc(r.assessments_submitted),
          esc(r.registration_lead_time),
          esc(r.result ? r.result.predicted_grade : ''),
          esc(r.result ? r.result.pass_prob : ''),
          esc(r.result ? window.LearnLift.mapRiskDisplayLabel(r.result.badge, r.result.tier) : '')
        ].join(','));
      });
      const blob = new Blob([lines.join('\n')], { type: 'text/csv;charset=utf-8;' });
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = 'learnlift_cohort_evaluation.csv';
      a.click();
      window.URL.revokeObjectURL(url);
    }

    document.getElementById('addStudentForm').addEventListener('submit', e => {
      e.preventDefault();
      const rec = normalizeRecord({
        id_student: document.getElementById('new_id').value.trim(),
        code_module: document.getElementById('new_module').value,
        highest_education: document.getElementById('new_edu').value,
        imd_band: document.getElementById('new_imd').value,
        age_band: document.getElementById('new_age').value,
        gender: document.getElementById('new_gender').value,
        disability: document.getElementById('new_disability').value,
        studied_credits: document.getElementById('new_credits').value,
        num_of_prev_attempts: document.getElementById('new_attempts').value,
        assessments_submitted: document.getElementById('new_submitted').value,
        registration_lead_time: document.getElementById('new_lead_time').value
      }, rosterMap.size + 1);
      rosterMap.set(rec.id_student, rec);
      document.getElementById('new_id').value = 'STD-' + Math.floor(1000 + Math.random() * 9000);
      renderTable();
      runBatchPrediction();
    });

    document.querySelectorAll('[data-tier-filter]').forEach(btn => {
      btn.addEventListener('click', () => {
        tierFilter = btn.getAttribute('data-tier-filter');
        document.querySelectorAll('[data-tier-filter]').forEach(b => {
          b.setAttribute('aria-selected', b === btn ? 'true' : 'false');
        });
        currentPage = 1;
        renderTable();
      });
    });

    document.querySelectorAll('#rosterTable .ll-sort-btn').forEach(btn => {
      btn.addEventListener('click', () => {
        const key = btn.getAttribute('data-sort-key');
        if (sortState.key === key) {
          sortState.dir = sortState.dir === 'asc' ? 'desc' : 'asc';
        } else {
          sortState.key = key;
          sortState.dir = 'asc';
        }
        renderTable();
      });
    });

    evalBtn.addEventListener('click', runBatchPrediction);
    searchEl.addEventListener('input', () => { currentPage = 1; renderTable(); });
    document.getElementById('rosterCsvInput').addEventListener('change', handleCsvUpload);
    document.getElementById('uploadCsvBtn').addEventListener('click', () => document.getElementById('rosterCsvInput').click());
    document.getElementById('templateCsvBtn').addEventListener('click', downloadTemplateCsv);
    document.getElementById('exportCsvBtn').addEventListener('click', exportCsv);
    prevBtn.addEventListener('click', () => { if (currentPage > 1) { currentPage -= 1; renderTable(); } });
    nextBtn.addEventListener('click', () => { currentPage += 1; renderTable(); });
    if (drawerClose) drawerClose.addEventListener('click', closeStudentDrawer);
    if (drawerBackdrop) drawerBackdrop.addEventListener('click', closeStudentDrawer);
    document.addEventListener('keydown', e => {
      if (e.key === 'Escape' && drawer && !drawer.hidden) closeStudentDrawer();
    });

    loadModuleOptions();
    renderTable();
    runBatchPrediction();
  }

  document.addEventListener('DOMContentLoaded', init);
})(window, document);
