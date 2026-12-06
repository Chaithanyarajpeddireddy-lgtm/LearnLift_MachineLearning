/* ==========================================================================
   Unsupervised Clustering & Manifold Runner (/unsupervised)
   - Config-driven UI for 6 algorithms with accessible tablist + URL sync
   - Single data-state panel (idle | loading | success | error), AbortController,
     stale-response guard, elapsed-seconds indicator, & per-tab session cache
   ========================================================================== */

(function (window, document) {
  'use strict';

  const ALGO_CONFIG = {
    kmeans: {
      title: 'K-Means clustering',
      family: 'Partitioning',
      desc: 'Partitions standardized student engagement vectors into k clusters minimizing inertia.',
      mode: 'clusters',
      params: [
        { id: 'k', label: 'Clusters (k)', type: 'select', options: [2, 3, 4, 5, 6].map(v => ({ value: String(v), label: 'k = ' + v })), defaultVal: '3' }
      ]
    },
    hierarchical: {
      title: 'Hierarchical clustering',
      family: 'Agglomerative',
      desc: 'Bottom-up hierarchical clustering merging student cohorts recursively by linkage distance.',
      mode: 'clusters',
      params: [
        { id: 'k', label: 'Clusters (k)', type: 'select', options: [2, 3, 4, 5, 6].map(v => ({ value: String(v), label: 'k = ' + v })), defaultVal: '3' },
        { id: 'linkage', label: 'Linkage', type: 'select', options: [
          { value: 'ward', label: 'Ward (min variance)' },
          { value: 'complete', label: 'Complete (max distance)' },
          { value: 'average', label: 'Average' }
        ], defaultVal: 'ward' }
      ]
    },
    dbscan: {
      title: 'DBSCAN density',
      family: 'Density-based',
      desc: 'Groups dense student neighborhoods and isolates sparse outlier enrollments without fixing k.',
      mode: 'clusters',
      params: [
        { id: 'eps', label: 'Radius (epsilon)', type: 'select', options: [
          { value: '0.4', label: '0.4 (tight)' },
          { value: '0.6', label: '0.6 (standard)' },
          { value: '0.8', label: '0.8 (broader)' },
          { value: '1.0', label: '1.0 (coarse)' }
        ], defaultVal: '0.6' },
        { id: 'min_samples', label: 'Min samples', type: 'select', options: [
          { value: '3', label: '3 students' },
          { value: '5', label: '5 students' },
          { value: '10', label: '10 students' }
        ], defaultVal: '5' }
      ]
    },
    pca: {
      title: 'PCA projection',
      family: 'Linear projection',
      desc: 'Orthogonal transformation finding axes of maximum variance across student engagement features.',
      mode: 'binary',
      params: [
        { id: 'n_components', label: 'Components', type: 'select', options: [2, 3, 4, 5].map(v => ({ value: String(v), label: v + ' components' })), defaultVal: '4' }
      ]
    },
    tsne: {
      title: 't-SNE embedding',
      family: 'Neighborhood manifold',
      desc: 'Converts high-dimensional distances into conditional probabilities to preserve local neighborhoods.',
      mode: 'binary',
      params: [
        { id: 'perplexity', label: 'Perplexity', type: 'select', options: [
          { value: '15', label: '15 (local micro-clusters)' },
          { value: '30', label: '30 (balanced)' },
          { value: '45', label: '45 (global)' }
        ], defaultVal: '30' }
      ]
    },
    umap: {
      title: 'UMAP manifold',
      family: 'Topological manifold',
      desc: 'Non-linear manifold projection preserving local student cohorts and global grade progression.',
      mode: 'continuous',
      params: [
        { id: 'n_neighbors', label: 'Neighbors (k)', type: 'select', options: [
          { value: '10', label: '10 (local detail)' },
          { value: '15', label: '15 (standard)' },
          { value: '30', label: '30 (global topology)' }
        ], defaultVal: '15' }
      ]
    }
  };

  function init() {
    const root = document.getElementById('unsupervisedRoot');
    if (!root) return;

    const moduleFilter = window.LEARNLIFT_MODULE || 'ALL';
    const initialState = JSON.parse(document.getElementById('unsupInitialJson').textContent || '{}');
    let activeAlgo = ALGO_CONFIG[initialState.active_tab] ? initialState.active_tab : 'kmeans';

    const tracker = window.LearnLift.createRequestTracker();
    const runCache = new Map();
    let elapsedTimer = null;

    const tablist = document.getElementById('unsupTablist');
    const titleEl = document.getElementById('unsupAlgoTitle');
    const famEl = document.getElementById('unsupAlgoFamily');
    const descEl = document.getElementById('unsupAlgoDesc');
    const paramBar = document.getElementById('unsupParamsRow');
    const runBtn = document.getElementById('runUnsupBtn');
    const retryBtn = document.getElementById('unsupRetryBtn');

    const resultsHost = document.getElementById('unsupResultsHost');
    const loadingName = document.getElementById('unsupLoadingName');
    const loadingElapsed = document.getElementById('unsupLoadingElapsed');
    const errorMsgEl = document.getElementById('unsupErrorMsg');
    const chartFrame = document.getElementById('unsupChartFrame');
    const fallbackHost = document.getElementById('unsupFallbackHost');
    const metricsGrid = document.getElementById('unsupMetaRow');
    const detailsHost = document.getElementById('unsupExtraPanel');
    const profilesHost = document.getElementById('unsupProfilesGrid');
    const dendroCard = document.getElementById('unsupDendroCard');
    const dendroHost = document.getElementById('unsupDendroHost');

    if (tablist) window.LearnLift.initTabs(tablist);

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

    function readCurrentParams() {
      const payload = { algorithm: activeAlgo, module: moduleFilter };
      paramBar.querySelectorAll('[data-param-key]').forEach(sel => {
        const key = sel.getAttribute('data-param-key');
        const val = sel.value;
        payload[key] = key === 'linkage' ? val : Number(val);
      });
      if (activeAlgo === 'tsne') payload.n_iter = 500;
      if (activeAlgo === 'umap') payload.min_dist = 0.1;
      return payload;
    }

    function makeCacheKey(algo, params) {
      return algo + '|' + JSON.stringify(params || readCurrentParams());
    }

    function syncTabUI() {
      const cfg = ALGO_CONFIG[activeAlgo];
      famEl.textContent = cfg.family;
      titleEl.textContent = cfg.title;
      descEl.textContent = cfg.desc;

      document.querySelectorAll('#unsupTablist [role="tab"]').forEach(btn => {
        const isSel = btn.getAttribute('data-algo') === activeAlgo;
        btn.setAttribute('aria-selected', String(isSel));
        btn.classList.toggle('active', isSel);
      });

      paramBar.textContent = '';
      cfg.params.forEach(p => {
        const wrap = document.createElement('div');
        wrap.className = 'll-row-gap';

        const lbl = document.createElement('label');
        lbl.htmlFor = 'unsup_param_' + p.id;
        lbl.className = 'll-stat-label';
        lbl.textContent = p.label;

        const sel = document.createElement('select');
        sel.id = 'unsup_param_' + p.id;
        sel.className = 'll-input';
        sel.setAttribute('data-param-key', p.id);
        p.options.forEach(optSpec => {
          const opt = document.createElement('option');
          opt.value = optSpec.value;
          opt.textContent = optSpec.label;
          const initVal = initialState.defaults && initialState.defaults[p.id];
          if (initVal != null && String(initVal) === optSpec.value) opt.selected = true;
          else if (optSpec.value === p.defaultVal && initVal == null) opt.selected = true;
          sel.appendChild(opt);
        });
        sel.addEventListener('change', syncSelectionState);

        wrap.appendChild(lbl);
        wrap.appendChild(sel);
        paramBar.appendChild(wrap);
      });

      const url = new URL(window.location.href);
      url.searchParams.set('tab', activeAlgo);
      window.history.replaceState({}, '', url.toString());
    }

    function addMetaBadge(text) {
      const span = document.createElement('span');
      span.className = 'll-badge ll-badge-meta ll-tabular-nums';
      span.textContent = text;
      metricsGrid.appendChild(span);
    }

    function renderProfileCards(profiles, prefix) {
      profilesHost.textContent = '';
      if (!profiles || !profiles.length) {
        profilesHost.hidden = true;
        return;
      }
      profilesHost.hidden = false;
      profiles.forEach(p => {
        const card = document.createElement('div');
        card.className = 'll-card-inner ll-stack-sm';

        const top = document.createElement('div');
        top.className = 'll-toolbar';
        const tag = document.createElement('span');
        tag.className = 'll-badge ll-badge-meta';
        tag.textContent = prefix + ' #' + p.cluster_id;
        const cnt = document.createElement('strong');
        cnt.textContent = p.student_count + ' (' + p.pct_of_total + '%)';
        top.appendChild(tag);
        top.appendChild(cnt);

        const dl = document.createElement('dl');
        dl.className = 'stat-list';
        [
          ['Avg score', p.avg_score + '%'],
          ['Assessments', String(p.avg_assessments)],
          ['Credits', p.avg_credits + ' cr'],
          ['Prior attempts', String(p.avg_attempts)]
        ].forEach(pair => {
          const r = document.createElement('div');
          const dt = document.createElement('dt');
          dt.textContent = pair[0];
          const dd = document.createElement('dd');
          dd.textContent = pair[1];
          r.appendChild(dt);
          r.appendChild(dd);
          dl.appendChild(r);
        });

        card.appendChild(top);
        card.appendChild(dl);
        profilesHost.appendChild(card);
      });
    }

    function renderResults(algo, r, fromCache) {
      const cfg = ALGO_CONFIG[algo];
      metricsGrid.textContent = '';
      detailsHost.textContent = '';
      profilesHost.textContent = '';
      if (fallbackHost) fallbackHost.textContent = '';
      if (dendroHost) dendroHost.textContent = '';
      dendroCard.hidden = true;

      if (fromCache) addMetaBadge('Last run');
      if (r.fit_time_ms != null) addMetaBadge(window.LearnLift.formatFitTime(r.fit_time_ms));
      if (r.silhouette_score != null) addMetaBadge('Silhouette ' + String(r.silhouette_score));
      if (r.cumulative_variance != null) addMetaBadge('Variance ' + r.cumulative_variance + '%');
      if (r.n_clusters != null) addMetaBadge(String(r.n_clusters) + ' clusters');
      if (r.n_noise != null) addMetaBadge('Outliers ' + r.n_noise + ' (' + r.noise_pct + '%)');

      const fallbackSrc = r.cluster_plot || r.dbscan_plot || r.pca_plot || r.tsne_plot || r.umap_plot || '';
      if (chartFrame) chartFrame.hidden = false;
      const chartInstance = (r.points && r.points.length && window.LearnLiftCharts)
        ? window.LearnLiftCharts.renderUnsupervisedScatter('unsupScatterChart', {
            points: r.points,
            centers: r.centers || [],
            mode: cfg.mode,
            xLabel: r.x_label,
            yLabel: r.y_label,
            title: cfg.title
          })
        : null;

      if (!chartInstance && fallbackSrc && fallbackHost) {
        if (chartFrame) chartFrame.hidden = true;
        const img = document.createElement('img');
        img.className = 'll-responsive-img';
        img.alt = cfg.title + ' fallback projection';
        img.src = 'data:image/png;base64,' + fallbackSrc;
        fallbackHost.appendChild(img);
      }

      if (algo === 'kmeans' && r.k_range) {
        const title = document.createElement('h3');
        title.className = 'll-section-title';
        title.textContent = 'Elbow inertia and silhouette scores';
        detailsHost.appendChild(title);

        const wrap = document.createElement('div');
        wrap.className = 'll-table-wrap';
        const tbl = document.createElement('table');
        tbl.className = 'll-table';
        const thead = document.createElement('thead');
        const htr = document.createElement('tr');
        ['Clusters (k)', 'Inertia', 'Silhouette score', 'Separation'].forEach(h => {
          const th = document.createElement('th');
          th.textContent = h;
          htr.appendChild(th);
        });
        thead.appendChild(htr);
        tbl.appendChild(thead);

        const tbody = document.createElement('tbody');
        r.k_range.forEach((kv, i) => {
          const tr = document.createElement('tr');
          if (kv === r.k) tr.className = 'row-highlight';
          const sil = r.silhouette_scores[i];
          [
            'k = ' + kv,
            Number(r.elbow_inertias[i]).toLocaleString(undefined, { maximumFractionDigits: 1 }),
            String(sil),
            sil >= 0.28 ? 'Optimal' : 'Moderate'
          ].forEach(txt => {
            const td = document.createElement('td');
            td.textContent = txt;
            tr.appendChild(td);
          });
          tbody.appendChild(tr);
        });
        tbl.appendChild(tbody);
        wrap.appendChild(tbl);
        detailsHost.appendChild(wrap);
        renderProfileCards(r.profiles, 'Cluster');
      } else if (algo === 'hierarchical') {
        if (r.dendrogram_plot && dendroHost) {
          dendroCard.hidden = false;
          const img = document.createElement('img');
          img.className = 'll-responsive-img';
          img.alt = 'Hierarchical clustering dendrogram';
          img.src = 'data:image/png;base64,' + r.dendrogram_plot;
          dendroHost.appendChild(img);
        }
        renderProfileCards(r.profiles, 'Branch');
      } else if (algo === 'dbscan' && r.anomaly_stats) {
        const title = document.createElement('h3');
        title.className = 'll-section-title';
        title.textContent = 'Clustered cohorts versus noise outliers';
        detailsHost.appendChild(title);

        const dl = document.createElement('dl');
        dl.className = 'stat-list';
        [
          ['Clustered avg grade', r.anomaly_stats.normal_avg_score + '%'],
          ['Outlier avg grade', r.anomaly_stats.noise_avg_score + '%'],
          ['Clustered avg credits', r.anomaly_stats.normal_avg_credits + ' cr'],
          ['Outlier avg credits', r.anomaly_stats.noise_avg_credits + ' cr'],
          ['Clustered assessments', String(r.anomaly_stats.normal_avg_assessments)],
          ['Outlier assessments', String(r.anomaly_stats.noise_avg_assessments)]
        ].forEach(pair => {
          const row = document.createElement('div');
          const dt = document.createElement('dt');
          dt.textContent = pair[0];
          const dd = document.createElement('dd');
          dd.textContent = pair[1];
          row.appendChild(dt);
          row.appendChild(dd);
          dl.appendChild(row);
        });
        detailsHost.appendChild(dl);
      } else if (algo === 'pca' && r.explained_variance) {
        const title = document.createElement('h3');
        title.className = 'll-section-title';
        title.textContent = 'Explained variance by component';
        detailsHost.appendChild(title);

        const list = document.createElement('div');
        list.className = 'progress-list';
        r.explained_variance.forEach((ev, idx) => {
          const item = document.createElement('div');
          const lbl = document.createElement('div');
          lbl.className = 'progress-label';
          const lSpan = document.createElement('span');
          lSpan.textContent = 'PC' + (idx + 1);
          const rSpan = document.createElement('strong');
          rSpan.textContent = ev + '%';
          lbl.appendChild(lSpan);
          lbl.appendChild(rSpan);

          const bar = document.createElement('div');
          bar.className = 'progress-bar';
          const fill = document.createElement('div');
          fill.className = 'progress-fill';
          fill.style.width = Math.min(100, ev * 1.5) + '%';
          bar.appendChild(fill);

          item.appendChild(lbl);
          item.appendChild(bar);
          list.appendChild(item);
        });
        detailsHost.appendChild(list);
      }

      window.LearnLift.setPanelState(resultsHost, 'success');
    }

    function syncSelectionState() {
      tracker.abort();
      stopElapsedTimer();
      window.LearnLift.setButtonLoading(runBtn, false);
      const key = makeCacheKey(activeAlgo, readCurrentParams());
      const cached = runCache.get(key);
      if (cached) {
        renderResults(activeAlgo, cached, true);
      } else {
        window.LearnLift.setPanelState(resultsHost, 'idle');
      }
    }

    async function runActiveAlgorithm() {
      const req = tracker.next();
      const capturedAlgo = activeAlgo;
      const payload = readCurrentParams();
      const cacheKey = makeCacheKey(capturedAlgo, payload);
      const cfg = ALGO_CONFIG[capturedAlgo];

      if (loadingName) loadingName.textContent = cfg ? cfg.title : capturedAlgo;
      window.LearnLift.setPanelState(resultsHost, 'loading');
      window.LearnLift.setButtonLoading(runBtn, true);
      startElapsedTimer();

      try {
        const data = await window.LearnLift.apiPost('/api/run-unsupervised', payload, { signal: req.signal });
        if (!tracker.isLatest(req.id) || cacheKey !== makeCacheKey(activeAlgo, readCurrentParams())) return;

        runCache.set(cacheKey, data.result);
        renderResults(capturedAlgo, data.result, false);
      } catch (err) {
        if (err && err.name === 'AbortError') return;
        if (!tracker.isLatest(req.id)) return;
        if (errorMsgEl) errorMsgEl.textContent = (err && err.message) || 'Unsupervised run failed.';
        window.LearnLift.setPanelState(resultsHost, 'error');
      } finally {
        if (tracker.isLatest(req.id)) {
          stopElapsedTimer();
          window.LearnLift.setButtonLoading(runBtn, false);
        }
      }
    }

    document.querySelectorAll('#unsupTablist [role="tab"]').forEach(btn => {
      btn.addEventListener('click', () => {
        const nextAlgo = btn.getAttribute('data-algo');
        if (!ALGO_CONFIG[nextAlgo] || nextAlgo === activeAlgo) return;
        activeAlgo = nextAlgo;
        syncTabUI();
        syncSelectionState();
      });
    });

    runBtn.addEventListener('click', runActiveAlgorithm);
    if (retryBtn) retryBtn.addEventListener('click', runActiveAlgorithm);

    syncTabUI();
    if (initialState.initial_result) {
      const initKey = makeCacheKey(activeAlgo, readCurrentParams());
      runCache.set(initKey, initialState.initial_result);
      renderResults(activeAlgo, initialState.initial_result, false);
    } else {
      window.LearnLift.setPanelState(resultsHost, 'idle');
    }
  }

  document.addEventListener('DOMContentLoaded', init);
})(window, document);
