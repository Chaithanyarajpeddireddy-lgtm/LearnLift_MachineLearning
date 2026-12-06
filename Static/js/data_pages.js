/* ==========================================================================
   Data Pipeline Pages Controller (/dataset, /eda, /visualization)
   - Dataset schema live column search
   - EDA & Visualizations Apache ECharts rendering + fallback handling
   ========================================================================== */

(function (window, document) {
  'use strict';

  function initDatasetSearch() {
    const input = document.getElementById('schemaSearchInput');
    const tbody = document.getElementById('schemaTableBody');
    if (!input || !tbody) return;

    input.addEventListener('input', () => {
      const q = (input.value || '').trim().toLowerCase();
      tbody.querySelectorAll('tr').forEach(tr => {
        const name = (tr.getAttribute('data-col-name') || '').toLowerCase();
        tr.hidden = Boolean(q && !name.includes(q));
      });
    });
  }

  function initEdaCharts() {
    const host = document.getElementById('edaPageRoot');
    if (!host || !window.LearnLiftCharts) return;

    const edaData = JSON.parse(document.getElementById('edaPayloadJson').textContent || '{}');
    const outcomes = Object.entries(edaData.outcome_counts || {}).map(([label, count]) => ({ label, count }));
    window.LearnLiftCharts.renderOutcomeBarChart('edaOutcomeChart', outcomes);
    window.LearnLiftCharts.renderEducationPassChart('edaEduChart', edaData.edu_stats || []);

    const ageEl = document.getElementById('edaAgeChart');
    if (ageEl && typeof window.echarts !== 'undefined' && Array.isArray(edaData.age_stats)) {
      const list = edaData.age_stats.map(a => ({
        education: a.age + ' yrs (' + a.count.toLocaleString() + ')',
        count: a.count,
        pass_rate: a.pass_rate,
        avg_score: a.pass_rate
      }));
      const cs = window.getComputedStyle(document.documentElement);
      const chart = window.echarts.init(ageEl);
      const renderAge = () => {
        const c = window.getComputedStyle(document.documentElement);
        chart.setOption({
          animationDuration: 200,
          tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
          grid: { left: 130, right: 24, top: 12, bottom: 26 },
          xAxis: {
            type: 'value',
            max: 100,
            splitLine: { lineStyle: { color: c.getPropertyValue('--border').trim(), type: 'dashed' } },
            axisLabel: { color: c.getPropertyValue('--muted-text').trim(), fontSize: 12, formatter: '{value}%' }
          },
          yAxis: {
            type: 'category',
            data: list.map(d => d.education),
            axisLabel: { color: c.getPropertyValue('--foreground').trim(), fontSize: 12 }
          },
          series: [{
            name: 'Pass rate',
            type: 'bar',
            barMaxWidth: 24,
            data: list.map(d => d.pass_rate),
            itemStyle: { color: cs.getPropertyValue('--chart-1').trim() || '#1e9df1', borderRadius: [0, 6, 6, 0] }
          }]
        });
      };
      renderAge();
      window.addEventListener('resize', () => chart.resize());
      window.addEventListener('learnlift:themechange', renderAge);
    }
  }

  function initVisualizationCharts() {
    const root = document.getElementById('vizPageRoot');
    if (!root) return;

    root.querySelectorAll('[data-export-chart]').forEach(btn => {
      btn.addEventListener('click', () => {
        const chartId = btn.getAttribute('data-export-chart');
        const filename = btn.getAttribute('data-export-name') || (chartId + '.png');
        const exported = window.LearnLiftCharts && window.LearnLiftCharts.exportChartPng(chartId, filename);
        if (exported) return;

        const card = btn.closest('[data-viz-card]');
        const img = card ? card.querySelector('img.ll-responsive-img') : null;
        if (img && img.src) {
          const link = document.createElement('a');
          link.href = img.src;
          link.download = filename;
          document.body.appendChild(link);
          link.click();
          link.remove();
        }
      });
    });

    const payload = JSON.parse(document.getElementById('vizChartsJson').textContent || '{}');
    const specs = [
      { key: 'histogram', chartId: 'vizHistChart', alt: 'Grade distribution fallback', render: 'renderHistogramChart' },
      { key: 'outcomes', chartId: 'vizOutcomeChart', alt: 'Outcome distribution fallback', render: 'renderOutcomeBarChart' },
      { key: 'scatter', chartId: 'vizScatterChart', alt: 'Credit scatter fallback', render: 'renderCreditScatterChart' },
      { key: 'heatmap', chartId: 'vizHeatmapChart', alt: 'Correlation heatmap fallback', render: 'renderCorrelationHeatmap' }
    ];

    const failedKeys = [];
    specs.forEach(spec => {
      const card = root.querySelector('[data-viz-card="' + spec.key + '"]');
      if (!card) return;
      if (card.querySelector('img.ll-responsive-img')) return; // server-side ?fallback=1 mode
      const chartData = payload[spec.key];
      const hasECharts = Boolean(window.LearnLiftCharts && typeof window.echarts !== 'undefined');
      const instance = (hasECharts && chartData)
        ? window.LearnLiftCharts[spec.render](spec.chartId, chartData, { saveAsImage: false })
        : null;
      if (!instance) {
        failedKeys.push(spec);
      }
    });

    if (failedKeys.length) {
      const fallbackUrl = '/api/eda-charts?fallback=1&module=' + encodeURIComponent(window.LEARNLIFT_MODULE || 'ALL');
      fetch(fallbackUrl)
        .then(r => r.json())
        .then(data => {
          const fb = data.fallback_plots || {};
          failedKeys.forEach(spec => {
            const b64 = fb[spec.key];
            const card = root.querySelector('[data-viz-card="' + spec.key + '"]');
            if (!card || !b64) return;
            const frame = card.querySelector('.ll-chart-frame');
            if (frame) frame.hidden = true;
            const img = document.createElement('img');
            img.id = 'vizFallback_' + spec.key;
            img.className = 'll-responsive-img';
            img.alt = spec.alt;
            img.src = 'data:image/png;base64,' + b64;
            card.appendChild(img);
          });
        })
        .catch(() => {});
    }
  }

  function initOverviewCharts() {
    const jsonEl = document.getElementById('overviewChartsJson');
    if (!jsonEl || !window.LearnLiftCharts) return;
    try {
      const data = JSON.parse(jsonEl.textContent || '{}');
      window.LearnLiftCharts.renderOutcomeBarChart('overviewOutcomeChart', data.outcomes || []);
      window.LearnLiftCharts.renderEducationPassChart('overviewEduChart', data.edu_stats || []);
    } catch (_err) {}
  }

  document.addEventListener('DOMContentLoaded', () => {
    initOverviewCharts();
    initDatasetSearch();
    initEdaCharts();
    initVisualizationCharts();
  });
})(window, document);
