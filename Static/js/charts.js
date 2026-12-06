/* ==========================================================================
   LearnLift Shared Apache ECharts Wrapper
   - Reads CSS theme variables at runtime & re-renders on themechange
   - Enforces tabular labels, 12px axis text, outcome color semantics,
     built-in saveAsImage export where enabled, & .sr-only data tables
   ========================================================================== */

(function (window, document) {
  'use strict';

  const instances = new Map();
  let resizeBound = false;

  function readThemeColors() {
    const cs = window.getComputedStyle(document.documentElement);
    const get = (name, fb) => (cs.getPropertyValue(name) || '').trim() || fb;
    return {
      fg: get('--foreground', '#0f1419'),
      muted: get('--muted-text', '#536471'),
      border: get('--border', '#e1eaef'),
      card: get('--card', '#f7f8f8'),
      bg: get('--background', '#ffffff'),
      popover: get('--popover', '#ffffff'),
      popoverFg: get('--popover-foreground', '#0f1419'),
      primary: get('--primary', '#1e9df1'),
      primaryStrong: get('--primary-strong', '#0968aa'),
      chart1: get('--chart-1', '#1e9df1'),
      chart2: get('--chart-2', '#00b87a'),
      chart3: get('--chart-3', '#f7b928'),
      chart4: get('--chart-4', '#17bf63'),
      chart5: get('--chart-5', '#e0245e'),
      destructive: get('--destructive', '#f4212e')
    };
  }

  function outcomeColor(label, c) {
    const lower = String(label || '').toLowerCase();
    if (lower.includes('distinction')) return c.chart2;
    if (lower.includes('pass')) return c.chart1;
    if (lower.includes('fail')) return c.destructive;
    if (lower.includes('withdrawn')) return c.chart3;
    return c.chart4;
  }

  function ensureHiddenTable(container, caption, headers, rows) {
    const host = container.parentElement;
    if (!host) return;
    let table = host.querySelector(':scope > table.ll-chart-sr-table');
    if (!table) {
      table = document.createElement('table');
      table.className = 'sr-only ll-chart-sr-table';
      host.appendChild(table);
    }
    table.textContent = '';

    const cap = document.createElement('caption');
    cap.textContent = caption;
    table.appendChild(cap);

    const thead = document.createElement('thead');
    const htr = document.createElement('tr');
    headers.forEach(h => {
      const th = document.createElement('th');
      th.scope = 'col';
      th.textContent = h;
      htr.appendChild(th);
    });
    thead.appendChild(htr);
    table.appendChild(thead);

    const tbody = document.createElement('tbody');
    rows.slice(0, 60).forEach(r => {
      const tr = document.createElement('tr');
      r.forEach(cell => {
        const td = document.createElement('td');
        td.textContent = String(cell);
        tr.appendChild(td);
      });
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
  }

  function bindGlobalResize() {
    if (resizeBound) return;
    resizeBound = true;
    window.addEventListener('resize', () => {
      instances.forEach(entry => {
        if (entry.chart && !entry.chart.isDisposed()) entry.chart.resize();
      });
    });
    window.addEventListener('learnlift:themechange', () => {
      instances.forEach((entry, id) => {
        const el = document.getElementById(id);
        if (el && entry.renderFn) entry.renderFn();
      });
    });
  }

  function mountChart(containerId, ariaLabel, buildOptionFn, tableSpec) {
    const el = document.getElementById(containerId);
    if (!el || typeof window.echarts === 'undefined') return null;

    bindGlobalResize();
    el.setAttribute('role', 'img');
    el.setAttribute('aria-label', ariaLabel);

    try {
      const draw = () => {
        const colors = readThemeColors();
        let chart = window.echarts.getInstanceByDom(el);
        if (!chart) chart = window.echarts.init(el);
        const opt = buildOptionFn(colors);
        chart.setOption(opt, true);
        if (tableSpec) {
          ensureHiddenTable(el, ariaLabel, tableSpec.headers, tableSpec.rows);
        }
        return chart;
      };

      const chart = draw();
      instances.set(containerId, { chart: chart, renderFn: draw });

      if (typeof window.ResizeObserver !== 'undefined' && !el._llResizeObserved) {
        el._llResizeObserved = true;
        const ro = new window.ResizeObserver(() => {
          if (chart && !chart.isDisposed()) chart.resize();
        });
        ro.observe(el);
      }
      return chart;
    } catch (_err) {
      return null;
    }
  }

  function baseTooltip(c) {
    return {
      backgroundColor: c.popover,
      borderColor: c.border,
      borderWidth: 1,
      textStyle: { color: c.popoverFg, fontSize: 12, fontFamily: 'Open Sans, sans-serif' }
    };
  }

  function renderOutcomeBarChart(containerId, outcomes, options) {
    const opts = options || {};
    const list = outcomes || [];
    const total = list.reduce((s, d) => s + Number(d.count || 0), 0);
    return mountChart(
      containerId,
      'Course outcome distribution across Distinction, Pass, Fail, and Withdrawn',
      c => ({
        animationDuration: 220,
        tooltip: Object.assign({}, baseTooltip(c), {
          trigger: 'axis',
          axisPointer: { type: 'shadow' },
          valueFormatter: v => Number(v).toLocaleString() + (total ? ' (' + ((v / total) * 100).toFixed(1) + '%)' : '')
        }),
        toolbox: opts.saveAsImage ? { right: 8, feature: { saveAsImage: { title: 'Save PNG', pixelRatio: 2 } } } : undefined,
        grid: { left: 48, right: 16, top: opts.saveAsImage ? 36 : 16, bottom: 28 },
        xAxis: {
          type: 'category',
          data: list.map(d => d.label),
          axisLine: { lineStyle: { color: c.border } },
          axisLabel: { color: c.muted, fontSize: 12 }
        },
        yAxis: {
          type: 'value',
          splitLine: { lineStyle: { color: c.border, type: 'dashed' } },
          axisLabel: { color: c.muted, fontSize: 12 }
        },
        series: [{
          type: 'bar',
          barMaxWidth: 48,
          data: list.map(d => ({
            value: d.count,
            itemStyle: { color: outcomeColor(d.label, c), borderRadius: [6, 6, 0, 0] }
          })),
          label: {
            show: true,
            position: 'top',
            color: c.fg,
            fontSize: 12,
            formatter: p => Number(p.value).toLocaleString()
          }
        }]
      }),
      {
        headers: ['Outcome', 'Enrollments', 'Share'],
        rows: list.map(d => [d.label, d.count, total ? ((d.count / total) * 100).toFixed(1) + '%' : '0%'])
      }
    );
  }

  function renderEducationPassChart(containerId, eduStats) {
    const list = (eduStats || []).slice().reverse();
    return mountChart(
      containerId,
      'Pass rate and mean score by prior education level',
      c => ({
        animationDuration: 220,
        tooltip: Object.assign({}, baseTooltip(c), {
          trigger: 'axis',
          axisPointer: { type: 'shadow' }
        }),
        grid: { left: 165, right: 28, top: 12, bottom: 26 },
        xAxis: {
          type: 'value',
          max: 100,
          splitLine: { lineStyle: { color: c.border, type: 'dashed' } },
          axisLabel: { color: c.muted, fontSize: 12, formatter: '{value}%' }
        },
        yAxis: {
          type: 'category',
          data: list.map(d => d.education),
          axisLine: { lineStyle: { color: c.border } },
          axisLabel: { color: c.fg, fontSize: 12, width: 150, overflow: 'truncate' }
        },
        series: [
          {
            name: 'Pass rate',
            type: 'bar',
            barMaxWidth: 16,
            data: list.map(d => d.pass_rate),
            itemStyle: { color: c.chart1, borderRadius: [0, 6, 6, 0] }
          },
          {
            name: 'Mean score',
            type: 'bar',
            barMaxWidth: 16,
            data: list.map(d => d.avg_score),
            itemStyle: { color: c.chart2, borderRadius: [0, 6, 6, 0] }
          }
        ]
      }),
      {
        headers: ['Education', 'Students', 'Pass rate (%)', 'Mean score (%)'],
        rows: (eduStats || []).map(d => [d.education, d.count, d.pass_rate + '%', d.avg_score + '%'])
      }
    );
  }

  function renderHistogramChart(containerId, hist, options) {
    const opts = options || {};
    if (!hist || !hist.labels) return null;
    return mountChart(
      containerId,
      'Assessment score distribution histogram',
      c => ({
        animationDuration: 220,
        tooltip: Object.assign({}, baseTooltip(c), { trigger: 'axis', axisPointer: { type: 'shadow' } }),
        toolbox: opts.saveAsImage ? { right: 8, feature: { saveAsImage: { title: 'Save PNG', pixelRatio: 2 } } } : undefined,
        grid: { left: 48, right: 16, top: opts.saveAsImage ? 36 : 16, bottom: 38 },
        xAxis: {
          type: 'category',
          data: hist.labels,
          axisLine: { lineStyle: { color: c.border } },
          axisLabel: { color: c.muted, fontSize: 12, interval: 3 }
        },
        yAxis: {
          type: 'value',
          splitLine: { lineStyle: { color: c.border, type: 'dashed' } },
          axisLabel: { color: c.muted, fontSize: 12 }
        },
        series: [{
          name: 'Students',
          type: 'bar',
          data: hist.counts,
          itemStyle: { color: c.chart1, borderRadius: [4, 4, 0, 0] }
        }]
      }),
      {
        headers: ['Score bin', 'Students'],
        rows: hist.labels.map((lbl, idx) => [lbl, hist.counts[idx]])
      }
    );
  }

  function renderCreditScatterChart(containerId, points, options) {
    const opts = options || {};
    const passPts = [];
    const riskPts = [];
    (points || []).forEach(p => {
      const pair = [p.credits, p.score];
      if (p.passed === 1) passPts.push(pair);
      else riskPts.push(pair);
    });
    return mountChart(
      containerId,
      'Scatter plot comparing enrolled study credits against weighted assessment grade',
      c => ({
        animationDuration: 200,
        tooltip: Object.assign({}, baseTooltip(c), {
          trigger: 'item',
          formatter: p => p.seriesName + ': ' + p.value[0] + ' credits, ' + p.value[1] + '%'
        }),
        toolbox: opts.saveAsImage ? { right: 8, feature: { saveAsImage: { title: 'Save PNG', pixelRatio: 2 } } } : undefined,
        legend: { top: 6, left: 8, textStyle: { color: c.muted, fontSize: 12 } },
        grid: { left: 48, right: 16, top: 40, bottom: 34 },
        xAxis: {
          type: 'value',
          name: 'Credits',
          nameTextStyle: { color: c.muted, fontSize: 12 },
          splitLine: { lineStyle: { color: c.border, type: 'dashed' } },
          axisLabel: { color: c.muted, fontSize: 12 }
        },
        yAxis: {
          type: 'value',
          min: 0,
          max: 100,
          splitLine: { lineStyle: { color: c.border, type: 'dashed' } },
          axisLabel: { color: c.muted, fontSize: 12, formatter: '{value}%' }
        },
        series: [
          { name: 'Pass / Distinction', type: 'scatter', symbolSize: 7, itemStyle: { color: c.chart2, opacity: 0.65 }, data: passPts },
          { name: 'Fail / Withdrawn', type: 'scatter', symbolSize: 7, itemStyle: { color: c.destructive, opacity: 0.65 }, data: riskPts }
        ]
      }),
      {
        headers: ['Cohort sample', 'Count'],
        rows: [['Pass / Distinction', passPts.length], ['Fail / Withdrawn', riskPts.length]]
      }
    );
  }

  function renderCorrelationHeatmap(containerId, hm, options) {
    const opts = options || {};
    if (!hm || !hm.labels) return null;
    const labels = hm.labels;
    const cells = [];
    const srRows = [];
    for (let i = 0; i < labels.length; i += 1) {
      for (let j = 0; j < labels.length; j += 1) {
        const val = hm.matrix[i][j];
        cells.push([j, i, val]);
        if (i <= j) srRows.push([labels[i], labels[j], val]);
      }
    }
    return mountChart(
      containerId,
      'Feature Pearson correlation matrix',
      c => ({
        animationDuration: 200,
        tooltip: Object.assign({}, baseTooltip(c), {
          formatter: p => labels[p.value[1]] + ' vs ' + labels[p.value[0]] + ': r = ' + p.value[2]
        }),
        toolbox: opts.saveAsImage ? { right: 8, feature: { saveAsImage: { title: 'Save PNG', pixelRatio: 2 } } } : undefined,
        grid: { left: 96, right: 20, top: opts.saveAsImage ? 38 : 16, bottom: 56 },
        xAxis: {
          type: 'category',
          data: labels,
          axisLabel: { color: c.muted, fontSize: 12, rotate: 28 }
        },
        yAxis: {
          type: 'category',
          data: labels,
          axisLabel: { color: c.muted, fontSize: 12 }
        },
        visualMap: {
          show: false,
          min: -1,
          max: 1,
          inRange: { color: [c.destructive, c.card, c.chart1] }
        },
        series: [{
          type: 'heatmap',
          data: cells,
          label: { show: true, fontSize: 11, color: c.fg },
          itemStyle: { borderColor: c.bg, borderWidth: 1 }
        }]
      }),
      {
        headers: ['Feature A', 'Feature B', 'Correlation r'],
        rows: srRows
      }
    );
  }

  function renderValidationCurveChart(containerId, sweep) {
    if (!sweep || !sweep.points) return null;
    const pts = sweep.points;
    return mountChart(
      containerId,
      'Validation curve showing train accuracy versus test accuracy across ' + sweep.param_name,
      c => ({
        animationDuration: 220,
        tooltip: Object.assign({}, baseTooltip(c), { trigger: 'axis' }),
        legend: { top: 4, left: 8, textStyle: { color: c.muted, fontSize: 12 } },
        grid: { left: 48, right: 16, top: 36, bottom: 34 },
        xAxis: {
          type: 'category',
          name: sweep.param_name,
          data: pts.map(p => String(p.param)),
          axisLine: { lineStyle: { color: c.border } },
          axisLabel: { color: c.muted, fontSize: 12 }
        },
        yAxis: {
          type: 'value',
          min: 50,
          max: 100,
          splitLine: { lineStyle: { color: c.border, type: 'dashed' } },
          axisLabel: { color: c.muted, fontSize: 12, formatter: '{value}%' }
        },
        series: [
          {
            name: 'Train accuracy',
            type: 'line',
            smooth: false,
            data: pts.map(p => p.train_acc),
            itemStyle: { color: c.chart1 },
            lineStyle: { width: 2 }
          },
          {
            name: 'Test accuracy',
            type: 'line',
            smooth: false,
            data: pts.map(p => p.test_acc),
            itemStyle: { color: c.chart2 },
            lineStyle: { width: 2 }
          }
        ]
      }),
      {
        headers: [sweep.param_name, 'Train accuracy (%)', 'Test accuracy (%)'],
        rows: pts.map(p => [p.param, p.train_acc + '%', p.test_acc + '%'])
      }
    );
  }

  function renderUnsupervisedScatter(containerId, opts) {
    const points = opts.points || [];
    const mode = opts.mode || 'clusters';
    const xLabel = opts.xLabel || 'Dimension 1';
    const yLabel = opts.yLabel || 'Dimension 2';

    return mountChart(
      containerId,
      opts.title || 'Unsupervised 2D student projection',
      c => {
        const palette = [c.chart1, c.chart2, c.chart3, c.chart4, c.chart5, c.primaryStrong];
        let series = [];
        let visualMap;

        if (mode === 'continuous') {
          series = [{
            name: 'Score',
            type: 'scatter',
            symbolSize: 6,
            data: points.map(p => [p.x, p.y, p.label])
          }];
          visualMap = {
            min: 0,
            max: 100,
            orient: 'horizontal',
            right: 12,
            top: 4,
            textStyle: { color: c.muted, fontSize: 12 },
            inRange: { color: [c.destructive, c.chart3, c.chart2] }
          };
        } else if (mode === 'binary') {
          const passPts = points.filter(p => Number(p.label) === 1).map(p => [p.x, p.y]);
          const riskPts = points.filter(p => Number(p.label) !== 1).map(p => [p.x, p.y]);
          series = [
            { name: 'Pass / Distinction', type: 'scatter', symbolSize: 6, itemStyle: { color: c.chart2, opacity: 0.7 }, data: passPts },
            { name: 'At-risk / Fail', type: 'scatter', symbolSize: 6, itemStyle: { color: c.destructive, opacity: 0.7 }, data: riskPts }
          ];
        } else {
          const grouped = new Map();
          points.forEach(p => {
            const key = String(p.label);
            if (!grouped.has(key)) grouped.set(key, []);
            grouped.get(key).push([p.x, p.y]);
          });
          Array.from(grouped.keys()).sort().forEach((key, idx) => {
            const isNoise = key === '-1';
            series.push({
              name: isNoise ? 'Noise outliers' : 'Cluster ' + key,
              type: 'scatter',
              symbol: isNoise ? 'path://M-4,-4 L4,4 M4,-4 L-4,4' : 'circle',
              symbolSize: isNoise ? 8 : 6,
              itemStyle: { color: isNoise ? c.destructive : palette[idx % palette.length], opacity: 0.75 },
              data: grouped.get(key)
            });
          });
          if (opts.centers && opts.centers.length) {
            series.push({
              name: 'Centroids',
              type: 'scatter',
              symbol: 'diamond',
              symbolSize: 14,
              itemStyle: { color: c.fg, borderColor: c.bg, borderWidth: 1.5 },
              data: opts.centers.map(pt => [pt.x, pt.y])
            });
          }
        }

        return {
          animationDuration: 200,
          tooltip: Object.assign({}, baseTooltip(c), { trigger: 'item' }),
          toolbox: { right: 8, feature: { saveAsImage: { title: 'Save PNG', pixelRatio: 2 } } },
          legend: mode === 'continuous' ? undefined : { top: 6, left: 8, textStyle: { color: c.muted, fontSize: 12 } },
          visualMap: visualMap,
          grid: { left: 52, right: 20, top: 44, bottom: 38 },
          xAxis: {
            type: 'value',
            name: xLabel,
            nameLocation: 'middle',
            nameGap: 24,
            nameTextStyle: { color: c.muted, fontSize: 12 },
            splitLine: { lineStyle: { color: c.border, type: 'dashed' } },
            axisLabel: { color: c.muted, fontSize: 12 }
          },
          yAxis: {
            type: 'value',
            name: yLabel,
            nameTextStyle: { color: c.muted, fontSize: 12 },
            splitLine: { lineStyle: { color: c.border, type: 'dashed' } },
            axisLabel: { color: c.muted, fontSize: 12 }
          },
          series: series
        };
      },
      {
        headers: ['Series summary', 'Sampled points'],
        rows: [[opts.title || 'Projection', points.length]]
      }
    );
  }

  function exportChartPng(containerId, filename) {
    const entry = instances.get(containerId);
    const chart = entry && entry.chart;
    if (!chart || chart.isDisposed()) return false;
    try {
      const colors = readThemeColors();
      const dataUrl = chart.getDataURL({
        type: 'png',
        pixelRatio: 2,
        backgroundColor: colors.card || colors.bg || '#ffffff'
      });
      const link = document.createElement('a');
      link.href = dataUrl;
      link.download = filename || (containerId + '.png');
      document.body.appendChild(link);
      link.click();
      link.remove();
      return true;
    } catch (_err) {
      return false;
    }
  }

  window.LearnLiftCharts = {
    renderOutcomeBarChart: renderOutcomeBarChart,
    renderEducationPassChart: renderEducationPassChart,
    renderHistogramChart: renderHistogramChart,
    renderCreditScatterChart: renderCreditScatterChart,
    renderCorrelationHeatmap: renderCorrelationHeatmap,
    renderValidationCurveChart: renderValidationCurveChart,
    renderUnsupervisedScatter: renderUnsupervisedScatter,
    exportChartPng: exportChartPng
  };
})(window, document);
